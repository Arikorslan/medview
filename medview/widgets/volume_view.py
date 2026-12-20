"""Cross-platform 3D volume view with VTK acceleration and CPU fallback.

The normal path uses a Qt-managed OpenGL context for VTK. If VTK or that
context is unavailable, a lower-resolution NumPy/Qt software renderer keeps
volume, segmentation, camera, and basic interaction workflows usable.

Supports:
- Volume rendering presets (CT bone/soft tissue/lung/angio/MIP etc.)
- Skull/head CT bone reconstruction preset
- Trunk (thorax/abdomen/pelvis) presets
- Isosurface (marching cubes) extraction for bone/skull/body
- Clip planes (Z crop) for trunk inspection
- Camera orientation presets
- Segmentation mask surface overlay
"""
from __future__ import annotations

import hashlib

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QOpenGLContext
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .cpu_3d_renderer import Cpu3DRenderer, _boundary_voxels, _finite_scalar_range

try:
    import vtk
    import vtkmodules.qt as vtk_qt
    from PySide6.QtOpenGLWidgets import QOpenGLWidget as _QtOpenGLWidget
    from vtk.util import numpy_support

    # Ask VTK's Python Qt bridge to use the Qt-owned OpenGL context where the
    # installed Qt binding supports it. The independent CPU canvas below stays
    # available when this context cannot be created at runtime.
    vtk_qt.QVTKRWIBase = "QOpenGLWidget"
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

    _VTK_OK = (
        hasattr(vtk, "vtkGenericOpenGLRenderWindow")
        and issubclass(QVTKRenderWindowInteractor, _QtOpenGLWidget)
    )
except Exception:
    vtk = None  # type: ignore
    numpy_support = None  # type: ignore
    QVTKRenderWindowInteractor = None  # type: ignore
    _QtOpenGLWidget = None  # type: ignore
    _VTK_OK = False


def _qt_context_is_current(context, *, current_context=None) -> bool:
    """Check QOpenGLContext currentness using the Qt 6 API.

    QOpenGLContext exposes currentContext() as a static query; some PySide6
    versions do not bind an ``isCurrent()`` instance method.
    """
    if context is None:
        return False
    try:
        if not context.isValid():
            return False
        current = (
            QOpenGLContext.currentContext()
            if current_context is None
            else current_context
        )
        return current is context or bool(current == context)
    except Exception:
        return False


if _VTK_OK:
    class _FinalizableQVTKRenderWindowInteractor(QVTKRenderWindowInteractor):
        """QVTK interactor hosted by Qt's QOpenGLWidget context."""

        def __init__(self, *args, **kwargs):
            self._medview_finalized = False
            self._medview_owner = None
            super().__init__(*args, **kwargs)
            # VTK's Python bridge sets WA_PaintOnScreen for native QWidget
            # rendering, but QOpenGLWidget must be composited through Qt's FBO.
            self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, False)

        def resizeEvent(self, event):
            # The VTK bridge overrides resizeEvent without calling the Qt
            # OpenGL widget implementation. Qt needs it to resize its FBO.
            _QtOpenGLWidget.resizeEvent(self, event)
            super().resizeEvent(event)

        def Initialize(self):
            self._medview_finalized = False
            return self._Iren.Initialize()

        def Finalize(self):
            if self._medview_finalized:
                return
            self._medview_finalized = True
            try:
                context = self.context()
                if context is None or not context.isValid():
                    return
                self.makeCurrent()
                try:
                    self._RenderWindow.Finalize()
                finally:
                    self.doneCurrent()
            except Exception:
                return

        def initializeGL(self):
            owner = self._medview_owner
            try:
                context = self.context()
                if not _qt_context_is_current(context):
                    if owner is not None:
                        owner._on_qvtk_paint_error(
                            "QOpenGLWidget did not expose a current, valid context during initializeGL"
                        )
                    return
                self._RenderWindow.InitializeFromCurrentContext()
                self._RenderWindow.SetReadyForRendering(True)
                if owner is not None:
                    owner._on_qt_gl_initialized()
            except Exception as exc:  # noqa: BLE001 -- report GL setup failure to the CPU fallback.
                if owner is not None:
                    owner._on_qvtk_paint_error(exc)

        def paintGL(self):
            owner = self._medview_owner
            try:
                context = self.context()
                if not _qt_context_is_current(context):
                    if owner is not None:
                        owner._on_qvtk_paint_error(
                            "QOpenGLWidget paintGL ran without a current OpenGL context"
                        )
                    return
                self._Iren.Render()
            except Exception as exc:  # noqa: BLE001 -- report render failure to the CPU fallback.
                if owner is not None:
                    owner._on_qvtk_paint_error(exc)
                return
            if owner is not None:
                owner._on_qvtk_paint()

        def paintEvent(self, event):
            # Calling the QOpenGLWidget implementation establishes its FBO and
            # current context before our paintGL() lets VTK render into it.
            _QtOpenGLWidget.paintEvent(self, event)
else:
    _FinalizableQVTKRenderWindowInteractor = None


def vtk_available() -> bool:
    return _VTK_OK


def _numpy_to_vtk_image(
    volume_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    origin_xyz=(0.0, 0.0, 0.0),
    direction_xyz=None,
    *,
    deep: bool = True,
    return_buffer: bool = False,
):
    """Convert a C-order ``(z,y,x)`` array to VTK with x as the fast axis.

    A C-order ``(z,y,x)`` buffer is already laid out x-fastest, matching VTK's
    point ordering. This avoids an unnecessary transpose/flatten copy for large
    volumes. When ``deep=False``, callers must retain the returned NumPy buffer.
    ``direction_xyz`` uses voxel x/y/z direction vectors as matrix columns and,
    with ``origin_xyz``, places the volume in patient space.
    """
    vol = np.asarray(volume_zyx)
    if vol.ndim != 3:
        raise ValueError("Expected 3D volume (z,y,x)")
    if any(int(size) <= 0 for size in vol.shape):
        raise ValueError("Volume dimensions must all be positive")
    if vol.dtype.kind not in "buif":
        raise ValueError("Volume must contain real numeric values")
    spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3)
    origin = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0):
        raise ValueError("Spacing must contain three positive finite values")
    if not np.all(np.isfinite(origin)):
        raise ValueError("Origin must contain three finite values")
    if vol.dtype == np.int16:
        vtk_type = vtk.VTK_SHORT
    elif vol.dtype == np.uint16:
        vtk_type = vtk.VTK_UNSIGNED_SHORT
    elif vol.dtype == np.uint8:
        vtk_type = vtk.VTK_UNSIGNED_CHAR
    elif vol.dtype == np.float32:
        vtk_type = vtk.VTK_FLOAT
    else:
        vol = vol.astype(np.float32)
        vtk_type = vtk.VTK_FLOAT
    buffer = np.ascontiguousarray(vol).ravel(order="C")
    vtk_arr = numpy_support.numpy_to_vtk(buffer, deep=deep, array_type=vtk_type)
    img = vtk.vtkImageData()
    z, y, x = vol.shape
    img.SetDimensions(int(x), int(y), int(z))
    sx, sy, sz = spacing
    img.SetSpacing(float(sx), float(sy), float(sz))
    img.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
    if direction_xyz is not None:
        direction = np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(direction)) or abs(float(np.linalg.det(direction))) <= 1e-8:
            raise ValueError("Direction matrix must be finite and non-singular")
        img.SetDirectionMatrix(direction.ravel(order="C").tolist())
    img.GetPointData().SetScalars(vtk_arr)
    return (img, buffer) if return_buffer else img


def _normalize_segment_surface_styles(segment_styles) -> tuple[dict, ...]:
    """Normalize label, RGB, opacity, and visibility for multi-label surfaces."""
    normalized = {}
    for item in segment_styles or ():
        if not isinstance(item, dict):
            raise TypeError("Each segment style must be a mapping")
        label = int(item.get("label", 0))
        if not 1 <= label <= 255:
            raise ValueError(f"Segment labels must be between 1 and 255; got {label}")
        color = item.get("color", (0.2, 0.5, 1.0))
        if isinstance(color, str):
            value = color.strip().removeprefix("#")
            if len(value) != 6:
                raise ValueError(f"Invalid segment color: {color!r}")
            try:
                rgb = np.asarray(
                    [int(value[index:index + 2], 16) for index in (0, 2, 4)],
                    dtype=np.float64,
                ) / 255.0
            except ValueError as exc:
                raise ValueError(f"Invalid segment color: {color!r}") from exc
        else:
            rgb = np.asarray(color, dtype=np.float64).reshape(-1)
            if rgb.size != 3 or not np.all(np.isfinite(rgb)):
                raise ValueError("Segment color must contain three finite RGB values")
            if float(np.max(np.abs(rgb))) > 1.0:
                rgb = rgb / 255.0
        opacity = float(item.get("opacity", 0.35))
        if not np.isfinite(opacity):
            raise ValueError("Segment opacity must be finite")
        normalized[label] = {
            "label": label,
            "name": str(item.get("name") or f"Segment {label}"),
            "color": tuple(float(value) for value in np.clip(rgb, 0.0, 1.0)),
            "opacity": float(np.clip(opacity, 0.0, 1.0)),
            "visible": bool(item.get("visible", True)),
        }
    return tuple(normalized[label] for label in sorted(normalized))


def _extract_discrete_label_surface(
    labels_zyx: np.ndarray,
    label_values,
    spacing_xyz: tuple[float, float, float],
    origin_xyz=(0.0, 0.0, 0.0),
    direction_xyz=None,
):
    """Build colored-scalar mesh geometry for several labels in one VTK pass."""
    values = tuple(sorted({int(value) for value in label_values if 1 <= int(value) <= 255}))
    if not values:
        return None, None, None, None
    label_data = np.ascontiguousarray(labels_zyx, dtype=np.uint8)
    image_data, buffer = _numpy_to_vtk_image(
        label_data, spacing_xyz, origin_xyz, direction_xyz,
        deep=False, return_buffer=True,
    )
    discrete = vtk.vtkDiscreteFlyingEdges3D()
    discrete.SetInputData(image_data)
    discrete.SetNumberOfContours(len(values))
    for index, value in enumerate(values):
        discrete.SetValue(index, value)
    discrete.ComputeNormalsOn()
    discrete.ComputeScalarsOn()
    discrete.Update()
    polydata = vtk.vtkPolyData()
    polydata.ShallowCopy(discrete.GetOutput())
    return polydata, discrete, image_data, buffer


def _segment_surface_lookup_table(segment_styles):
    """Create a categorical RGBA lookup table for label-surface rendering."""
    lookup = vtk.vtkLookupTable()
    lookup.SetNumberOfTableValues(256)
    lookup.SetRange(0.0, 255.0)
    lookup.Build()
    for label in range(256):
        lookup.SetTableValue(label, 0.0, 0.0, 0.0, 0.0)
    for style in segment_styles:
        label = int(style["label"])
        red, green, blue = style["color"]
        lookup.SetTableValue(label, red, green, blue, style["opacity"])
    return lookup


def _downsample_binary_for_preview(mask_zyx: np.ndarray, strides_zyx) -> np.ndarray:
    """Max-pool a display mask for the low-resolution CPU preview."""
    source = np.asarray(mask_zyx)
    strides = tuple(max(1, int(value)) for value in strides_zyx)
    if source.ndim != 3:
        raise ValueError("CPU organ preview masks must be three-dimensional")
    if strides == (1, 1, 1):
        return np.ascontiguousarray(source != 0, dtype=np.uint8)
    shape = tuple(int(value) for value in source.shape)
    target = tuple((size + stride - 1) // stride for size, stride in zip(shape, strides, strict=True))
    padded_shape = tuple(size * stride for size, stride in zip(target, strides, strict=True))
    padding = tuple((0, padded - size) for size, padded in zip(shape, padded_shape, strict=True))
    binary = np.asarray(source != 0, dtype=np.uint8)
    padded = np.pad(binary, padding, mode="constant", constant_values=0)
    blocks = padded.reshape(
        target[0], strides[0], target[1], strides[1], target[2], strides[2]
    )
    return np.ascontiguousarray(np.max(blocks, axis=(1, 3, 5)), dtype=np.uint8)


def _prepare_cpu_organ_preview(
    organ_specs,
    mask_spec,
    segment_spec,
    *,
    volume_shape_zyx,
    strides_zyx,
    origin_xyz,
    direction_xyz,
    spacing_xyz,
):
    """Build a downsampled, colored fallback overlay off the GUI thread."""
    shape = tuple(int(value) for value in volume_shape_zyx)
    strides = tuple(max(1, int(value)) for value in strides_zyx)
    preview_shape = tuple(
        (size + stride - 1) // stride
        for size, stride in zip(shape, strides, strict=True)
    )
    labels = np.zeros(preview_shape, dtype=np.uint8)
    styles = []
    voxel_count = 0

    def add_binary_layer(mask, *, name, color, opacity, visible, count=0):
        nonlocal voxel_count
        if len(styles) >= 255:
            return
        source = np.asarray(mask)
        if source.ndim != 3 or tuple(source.shape) != shape:
            return
        label = len(styles) + 1
        sampled = _downsample_binary_for_preview(source, strides)
        if sampled.shape != labels.shape or not np.any(sampled):
            return
        labels[sampled != 0] = label
        styles.append({
            "label": label,
            "name": str(name),
            "color": color,
            "opacity": float(opacity),
            "visible": bool(visible),
        })
        voxel_count += max(0, int(count))

    def add_labeled_layers(source, segment_styles):
        if source is None:
            return
        label_source = np.asarray(source)
        if label_source.ndim != 3 or tuple(label_source.shape) != shape:
            return
        for item in segment_styles or ():
            if len(styles) >= 255:
                break
            if not isinstance(item, dict):
                continue
            try:
                source_label = int(item.get("label", 0))
            except (TypeError, ValueError):
                continue
            if not 1 <= source_label <= 255:
                continue
            selected = label_source == source_label
            if not np.any(selected):
                continue
            label = len(styles) + 1
            sampled = _downsample_binary_for_preview(selected, strides)
            if sampled.shape != labels.shape or not np.any(sampled):
                continue
            labels[sampled != 0] = label
            styles.append({
                "label": label,
                "name": str(item.get("name") or f"Segment {source_label}"),
                "color": item.get("color", (0.2, 0.5, 1.0)),
                "opacity": float(item.get("opacity", 0.35)),
                "visible": bool(item.get("visible", True)),
            })

    if segment_spec is not None:
        add_labeled_layers(segment_spec.get("labels_zyx"), segment_spec.get("styles", ()))
    for spec in sorted(organ_specs.values(), key=lambda item: str(item.get("organ_id", ""))):
        add_binary_layer(
            spec.get("cpu_mask_zyx", spec.get("mask_zyx")),
            name=spec.get("name", "Organ"),
            color=spec.get("color", (0.88, 0.48, 0.28)),
            opacity=spec.get("opacity", 0.9),
            visible=spec.get("visible", True),
            count=spec.get("original_voxel_count", 0),
        )
    if mask_spec is not None:
        source = np.asarray(mask_spec.get("mask_zyx"))
        if source.ndim == 3 and tuple(source.shape) == shape:
            label_value = mask_spec.get("label_value")
            selected = source > 0 if label_value is None else source == int(label_value)
            add_binary_layer(
                selected,
                name=mask_spec.get("name", "Selected segment"),
                color=mask_spec.get("color", (0.2, 0.5, 1.0)),
                opacity=mask_spec.get("opacity", 0.35),
                visible=mask_spec.get("visible", True),
                count=mask_spec.get("voxel_count", 0),
            )

    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    boundary = np.ascontiguousarray(_boundary_voxels(labels), dtype=bool)
    boundary.setflags(write=False)
    labels.setflags(write=False)
    stride_xyz = np.asarray((strides[2], strides[1], strides[0]), dtype=np.float64)
    preview_spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3) * stride_xyz
    return {
        "labels": labels,
        "styles": tuple(styles),
        "boundary": boundary,
        "voxel_count": voxel_count,
        "origin_xyz": tuple(float(value) for value in origin_xyz),
        "direction_xyz": np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3).copy(),
        "spacing_xyz": tuple(float(value) for value in preview_spacing),
    }


def _smooth_binary_surface(
    extractor,
    *,
    iterations: int = 15,
    passband: float = 0.12,
    decimation: float = 0.0,
):
    """Clean, conservatively smooth, optionally decimate, and orient a surface."""
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(extractor.GetOutputPort())
    cleaner.PointMergingOn()
    cleaner.SetTolerance(0.0)
    cleaner.Update()
    source = cleaner

    smoother = None
    if int(iterations) > 0:
        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputConnection(source.GetOutputPort())
        smoother.SetNumberOfIterations(int(iterations))
        smoother.SetPassBand(float(passband))
        smoother.FeatureEdgeSmoothingOff()
        smoother.BoundarySmoothingOff()
        smoother.NonManifoldSmoothingOff()
        smoother.NormalizeCoordinatesOn()
        smoother.Update()
        source = smoother

    decimator = None
    if float(decimation) > 0.0:
        decimator = vtk.vtkDecimatePro()
        decimator.SetInputConnection(source.GetOutputPort())
        decimator.SetTargetReduction(float(decimation))
        decimator.PreserveTopologyOn()
        decimator.BoundaryVertexDeletionOff()
        decimator.SplittingOff()
        decimator.Update()
        source = decimator

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(source.GetOutputPort())
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()

    polydata = vtk.vtkPolyData()
    polydata.ShallowCopy(normals.GetOutput())
    return polydata, cleaner, smoother, decimator, normals


def _mask_physical_bounds(
    mask_zyx: np.ndarray,
    spacing_xyz,
    origin_xyz,
    direction_xyz=None,
) -> tuple[float, float, float, float, float, float]:
    """Compute the physical bounds of foreground voxel cells, including edges."""
    mask = np.asarray(mask_zyx)
    occupied = np.asarray(mask != 0)
    if mask.ndim != 3 or not np.any(occupied):
        raise ValueError("Cannot compute physical bounds for an empty or non-3D mask")
    z_indices = np.flatnonzero(np.any(occupied, axis=(1, 2)))
    y_indices = np.flatnonzero(np.any(occupied, axis=(0, 2)))
    x_indices = np.flatnonzero(np.any(occupied, axis=(0, 1)))
    low_xyz = np.asarray((x_indices[0] - 0.5, y_indices[0] - 0.5, z_indices[0] - 0.5))
    high_xyz = np.asarray((x_indices[-1] + 0.5, y_indices[-1] + 0.5, z_indices[-1] + 0.5))
    spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3)
    origin = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    direction = (
        np.eye(3, dtype=np.float64)
        if direction_xyz is None
        else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
    )
    basis = direction @ np.diag(spacing)
    corners = np.asarray(
        [
            origin + basis @ np.asarray((x, y, z), dtype=np.float64)
            for x in (low_xyz[0], high_xyz[0])
            for y in (low_xyz[1], high_xyz[1])
            for z in (low_xyz[2], high_xyz[2])
        ],
        dtype=np.float64,
    )
    bounds = np.column_stack((np.min(corners, axis=0), np.max(corners, axis=0))).reshape(-1)
    return tuple(float(value) for value in bounds)


def _extract_binary_mask_surface(
    mask_zyx: np.ndarray,
    spacing_xyz,
    origin_xyz=(0.0, 0.0, 0.0),
    direction_xyz=None,
    *,
    smoothing_iterations: int = 15,
    smoothing_passband: float = 0.12,
    decimation: float = 0.0,
):
    """Extract a closed, patient-space binary surface with vtkFlyingEdges3D."""
    if vtk is None or numpy_support is None:
        raise RuntimeError("VTK is required for binary surface extraction")
    source = np.asarray(mask_zyx)
    if source.ndim != 3 or any(int(size) <= 0 for size in source.shape):
        raise ValueError("Expected a non-empty 3-D binary mask")
    if source.dtype.kind not in "buif":
        raise ValueError("Binary mask must contain real numeric or boolean values")
    if source.dtype.kind == "f" and not np.all(np.isfinite(source)):
        raise ValueError("Binary mask contains non-finite values")
    binary = np.ascontiguousarray(source != 0, dtype=np.uint8)
    voxel_count = int(np.count_nonzero(binary))
    if voxel_count == 0:
        return None, None, None, None, None, None, None, None, 0, None

    iterations = int(smoothing_iterations)
    passband = float(smoothing_passband)
    reduction = float(decimation)
    if not 0 <= iterations <= 60:
        raise ValueError("Smoothing iterations must be between 0 and 60")
    if not np.isfinite(passband) or not 0.001 <= passband <= 1.0:
        raise ValueError("Smoothing passband must be between 0.001 and 1.0")
    if not np.isfinite(reduction) or not 0.0 <= reduction <= 0.95:
        raise ValueError("Mesh decimation must be between 0.0 and 0.95")
    spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3)
    origin = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    direction = (
        np.eye(3, dtype=np.float64)
        if direction_xyz is None
        else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
    )
    if (
        not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0)
        or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction))
        or abs(float(np.linalg.det(direction))) <= 1e-8
    ):
        raise ValueError("Mask physical geometry is invalid or singular")

    expected_bounds = _mask_physical_bounds(binary, spacing, origin, direction)
    # Extract in voxel-index space first, then apply the complete LPS affine as
    # a polydata transform. vtkImageData direction support varies across VTK
    # filters for reflected or sheared (gantry-tilted) grids; the explicit affine
    # preserves orientation and scale for every source geometry. A trilinear
    # isosurface can have a smaller oblique AABB than the union of voxel cells.
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    image_data, buffer = _numpy_to_vtk_image(
        padded,
        (1.0, 1.0, 1.0),
        (-1.0, -1.0, -1.0),
        deep=False,
        return_buffer=True,
    )
    flying = vtk.vtkFlyingEdges3D()
    flying.SetInputData(image_data)
    flying.SetValue(0, 0.5)
    flying.ComputeNormalsOff()
    flying.ComputeGradientsOff()
    flying.ComputeScalarsOff()
    flying.Update()
    raw = flying.GetOutput()
    if raw is None or raw.GetNumberOfPoints() == 0 or raw.GetNumberOfCells() == 0:
        raise ValueError("vtkFlyingEdges3D produced an empty binary-mask surface")

    z_indices = np.flatnonzero(np.any(binary, axis=(1, 2)))
    y_indices = np.flatnonzero(np.any(binary, axis=(0, 2)))
    x_indices = np.flatnonzero(np.any(binary, axis=(0, 1)))
    expected_index_bounds = (
        float(x_indices[0] - 0.5), float(x_indices[-1] + 0.5),
        float(y_indices[0] - 0.5), float(y_indices[-1] + 0.5),
        float(z_indices[0] - 0.5), float(z_indices[-1] + 0.5),
    )
    if not np.allclose(raw.GetBounds(), expected_index_bounds, atol=1e-5, rtol=0.0):
        raise ValueError(
            "vtkFlyingEdges3D voxel bounds do not match the binary mask: "
            f"expected {expected_index_bounds}, got {raw.GetBounds()}"
        )

    affine = vtk.vtkMatrix4x4()
    basis = direction @ np.diag(spacing)
    for row in range(3):
        for column in range(3):
            affine.SetElement(row, column, float(basis[row, column]))
        affine.SetElement(row, 3, float(origin[row]))
    affine.SetElement(3, 0, 0.0)
    affine.SetElement(3, 1, 0.0)
    affine.SetElement(3, 2, 0.0)
    affine.SetElement(3, 3, 1.0)
    transform = vtk.vtkTransform()
    transform.SetMatrix(affine)
    physical_transform = vtk.vtkTransformPolyDataFilter()
    physical_transform.SetTransform(transform)
    physical_transform.SetInputConnection(flying.GetOutputPort())
    physical_transform.Update()
    transformed_bounds = tuple(
        float(value) for value in physical_transform.GetOutput().GetBounds()
    )
    scale_tolerance = max(0.05, float(np.max(spacing)) * 1e-3)
    expected_low = np.asarray(expected_bounds[0::2], dtype=np.float64)
    expected_high = np.asarray(expected_bounds[1::2], dtype=np.float64)
    actual_low = np.asarray(transformed_bounds[0::2], dtype=np.float64)
    actual_high = np.asarray(transformed_bounds[1::2], dtype=np.float64)
    if (
        np.any(actual_low < expected_low - scale_tolerance)
        or np.any(actual_high > expected_high + scale_tolerance)
    ):
        raise ValueError(
            "Binary surface escapes the physical bounds of its source voxels: "
            f"source bounds {expected_bounds}, surface bounds {transformed_bounds}"
        )
    expected_size = expected_high - expected_low
    transformed_size = actual_high - actual_low
    if (
        np.any(expected_size <= 1e-5)
        or not np.all(np.isfinite(expected_size))
        or np.any(transformed_size <= 1e-5)
        or not np.all(np.isfinite(transformed_size))
    ):
        raise ValueError("Binary surface has invalid or zero physical dimensions")

    polydata, cleaner, smoother, decimator_filter, normals = _smooth_binary_surface(
        physical_transform,
        iterations=iterations,
        passband=passband,
        decimation=reduction,
    )
    points = polydata.GetPoints()
    if (
        points is None or polydata.GetNumberOfCells() <= 0
        or points.GetNumberOfPoints() <= 0
    ):
        raise ValueError("Post-processed organ surface is empty")
    point_values = numpy_support.vtk_to_numpy(points.GetData())
    if point_values.size == 0 or not np.all(np.isfinite(point_values)):
        raise ValueError("Organ surface contains invalid physical coordinates")
    final_bounds = tuple(float(value) for value in polydata.GetBounds())
    final_size = np.asarray(final_bounds[1::2]) - np.asarray(final_bounds[0::2])
    if np.any(final_size <= 1e-5) or not np.all(np.isfinite(final_size)):
        raise ValueError("Post-processed organ surface has invalid physical dimensions")
    point_normals = polydata.GetPointData().GetNormals()
    if point_normals is None or point_normals.GetNumberOfTuples() != points.GetNumberOfPoints():
        raise ValueError("Post-processed organ surface has no complete point normals")
    normal_values = numpy_support.vtk_to_numpy(point_normals)
    if not np.all(np.isfinite(normal_values)):
        raise ValueError("Post-processed organ surface normals contain non-finite values")

    pipeline = {
        "extractor": flying,
        "transform_filter": physical_transform,
        "transform": transform,
        "affine": affine,
        "cleaner": cleaner,
        "smoother": smoother,
        "decimator": decimator_filter,
        "normals": normals,
        "image_data": image_data,
        "buffer": buffer,
        "source_bounds": expected_bounds,
        "surface_bounds": final_bounds,
    }
    return (
        polydata,
        flying,
        cleaner,
        smoother,
        decimator_filter,
        normals,
        image_data,
        buffer,
        voxel_count,
        pipeline,
    )


def _scrollable_controls(row: QHBoxLayout, parent: QWidget) -> QScrollArea:
    """Keep wide 3D toolbars usable without imposing a giant window minimum."""
    container = QWidget()
    container.setLayout(row)
    area = QScrollArea(parent)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setWidget(container)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    area.setMinimumWidth(0)
    area.setFixedHeight(max(44, container.sizeHint().height() + area.horizontalScrollBar().sizeHint().height() + 4))
    return area


class VolumeViewWidget(QWidget):
    """3D volume panel with VTK acceleration and a Qt/NumPy CPU fallback."""

    statusMessage = Signal(str)
    maximizeRequested = Signal()
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)
    segmentSurfacesReady = Signal(int, int)  # non-empty segment count, total voxels
    organSurfacesReady = Signal(int, int)  # total independent actor count, total original voxels
    pointPicked = Signal(float, float, float)  # patient-space LPS millimeters

    @property
    def supports_3d(self) -> bool:
        """The Qt/NumPy fallback is available even when VTK is not installed."""
        return True

    @property
    def cpu_fallback_active(self) -> bool:
        return bool(getattr(self, "_cpu_backend_active", False))

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vtk_ok = _VTK_OK
        self._qt_managed_render_window = False
        self._cpu_backend_active = not self._vtk_ok
        self._cpu_render_reason = (
            "VTK is not installed; using the independent CPU 3D renderer."
            if not self._vtk_ok else None
        )
        self._image_data = None
        self._volume = None
        self._mapper = None
        self._property = None
        self._renderer = None
        self._iren = None
        self._mask_actor = None
        self._mask_mapper = None
        self._surface_actor = None
        self._surface_mapper = None
        self._axes = None
        self._orientation_widget = None
        self._scalar_range = (0.0, 1.0)
        self._spacing_xyz = (1.0, 1.0, 1.0)
        self._clip_planes = None
        self._volume_buffer = None
        self._mask_pipeline = None
        self._surface_pipeline = None
        self._organ_actors: dict[str, dict] = {}
        self._organ_sources: dict[str, dict] = {}
        self._organ_mesh_cache = {}
        self._organ_generation = 0
        self._organ_surface_task = None
        self._pending_organ_specs: dict[str, dict] = {}
        self._running_organ_specs: dict[str, dict] = {}
        self._cpu_mask_spec = None
        self._cpu_segment_spec = None
        self._cpu_overlay_generation = 0
        self._cpu_overlay_task = None
        self._volume_origin_xyz = (0.0, 0.0, 0.0)
        self._volume_direction_xyz = np.eye(3, dtype=np.float64)
        self._volume_task = None
        self._mask_surface_task = None
        self._pending_mask_request = None
        self._segment_surface_task = None
        self._pending_segment_surface_request = None
        self._surface_task = None
        self._pending_surface_request = None
        self._volume_generation = 0
        self._mask_generation = 0
        self._surface_generation = 0
        self._closing = False
        self._picker = None
        self._pick_press_position = None
        self._pick_observer_ids: list[int] = []
        self._render_window_error_observer_id = None
        self._mapper_error_observer_id = None
        self._last_vtk_error: str | None = None
        self._render_context_verified = False
        self._volume_render_fallback_used = False
        self._qt_cpu_retry_scheduled = False
        self._vtk_interactor_initialized = False
        self._vtk_init_scheduled = False
        self._qt_context_ready = False
        self._qt_context_probe_timer = QTimer(self)
        self._qt_context_probe_timer.setSingleShot(True)
        self._qt_context_probe_timer.timeout.connect(self._on_qt_context_probe_timeout)
        self._orientation_widget_enabled = False
        self._vtk_finalized = False
        self._vtk_native_window_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Controls row 1
        controls = QHBoxLayout()
        controls.setContentsMargins(4, 4, 4, 0)
        controls.setSpacing(6)
        controls.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "CT Bone",
            "Skull (Head CT)",
            "Trunk Bone (Thorax/Abd/Pelvis)",
            "CT Soft Tissue",
            "CT Abdomen Soft Tissue",
            "CT Lung",
            "CT Angio / Vessels",
            "MIP",
            "MinIP",
            "Isosurface (Volume TF)",
        ])
        self.preset_combo.currentTextChanged.connect(self._apply_preset_name)
        controls.addWidget(self.preset_combo)

        controls.addWidget(QLabel("Opacity:"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(1, 100)
        self.opacity_slider.setValue(65)
        self.opacity_slider.setFixedWidth(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        controls.addWidget(self.opacity_slider)

        self.chk_volume = QCheckBox("Show volume")
        self.chk_volume.setChecked(True)
        self.chk_volume.toggled.connect(self._on_volume_toggled)
        controls.addWidget(self.chk_volume)

        self.chk_mask = QCheckBox("Show mask")
        self.chk_mask.setChecked(True)
        self.chk_mask.toggled.connect(self._on_mask_toggled)
        controls.addWidget(self.chk_mask)

        self.chk_surface = QCheckBox("Bone/Surface")
        self.chk_surface.setChecked(False)
        self.chk_surface.toggled.connect(self._on_surface_toggled)
        controls.addWidget(self.chk_surface)

        self.btn_reset = QPushButton("Reset Camera")
        self.btn_reset.clicked.connect(self.reset_camera)
        controls.addWidget(self.btn_reset)
        self.btn_max = QPushButton("Maximize")
        self.btn_max.clicked.connect(self.maximizeRequested.emit)
        controls.addWidget(self.btn_max)
        self.btn_cpu_preview = QPushButton("Use CPU preview")
        self.btn_cpu_preview.setToolTip(
            "Switch to the lower-resolution software 3D preview if the VTK view is blank."
        )
        self.btn_cpu_preview.clicked.connect(self._use_cpu_preview)
        self.btn_cpu_preview.setEnabled(self._vtk_ok)
        controls.addWidget(self.btn_cpu_preview)
        controls.addStretch(1)
        layout.addWidget(_scrollable_controls(controls, self))

        # Controls row 2: camera + clip + isosurface threshold
        controls2 = QHBoxLayout()
        controls2.setContentsMargins(4, 0, 4, 0)
        controls2.setSpacing(6)
        controls2.addWidget(QLabel("View:"))
        for name, fn in [
            ("A", lambda: self.set_camera_view('anterior')),
            ("P", lambda: self.set_camera_view('posterior')),
            ("L", lambda: self.set_camera_view('left')),
            ("R", lambda: self.set_camera_view('right')),
            ("S", lambda: self.set_camera_view('superior')),
            ("I", lambda: self.set_camera_view('inferior')),
        ]:
            b = QPushButton(name)
            b.setFixedWidth(28)
            b.clicked.connect(fn)
            controls2.addWidget(b)

        controls2.addSpacing(10)
        controls2.addWidget(QLabel("Surface HU:"))
        self.iso_spin = QSpinBox()
        self.iso_spin.setRange(-1000, 4000)
        self.iso_spin.setValue(300)
        self.iso_spin.setFixedWidth(80)
        controls2.addWidget(self.iso_spin)
        self.btn_iso = QPushButton("Update Surface")
        self.btn_iso.clicked.connect(self._update_surface_from_spin)
        controls2.addWidget(self.btn_iso)

        controls2.addSpacing(10)
        controls2.addWidget(QLabel("Clip Z:"))
        self.clip_min = QSlider(Qt.Orientation.Horizontal)
        self.clip_min.setRange(0, 100)
        self.clip_min.setValue(0)
        self.clip_min.setFixedWidth(90)
        self.clip_min.valueChanged.connect(self._apply_clip)
        self.clip_max = QSlider(Qt.Orientation.Horizontal)
        self.clip_max.setRange(0, 100)
        self.clip_max.setValue(100)
        self.clip_max.setFixedWidth(90)
        self.clip_max.valueChanged.connect(self._apply_clip)
        controls2.addWidget(self.clip_min)
        controls2.addWidget(self.clip_max)
        self.btn_clip_reset = QPushButton("Reset Clip")
        self.btn_clip_reset.clicked.connect(self._reset_clip)
        controls2.addWidget(self.btn_clip_reset)
        controls2.addStretch(1)
        layout.addWidget(_scrollable_controls(controls2, self))

        self._cpu_renderer = Cpu3DRenderer(self)
        # Four-panel layouts need to shrink on laptop screens.
        self._cpu_renderer.setMinimumHeight(100)
        self._cpu_renderer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._cpu_renderer.pointPicked.connect(self.pointPicked.emit)
        self._cpu_renderer.renderError.connect(self._on_cpu_render_error)
        if self._vtk_ok:
            self._qt_managed_render_window = True
            self.vtk_widget = _FinalizableQVTKRenderWindowInteractor(
                self,
                rw=vtk.vtkGenericOpenGLRenderWindow(),
            )
            self.vtk_widget._medview_owner = self
            self._vtk_native_window_id = int(self.vtk_widget.winId())
            self.vtk_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            layout.addWidget(self.vtk_widget, 1)
            layout.addWidget(self._cpu_renderer, 1)
            self._cpu_renderer.hide()
            self._setup_renderer()
        else:
            self.vtk_widget = None
            layout.addWidget(self._cpu_renderer, 1)

    def _require_gui_thread(self, operation: str) -> bool:
        owner_thread = getattr(self, "thread", None)
        if not callable(owner_thread) or QThread.currentThread() == owner_thread():
            return True
        self.statusMessage.emit(
            f"Rejected {operation}: VTK/Qt view updates must run on the GUI thread."
        )
        return False

    def _refresh_native_window_binding(self) -> bool:
        """Rebind VTK if Qt replaced the native HWND captured by QVTK."""
        if not self._require_gui_thread("native window binding"):
            return False
        if not self._vtk_ok or self.vtk_widget is None:
            return False
        try:
            current_id = int(self.vtk_widget.winId())
        except (OverflowError, RuntimeError, TypeError, ValueError) as exc:
            self.statusMessage.emit(f"Could not read the QVTK native window ID: {exc}")
            return False
        if current_id <= 0:
            self.statusMessage.emit("QVTK returned an invalid native window ID.")
            return False
        previous_id = self._vtk_native_window_id
        if previous_id is None:
            self._vtk_native_window_id = current_id
            return True
        if current_id == previous_id:
            return True

        if getattr(self, "_qt_managed_render_window", False):
            if self._vtk_interactor_initialized:
                try:
                    if self._orientation_widget is not None and self._orientation_widget_enabled:
                        self._orientation_widget.SetEnabled(0)
                    self.vtk_widget.Finalize()
                except Exception as exc:  # noqa: BLE001 -- keep a safe CPU path if context teardown fails.
                    self.statusMessage.emit(
                        "Qt replaced the OpenGL surface, but VTK could not release its old context: "
                        f"{exc}"
                    )
                    return False
                self._vtk_interactor_initialized = False
                self._orientation_widget_enabled = False
                self._vtk_finalized = True
            self._vtk_native_window_id = current_id
            self._vtk_finalized = False
            self._qt_context_ready = False
            self._render_context_verified = False
            self._last_vtk_error = None
            self.statusMessage.emit(
                "Qt-managed OpenGL surface changed; VTK will bind to the new context."
            )
            return True

        if self._vtk_interactor_initialized:
            try:
                if self._orientation_widget is not None and self._orientation_widget_enabled:
                    self._orientation_widget.SetEnabled(0)
                self.vtk_widget.Finalize()
            except Exception as exc:  # noqa: BLE001 -- report backend failure instead of guessing its type.
                self.statusMessage.emit(
                    "QVTK native window changed, but the old render context could not "
                    f"be finalized safely: {exc}"
                )
                return False
            self._vtk_interactor_initialized = False
            self._orientation_widget_enabled = False
            self._vtk_finalized = True

        try:
            self.vtk_widget.GetRenderWindow().SetWindowInfo(str(current_id))
        except Exception as exc:  # noqa: BLE001 -- report backend failure instead of guessing its type.
            self.statusMessage.emit(
                f"Could not bind VTK to the new Qt window ID {current_id}: {exc}"
            )
            return False
        self._vtk_native_window_id = current_id
        self._vtk_finalized = False
        self._render_context_verified = False
        self._last_vtk_error = None
        self.statusMessage.emit(
            f"VTK render-window binding refreshed after Qt native window change "
            f"({previous_id} → {current_id})."
        )
        return True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._cpu_backend_active:
            self._cpu_renderer.request_render()
        else:
            self._schedule_vtk_initialization()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._cpu_backend_active:
            self._cpu_renderer.request_render()
        else:
            self._schedule_vtk_initialization()

    def _schedule_vtk_initialization(self) -> None:
        if (
            self._cpu_backend_active
            or not self._vtk_ok or self.vtk_widget is None or self._closing
            or self._vtk_interactor_initialized or self._vtk_init_scheduled
            or not self.isVisible()
        ):
            return
        self._vtk_init_scheduled = True
        QTimer.singleShot(0, self._initialize_vtk_interactor)

    def _initialize_vtk_interactor(self) -> None:
        self._vtk_init_scheduled = False
        if not self._require_gui_thread("VTK interactor initialization"):
            return
        if (
            not self._vtk_ok or self.vtk_widget is None or self._closing
            or self._vtk_interactor_initialized or not self.isVisible()
            or not self.vtk_widget.isVisible()
            or self.vtk_widget.width() <= 1 or self.vtk_widget.height() <= 1
        ):
            return
        if self._qt_managed_render_window:
            try:
                context = self.vtk_widget.context()
                context_current = _qt_context_is_current(context)
            except Exception:
                context_current = False
            if not self._qt_context_ready or not context_current:
                if not self._qt_context_probe_timer.isActive():
                    self._qt_context_probe_timer.start(1800)
                return
        if not self._refresh_native_window_binding():
            self._activate_cpu_fallback(
                self._last_vtk_error or "Could not bind VTK to the Qt native render window"
            )
            return
        try:
            # QVTK's native window/context must exist before Initialize() on
            # Windows. Also refresh the HWND binding if Qt replaced the native
            # ID while the parent chain was being assembled.
            self.vtk_widget.Initialize()
            self._vtk_finalized = False
            self._vtk_interactor_initialized = True
            if self._orientation_widget is not None and not self._orientation_widget_enabled:
                self._orientation_widget.SetEnabled(1)
                self._orientation_widget.InteractiveOff()
                self._orientation_widget_enabled = True
            if self._qt_managed_render_window and not self._render_context_verified:
                self._qt_context_probe_timer.start(1800)
        except Exception as exc:  # noqa: BLE001 -- capture arbitrary VTK wrapper errors for status reporting.
            self._last_vtk_error = f"VTK/OpenGL initialization failed: {exc}"
            self._activate_cpu_fallback(self._last_vtk_error)
            return
        self._render()

    def _setup_renderer(self) -> None:
        self._renderer = vtk.vtkRenderer()
        self._renderer.SetBackground(0.05, 0.06, 0.08)
        self._renderer.SetBackground2(0.14, 0.17, 0.21)
        self._renderer.GradientBackgroundOn()
        # Balanced camera-relative key/fill/rim lights give smooth organ meshes
        # depth without changing image data or introducing a new render backend.
        try:
            self._renderer.AutomaticLightCreationOff()
            self._organ_lights = []
            for position, intensity in (
                ((-1.0, 1.2, 1.5), 0.9),
                ((1.0, -0.6, 0.3), 0.42),
                ((0.2, 0.8, -1.0), 0.28),
            ):
                light = vtk.vtkLight()
                light.SetLightTypeToCameraLight()
                light.SetPosition(*position)
                light.SetFocalPoint(0.0, 0.0, 0.0)
                light.SetIntensity(float(intensity))
                self._renderer.AddLight(light)
                self._organ_lights.append(light)
        except Exception:
            self._organ_lights = []
        rw = self.vtk_widget.GetRenderWindow()
        rw.AddRenderer(self._renderer)
        try:
            self._render_window_error_observer_id = int(
                rw.AddObserver(vtk.vtkCommand.ErrorEvent, self._on_vtk_error)
            )
        except Exception:
            self._render_window_error_observer_id = None
        self._iren = rw.GetInteractor()
        try:
            self._picker = vtk.vtkCellPicker()
            self._picker.SetTolerance(0.01)
            self._pick_observer_ids = [
                int(self._iren.AddObserver(
                    vtk.vtkCommand.LeftButtonPressEvent,
                    self._remember_pick_press,
                    1.0,
                )),
                int(self._iren.AddObserver(
                    vtk.vtkCommand.LeftButtonReleaseEvent,
                    self._pick_selected_mask,
                    -1.0,
                )),
            ]
        except Exception:
            self._picker = None
            self._pick_observer_ids = []

        try:
            axes = vtk.vtkAxesActor()
            self._orientation_widget = vtk.vtkOrientationMarkerWidget()
            self._orientation_widget.SetOrientationMarker(axes)
            self._orientation_widget.SetInteractor(self._iren)
            self._orientation_widget.SetViewport(0.0, 0.0, 0.18, 0.28)
            self._axes = axes
        except Exception:
            self._orientation_widget = None

    def _on_vtk_error(self, caller=None, event="ErrorEvent", *args) -> None:
        """Retain VTK backend errors so a failed render is not reported as ready."""
        details = " ".join(str(value).strip() for value in args if value is not None)
        if not details:
            try:
                source = caller.GetClassName()
            except Exception:
                source = "VTK renderer"
            details = f"{source} reported {event}"
        self._last_vtk_error = details[:1000]

    def _on_qt_gl_initialized(self) -> None:
        if self._closing or self._cpu_backend_active:
            return
        self._qt_context_ready = True
        if not self._vtk_interactor_initialized:
            self._initialize_vtk_interactor()

    def _on_qvtk_paint_error(self, error) -> None:
        reason = f"Qt-managed VTK OpenGL render failed: {error}"
        self._last_vtk_error = reason[:1000]
        self._qt_context_probe_timer.stop()
        QTimer.singleShot(0, lambda message=reason: self._activate_cpu_fallback(message))

    def _on_qvtk_paint(self) -> None:
        if self._closing or self._cpu_backend_active or self.vtk_widget is None:
            return
        if self._last_vtk_error:
            first_error = self._last_vtk_error
            try:
                gpu_failed = (
                    not self._qt_cpu_retry_scheduled
                    and self._mapper is not None
                    and self._mapper.GetLastUsedRenderMode()
                    == vtk.vtkSmartVolumeMapper.GPURenderMode
                )
            except Exception:
                gpu_failed = False
            if gpu_failed:
                try:
                    self._mapper.SetRequestedRenderModeToRayCast()
                    self._qt_cpu_retry_scheduled = True
                    self._last_vtk_error = None
                    self.statusMessage.emit(
                        "GPU volume rendering failed; retrying with VTK CPU ray casting."
                    )
                    self.vtk_widget.Render()
                    return
                except Exception as exc:
                    first_error = f"{first_error}; VTK CPU ray-casting retry failed: {exc}"
            self._qt_context_probe_timer.stop()
            QTimer.singleShot(
                0,
                lambda message=first_error: self._activate_cpu_fallback(message),
            )
            return

        render_window = self.vtk_widget.GetRenderWindow()
        try:
            capabilities = str(render_window.ReportCapabilities() or "")
        except Exception:
            capabilities = ""
        lowered = capabilities.lower()
        if "display id not set" in lowered or "no active opengl context" in lowered:
            self._qt_context_probe_timer.stop()
            QTimer.singleShot(
                0,
                lambda: self._activate_cpu_fallback(
                    "QOpenGLWidget did not provide an active VTK OpenGL context."
                ),
            )
            return
        try:
            context = self.vtk_widget.context()
            context_valid = context is not None and bool(context.isValid())
        except Exception:
            context_valid = False
        if context_valid or capabilities.strip():
            self._render_context_verified = True
            if self._qt_cpu_retry_scheduled:
                self._volume_render_fallback_used = True
                self._qt_cpu_retry_scheduled = False
                self.statusMessage.emit("VTK volume is rendering with CPU ray casting.")
            self._qt_context_probe_timer.stop()

    def _on_qt_context_probe_timeout(self) -> None:
        if not self._closing and not self._cpu_backend_active and not self._render_context_verified:
            self._activate_cpu_fallback(
                "Qt did not confirm a usable OpenGL context for the VTK view."
            )

    def _on_cpu_render_error(self, message: str) -> None:
        self.statusMessage.emit(str(message))

    def _use_cpu_preview(self) -> None:
        """Offer an explicit recovery path for a silently blank GPU viewport."""
        if self._closing or self._cpu_backend_active:
            return
        if self._activate_cpu_fallback("CPU preview selected by the user"):
            self._cpu_renderer.reset_camera()
            self._cpu_renderer.request_render()

    def _activate_cpu_fallback(self, reason: str) -> bool:
        """Switch to the independent software renderer after VTK cannot render."""
        if not self._require_gui_thread("CPU renderer activation"):
            return False
        if not self._cpu_backend_active:
            self._invalidate_surface_requests()
        if not self._cpu_backend_active and self._renderer is not None:
            try:
                camera = self._renderer.GetActiveCamera()
                parallel_scale = (
                    float(camera.GetParallelScale())
                    if camera.GetParallelProjection()
                    else None
                )
                self._cpu_renderer.adopt_camera(
                    camera.GetPosition(),
                    camera.GetFocalPoint(),
                    parallel_scale=parallel_scale,
                    view_angle=float(camera.GetViewAngle()),
                )
            except Exception:
                pass
        self._cpu_backend_active = True
        button = getattr(self, "btn_cpu_preview", None)
        if button is not None:
            button.setEnabled(False)
        self._cpu_render_reason = str(reason or "VTK/OpenGL rendering is unavailable")[:1000]
        if self.vtk_widget is not None:
            self.vtk_widget.hide()
        cpu_renderer = getattr(self, "_cpu_renderer", None)
        if cpu_renderer is None:
            self.statusMessage.emit(
                f"VTK 3D rendering failed and the CPU renderer is unavailable: {self._cpu_render_reason}"
            )
            return False
        cpu_renderer.show()
        cpu_renderer.request_render()
        self.statusMessage.emit(
            "Using the independent CPU 3D preview (lower resolution and potentially slower). "
            f"Reason: {self._cpu_render_reason}"
        )
        return True

    def _remember_pick_press(self, _obj=None, _event=None) -> None:
        if not self._require_gui_thread("segmentation pick input"):
            return
        if self._iren is None:
            return
        try:
            self._pick_press_position = tuple(int(v) for v in self._iren.GetEventPosition())
        except Exception:
            self._pick_press_position = None

    def _pick_selected_mask(self, _obj=None, _event=None) -> None:
        """Emit a patient-space point when a click lands on the selected mask."""
        if not self._require_gui_thread("segmentation surface picking"):
            return
        start = self._pick_press_position
        self._pick_press_position = None
        if (
            self._closing or self._iren is None or self._renderer is None
            or self._picker is None or self._mask_actor is None
            or not self._mask_actor.GetVisibility()
        ):
            return
        try:
            actor_property = self._mask_actor.GetProperty()
            opacity = float(actor_property.GetOpacity())
            if not np.isfinite(opacity) or opacity <= 0.0:
                return
            x, y = (int(v) for v in self._iren.GetEventPosition())
            if start is not None and (x - start[0]) ** 2 + (y - start[1]) ** 2 > 25:
                return  # Treat a camera drag as navigation, not a point selection.
            self._picker.PickFromListOn()
            self._picker.InitializePickList()
            self._picker.AddPickList(self._mask_actor)
            if not self._picker.Pick(x, y, 0.0, self._renderer):
                return
            point = self._picker.GetPickPosition()
            self.pointPicked.emit(float(point[0]), float(point[1]), float(point[2]))
        except (AttributeError, OverflowError, RuntimeError, TypeError, ValueError):
            return

    def has_volume(self) -> bool:
        return self._image_data is not None or self._cpu_renderer.has_volume

    def _install_cpu_volume(
        self,
        volume_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        modality: str,
        scalar_range: tuple[float, float] | None,
        origin_xyz,
        direction_xyz,
    ) -> None:
        self._invalidate_surface_requests()
        self._remove_surface_actor()
        self._remove_mask_actor()
        for organ_id in tuple(getattr(self, "_organ_actors", {})):
            self._remove_organ_actor_internal(organ_id)
        getattr(self, "_organ_sources", {}).clear()
        getattr(self, "_organ_mesh_cache", {}).clear()
        self._cpu_mask_spec = None
        self._cpu_segment_spec = None
        self._volume_origin_xyz = tuple(float(value) for value in origin_xyz)
        self._volume_direction_xyz = (
            np.eye(3, dtype=np.float64)
            if direction_xyz is None
            else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3).copy()
        )
        self._cpu_renderer.set_volume(
            volume_zyx,
            spacing_xyz,
            scalar_range=scalar_range,
            origin_xyz=origin_xyz,
            direction_xyz=direction_xyz,
            modality=modality,
        )
        self._volume_np = np.asarray(volume_zyx)
        self._spacing_xyz = tuple(float(value) for value in spacing_xyz)
        self._scalar_range = self._cpu_renderer._scalar_range
        self._modality = modality
        self._cpu_renderer.set_preset(
            self.preset_combo.currentText(), self.opacity_slider.value() / 100.0
        )
        self._cpu_renderer.set_volume_visible(self.chk_volume.isChecked())
        self._cpu_renderer.set_segmentation_visible(self.chk_mask.isChecked())
        self._reset_clip()
        if not self._vtk_ok:
            self._cpu_backend_active = True
            self._cpu_render_reason = "VTK is not installed; using the independent CPU renderer."
        if self._cpu_backend_active:
            if self.vtk_widget is not None:
                self.vtk_widget.hide()
            self._cpu_renderer.show()
            self._cpu_renderer.request_render()

    def set_volume(
        self,
        volume_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        modality: str = "CT",
        *,
        scalar_range: tuple[float, float] | None = None,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ) -> None:
        """Synchronous compatibility path; interactive workspaces use async."""
        if not self._require_gui_thread("volume installation"):
            return
        if self._closing:
            return
        self._volume_generation += 1
        self._cancel_handle("_volume_task")
        if not self._vtk_ok:
            try:
                self._install_cpu_volume(
                    volume_zyx,
                    spacing_xyz,
                    modality,
                    scalar_range,
                    origin_xyz,
                    direction_xyz,
                )
                self.volumeReady.emit()
                self.statusMessage.emit("3D volume ready using CPU software rendering.")
            except Exception as exc:
                self.statusMessage.emit(f"3D CPU volume setup failed: {exc}")
            return
        try:
            image_data, buffer = _numpy_to_vtk_image(
                volume_zyx, spacing_xyz, origin_xyz, direction_xyz,
                deep=False, return_buffer=True,
            )
            if scalar_range is None:
                scalar_range = _finite_scalar_range(volume_zyx)
            self._install_volume_data(
                image_data,
                buffer,
                volume_zyx,
                spacing_xyz,
                modality,
                scalar_range,
                origin_xyz=origin_xyz,
                direction_xyz=direction_xyz,
            )
        except Exception as exc:
            self.statusMessage.emit(f"3D volume build failed: {exc}")

    def set_volume_async(
        self,
        volume_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        modality: str = "CT",
        *,
        scalar_range: tuple[float, float] | None = None,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ):
        """Prepare volume data off-thread; install on the GUI/render thread."""
        if not self._require_gui_thread("volume request"):
            return None
        if self._closing:
            return None
        from ..qt_tasks import run_background_task

        if not self._vtk_ok:
            self._volume_generation += 1
            generation = self._volume_generation
            self._cancel_handle("_volume_task")
            self.statusMessage.emit("Preparing volume for the CPU 3D renderer...")

            def cpu_work(progress=None):
                if progress:
                    progress(0, 1, "Preparing CPU volume range...")
                data_range = (
                    scalar_range
                    if scalar_range is not None
                    else _finite_scalar_range(volume_zyx)
                )
                if progress:
                    progress(1, 1, "Installing CPU 3D volume...")
                return data_range

            def cpu_current() -> bool:
                return not self._closing and generation == self._volume_generation

            def cpu_ready(data_range):
                if not self._require_gui_thread("CPU volume installation") or not cpu_current():
                    return
                self._volume_task = None
                try:
                    self._install_cpu_volume(
                        volume_zyx,
                        spacing_xyz,
                        modality,
                        data_range,
                        origin_xyz,
                        direction_xyz,
                    )
                    self.volumeReady.emit()
                    self.statusMessage.emit("3D volume ready using CPU software rendering.")
                except Exception as exc:
                    self.statusMessage.emit(f"3D CPU volume setup failed: {exc}")

            def cpu_failed(message):
                if cpu_current():
                    self._volume_task = None
                    self.statusMessage.emit(f"3D CPU volume setup failed: {message}")

            def cpu_cancelled():
                if cpu_current():
                    self._volume_task = None
                    self.statusMessage.emit("CPU 3D volume preparation cancelled.")

            self._volume_task = run_background_task(
                self,
                title="Prepare CPU 3D Volume",
                label="Preparing volume for the CPU 3D renderer...",
                fn=cpu_work,
                on_done=cpu_ready,
                on_error=cpu_failed,
                on_cancel=cpu_cancelled,
                maximum=1,
                cancellable=True,
                modal=False,
                minimum_duration_ms=350,
            )
            return self._volume_task

        self._volume_generation += 1
        generation = self._volume_generation
        self._cancel_handle("_volume_task")
        self.statusMessage.emit("Preparing 3D volume in the background...")

        def work(progress=None):
            if progress:
                progress(0, 1, "Preparing VTK volume data...")
            image_data, buffer = _numpy_to_vtk_image(
                volume_zyx, spacing_xyz, origin_xyz, direction_xyz,
                deep=False, return_buffer=True,
            )
            data_range = (
                scalar_range
                if scalar_range is not None
                else _finite_scalar_range(volume_zyx)
            )
            if progress:
                progress(1, 1, "Installing 3D volume...")
            return image_data, buffer, data_range

        def current() -> bool:
            return not self._closing and generation == self._volume_generation

        def ready(result):
            if not self._require_gui_thread("volume result installation") or not current():
                return
            self._volume_task = None
            image_data, buffer, data_range = result
            try:
                self._install_volume_data(
                    image_data,
                    buffer,
                    volume_zyx,
                    spacing_xyz,
                    modality,
                    data_range,
                    origin_xyz=origin_xyz,
                    direction_xyz=direction_xyz,
                )
                self.volumeReady.emit()
            except Exception as exc:
                self.statusMessage.emit(f"3D volume build failed: {exc}")

        def failed(message):
            if not current():
                return
            self._volume_task = None
            self.statusMessage.emit(f"3D volume build failed: {message}")

        def cancelled():
            if not current():
                return
            self._volume_task = None
            self.statusMessage.emit("3D volume preparation cancelled.")

        self._volume_task = run_background_task(
            self,
            title="Prepare 3D Volume",
            label="Preparing volume for 3D rendering...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        return self._volume_task

    def _install_volume_data(
        self,
        image_data,
        buffer: np.ndarray,
        volume_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        modality: str,
        scalar_range: tuple[float, float],
        *,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ) -> None:
        if not self._require_gui_thread("VTK volume installation"):
            return
        # Any meshes made from the previous image are no longer valid. Do not
        # let a slow filter install an actor against the newly installed volume.
        self._invalidate_surface_requests()
        self._remove_surface_actor()
        self._remove_mask_actor()
        for organ_id in tuple(getattr(self, "_organ_actors", {})):
            self._remove_organ_actor_internal(organ_id)
        getattr(self, "_organ_sources", {}).clear()
        getattr(self, "_organ_mesh_cache", {}).clear()
        self._cpu_mask_spec = None
        self._cpu_segment_spec = None
        self._volume_origin_xyz = tuple(float(value) for value in origin_xyz)
        self._volume_direction_xyz = (
            np.eye(3, dtype=np.float64)
            if direction_xyz is None
            else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3).copy()
        )
        vmin, vmax = map(float, scalar_range)
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            raise ValueError("Volume scalar range must contain two finite values")
        if vmax <= vmin:
            vmax = vmin + 1.0
        self._image_data = image_data
        self._volume_buffer = buffer
        self._scalar_range = (vmin, vmax)
        self._spacing_xyz = tuple(float(v) for v in spacing_xyz)
        self._volume_np = volume_zyx
        self._modality = modality
        self._cpu_renderer.set_volume(
            volume_zyx,
            spacing_xyz,
            scalar_range=(vmin, vmax),
            origin_xyz=origin_xyz,
            direction_xyz=direction_xyz,
            modality=modality,
        )
        self._cpu_renderer.set_preset(
            self.preset_combo.currentText(), self.opacity_slider.value() / 100.0
        )
        self._cpu_renderer.set_volume_visible(self.chk_volume.isChecked())
        self._cpu_renderer.set_segmentation_visible(self.chk_mask.isChecked())
        if self._cpu_backend_active:
            if self.vtk_widget is not None:
                self.vtk_widget.hide()
            self._cpu_renderer.show()

        self._build_volume_actor()
        self._apply_preset_name(self.preset_combo.currentText())
        self._reset_clip()
        self._renderer.ResetCamera()
        self._render()
        if self._last_vtk_error is None:
            if self._volume_render_fallback_used:
                self.statusMessage.emit("3D volume ready using CPU ray casting.")
            else:
                self.statusMessage.emit("3D volume ready.")

    def _cancel_handle(self, attribute: str) -> None:
        handle = getattr(self, attribute, None)
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass
        setattr(self, attribute, None)

    @staticmethod
    def _request_cancel(handle) -> None:
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass

    def _invalidate_surface_requests(self) -> None:
        """Invalidate and cooperatively cancel filters using the current image."""
        self._surface_generation += 1
        self._mask_generation += 1
        self._pending_surface_request = None
        self._pending_mask_request = None
        self._pending_segment_surface_request = None
        self._organ_generation = getattr(self, "_organ_generation", 0) + 1
        self._pending_organ_specs = {}
        getattr(self, "_running_organ_specs", {}).clear()
        self._cpu_overlay_generation = getattr(self, "_cpu_overlay_generation", 0) + 1
        self._request_cancel(getattr(self, "_cpu_overlay_task", None))
        self._request_cancel(self._surface_task)
        self._request_cancel(self._mask_surface_task)
        self._request_cancel(self._segment_surface_task)
        self._request_cancel(getattr(self, "_organ_surface_task", None))

    def _remove_surface_actor(self) -> None:
        if self._vtk_ok and self._renderer is not None and self._surface_actor is not None:
            try:
                self._renderer.RemoveActor(self._surface_actor)
            except Exception:
                pass
        self._surface_actor = None
        self._surface_mapper = None
        self._surface_pipeline = None

    def _remove_mask_actor(self) -> None:
        if self._vtk_ok and self._renderer is not None and self._mask_actor is not None:
            try:
                self._renderer.RemoveActor(self._mask_actor)
            except Exception:
                pass
        self._mask_actor = None
        self._mask_mapper = None
        self._mask_pipeline = None

    def shutdown_background(self) -> None:
        """Cancel work and finalize the native VTK context on the GUI thread."""
        if not self._require_gui_thread("VTK window shutdown"):
            return
        if self._closing:
            return
        self._closing = True
        self._qt_context_probe_timer.stop()
        self._cpu_renderer.shutdown()
        self._volume_generation += 1
        self._invalidate_surface_requests()
        handles = (
            self._volume_task,
            self._surface_task,
            self._mask_surface_task,
            self._segment_surface_task,
            getattr(self, "_organ_surface_task", None),
            getattr(self, "_cpu_overlay_task", None),
        )
        for handle in handles:
            self._request_cancel(handle)
            if handle is not None:
                try:
                    from ..background import stop_thread
                    stop_thread(handle.thread, timeout_ms=0)
                except Exception:
                    pass
        self._pending_surface_request = None
        self._pending_mask_request = None
        self._pending_segment_surface_request = None
        self._pending_organ_specs = {}
        self._running_organ_specs.clear()
        self._organ_surface_task = None
        self._cpu_overlay_generation += 1
        self._cpu_overlay_task = None
        self._organ_sources.clear()
        self._organ_actors.clear()
        self._organ_mesh_cache.clear()
        self._volume_task = None
        self._surface_task = None
        self._mask_surface_task = None
        self._segment_surface_task = None
        try:
            if self._iren is not None:
                for observer_id in self._pick_observer_ids:
                    self._iren.RemoveObserver(observer_id)
        except Exception:
            pass
        self._pick_observer_ids = []
        try:
            if self.vtk_widget is not None:
                render_window = self.vtk_widget.GetRenderWindow()
                if self._render_window_error_observer_id is not None:
                    render_window.RemoveObserver(self._render_window_error_observer_id)
            if self._mapper is not None and self._mapper_error_observer_id is not None:
                self._mapper.RemoveObserver(self._mapper_error_observer_id)
        except Exception:
            pass
        self._render_window_error_observer_id = None
        self._mapper_error_observer_id = None
        vtk_widget = getattr(self, "vtk_widget", None)
        if vtk_widget is not None and not getattr(self, "_vtk_finalized", False):
            try:
                if self._orientation_widget is not None and self._orientation_widget_enabled:
                    self._orientation_widget.SetEnabled(0)
                vtk_widget.Finalize()
                self._vtk_finalized = True
            except Exception as exc:  # noqa: BLE001 -- surface all VTK cleanup failures to the user.
                self.statusMessage.emit(f"VTK render-window finalization failed: {exc}")
            self._vtk_interactor_initialized = False
            self._orientation_widget_enabled = False
            try:
                vtk_widget.close()
            except RuntimeError as exc:
                self.statusMessage.emit(f"Could not close QVTK child widget: {exc}")

    def _build_volume_actor(self) -> None:
        if self._volume is not None:
            try:
                self._renderer.RemoveVolume(self._volume)
            except Exception:
                pass
        if self._mapper is not None and self._mapper_error_observer_id is not None:
            try:
                self._mapper.RemoveObserver(self._mapper_error_observer_id)
            except Exception:
                pass
        self._mapper_error_observer_id = None
        self._volume_render_fallback_used = False
        self._qt_cpu_retry_scheduled = False
        mapper = vtk.vtkSmartVolumeMapper()
        try:
            mapper.SetInputData(self._image_data)
        except Exception:
            mapper.SetInputDataObject(self._image_data)
        try:
            self._mapper_error_observer_id = int(
                mapper.AddObserver(vtk.vtkCommand.ErrorEvent, self._on_vtk_error)
            )
        except Exception:
            self._mapper_error_observer_id = None
        try:
            # Let VTK choose GPU or CPU ray casting based on the active render
            # backend. Forcing GPU mode can leave the 3D panel blank on systems
            # whose OpenGL context lacks the needed 3D texture/shader support.
            mapper.SetRequestedRenderModeToDefault()
        except Exception:
            pass

        prop = vtk.vtkVolumeProperty()
        prop.ShadeOn()
        prop.SetInterpolationTypeToLinear()
        prop.SetAmbient(0.2)
        prop.SetDiffuse(0.7)
        prop.SetSpecular(0.25)
        prop.SetSpecularPower(15.0)

        volume = vtk.vtkVolume()
        volume.SetMapper(mapper)
        volume.SetProperty(prop)
        volume.SetVisibility(1 if self.chk_volume.isChecked() else 0)
        self._renderer.AddVolume(volume)
        self._volume = volume
        self._mapper = mapper
        self._property = prop

    def _apply_preset_name(self, name: str) -> None:
        if not self._require_gui_thread("volume preset update"):
            return
        self._cpu_renderer.set_preset(name, self.opacity_slider.value() / 100.0)
        if (
            self._cpu_backend_active
            or not self._vtk_ok
            or self._image_data is None
            or self._property is None
        ):
            return
        vmin, vmax = self._scalar_range
        name = (name or "").lower()
        ctf = vtk.vtkColorTransferFunction()
        otf = vtk.vtkPiecewiseFunction()
        gtf = vtk.vtkPiecewiseFunction()
        gtf.AddPoint(vmin, 0.0)
        gtf.AddPoint(vmax, 0.5)

        def wl(center, width):
            return center - width / 2.0, center + width / 2.0

        try:
            self._mapper.SetBlendModeToComposite()
        except Exception:
            pass
        self._property.ShadeOn()
        opacity_scale = max(0.05, self.opacity_slider.value() / 100.0)

        if "skull" in name:
            # Head CT skull/bone reconstruction: emphasize bone, suppress soft tissue
            lo, hi = 180.0, 2500.0
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(100, 0.65, 0.45, 0.35)
            ctf.AddRGBPoint(lo, 0.86, 0.80, 0.72)
            ctf.AddRGBPoint(500, 0.95, 0.92, 0.85)
            ctf.AddRGBPoint(hi, 1.0, 1.0, 0.96)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(120, 0.0)
            otf.AddPoint(lo, 0.03 * opacity_scale)
            otf.AddPoint(300, 0.35 * opacity_scale)
            otf.AddPoint(700, 0.75 * opacity_scale)
            otf.AddPoint(hi, 0.95 * opacity_scale)
            gtf.AddPoint(vmin, 0.0)
            gtf.AddPoint(lo, 0.2)
            gtf.AddPoint(vmax, 0.8)
            # also prime isosurface threshold for skull
            if hasattr(self, 'iso_spin'):
                self.iso_spin.blockSignals(True)
                self.iso_spin.setValue(250)
                self.iso_spin.blockSignals(False)
        elif "trunk bone" in name or ("trunk" in name and "bone" in name):
            lo, hi = 200.0, 2500.0
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(150, 0.7, 0.6, 0.5)
            ctf.AddRGBPoint(lo, 0.86, 0.80, 0.72)
            ctf.AddRGBPoint(600, 0.96, 0.92, 0.84)
            ctf.AddRGBPoint(hi, 1.0, 1.0, 0.96)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(150, 0.0)
            otf.AddPoint(lo, 0.05 * opacity_scale)
            otf.AddPoint(500, 0.45 * opacity_scale)
            otf.AddPoint(1200, 0.85 * opacity_scale)
            otf.AddPoint(vmax, 0.9 * opacity_scale)
            if hasattr(self, 'iso_spin'):
                self.iso_spin.blockSignals(True)
                self.iso_spin.setValue(250)
                self.iso_spin.blockSignals(False)
        elif "abdomen" in name and "soft" in name:
            lo, hi = wl(40, 350)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(-100, 0.45, 0.2, 0.15)
            ctf.AddRGBPoint(lo, 0.75, 0.35, 0.28)
            ctf.AddRGBPoint(80, 0.88, 0.62, 0.52)
            ctf.AddRGBPoint(hi, 0.96, 0.90, 0.80)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(-150, 0.0)
            otf.AddPoint(lo, 0.02 * opacity_scale)
            otf.AddPoint(80, 0.18 * opacity_scale)
            otf.AddPoint(hi, 0.35 * opacity_scale)
            otf.AddPoint(vmax, 0.45 * opacity_scale)
        elif "bone" in name:
            lo, hi = wl(400, 1500)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(lo, 0.75, 0.72, 0.68)
            ctf.AddRGBPoint((lo+hi)/2, 0.93, 0.88, 0.78)
            ctf.AddRGBPoint(hi, 1.0, 1.0, 0.95)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(lo, 0.0)
            otf.AddPoint((lo+hi)/2, 0.15 * opacity_scale)
            otf.AddPoint(hi, 0.75 * opacity_scale)
            otf.AddPoint(vmax, 0.85 * opacity_scale)
        elif "soft" in name:
            lo, hi = wl(40, 400)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(lo, 0.55, 0.25, 0.20)
            ctf.AddRGBPoint((lo+hi)/2, 0.82, 0.55, 0.45)
            ctf.AddRGBPoint(hi, 0.95, 0.85, 0.75)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(lo, 0.0)
            otf.AddPoint((lo+hi)/2, 0.10 * opacity_scale)
            otf.AddPoint(hi, 0.35 * opacity_scale)
            otf.AddPoint(vmax, 0.50 * opacity_scale)
        elif "angio" in name or "vessel" in name:
            lo, hi = wl(300, 600)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(lo, 0.8, 0.1, 0.1)
            ctf.AddRGBPoint((lo+hi)/2, 0.95, 0.35, 0.2)
            ctf.AddRGBPoint(hi, 1.0, 0.85, 0.6)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(lo, 0.0)
            otf.AddPoint((lo+hi)/2, 0.20 * opacity_scale)
            otf.AddPoint(hi, 0.75 * opacity_scale)
            otf.AddPoint(vmax, 0.9 * opacity_scale)
        elif "lung" in name:
            lo, hi = wl(-500, 1200)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(-900, 0.2, 0.25, 0.7)
            ctf.AddRGBPoint(lo, 0.6, 0.7, 0.85)
            ctf.AddRGBPoint(hi, 0.95, 0.95, 0.95)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(-900, 0.0)
            otf.AddPoint(-500, 0.05 * opacity_scale)
            otf.AddPoint(lo, 0.12 * opacity_scale)
            otf.AddPoint(hi, 0.35 * opacity_scale)
            otf.AddPoint(vmax, 0.5 * opacity_scale)
        elif "minip" in name:
            ctf.AddRGBPoint(vmin, 1.0, 1.0, 1.0)
            ctf.AddRGBPoint(vmax, 0.0, 0.0, 0.0)
            otf.AddPoint(vmin, 0.9)
            otf.AddPoint(vmax, 0.0)
            self._property.ShadeOff()
            try:
                self._mapper.SetBlendModeToMinimumIntensity()
            except Exception:
                pass
        elif "mip" in name:
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(vmax, 1.0)
            self._property.ShadeOff()
            try:
                self._mapper.SetBlendModeToMaximumIntensity()
            except Exception:
                pass
        elif "iso" in name:
            lo, hi = wl(300, 400)
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(lo, 0.85, 0.75, 0.6)
            ctf.AddRGBPoint(hi, 0.95, 0.9, 0.8)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(lo - 1, 0.0)
            otf.AddPoint(lo, 0.8 * opacity_scale)
            otf.AddPoint(vmax, 0.9 * opacity_scale)
        else:
            ctf.AddRGBPoint(vmin, 0.0, 0.0, 0.0)
            ctf.AddRGBPoint(vmax, 1.0, 1.0, 1.0)
            otf.AddPoint(vmin, 0.0)
            otf.AddPoint(vmax, 0.8 * opacity_scale)

        self._property.SetColor(ctf)
        self._property.SetScalarOpacity(otf)
        self._property.SetGradientOpacity(gtf)
        self._render()

    def _on_opacity_changed(self, _value: int) -> None:
        self._apply_preset_name(self.preset_combo.currentText())

    def _render(self) -> bool:
        require_gui_thread = getattr(self, "_require_gui_thread", None)
        if callable(require_gui_thread) and not require_gui_thread("3D rendering"):
            return False
        if getattr(self, "_cpu_backend_active", False):
            cpu_renderer = getattr(self, "_cpu_renderer", None)
            if cpu_renderer is None:
                return False
            cpu_renderer.request_render()
            return True
        if not self._vtk_ok or not self.vtk_widget:
            activate = getattr(self, "_activate_cpu_fallback", None)
            if callable(activate):
                return bool(activate("VTK renderer is unavailable"))
            return False

        refresh_binding = getattr(self, "_refresh_native_window_binding", None)
        if callable(refresh_binding) and not refresh_binding():
            reason = getattr(self, "_last_vtk_error", None) or "VTK native-window binding failed"
            activate = getattr(self, "_activate_cpu_fallback", None)
            return bool(activate(reason)) if callable(activate) else False
        if not self._vtk_interactor_initialized:
            self._schedule_vtk_initialization()
            return True
        render_window = self.vtk_widget.GetRenderWindow()
        if getattr(self, "_qt_managed_render_window", False):
            self._last_vtk_error = None
            try:
                # QVTK's Qt-native Render() schedules paintGL; the VTK render
                # itself must run while QOpenGLWidget's context is current.
                self.vtk_widget.Render()
                return True
            except Exception as exc:
                self._last_vtk_error = str(exc)
                return bool(self._activate_cpu_fallback(self._last_vtk_error))

        def context_error(capabilities: str) -> str | None:
            lowered = capabilities.lower()
            if any(
                marker in lowered
                for marker in (
                    "display id not set",
                    "no active opengl context",
                    "no current opengl context",
                    "no current context",
                )
            ):
                return (
                    "VTK has no active OpenGL context (ReportCapabilities indicates "
                    "that the display/context is unavailable)."
                )
            return None

        if not self._render_context_verified:
            try:
                capabilities = str(render_window.ReportCapabilities() or "")
            except Exception:
                capabilities = ""
            unavailable = context_error(capabilities)
            if unavailable:
                self._last_vtk_error = unavailable
                activate = getattr(self, "_activate_cpu_fallback", None)
                return bool(activate(unavailable)) if callable(activate) else False
            if capabilities.strip():
                self._render_context_verified = True

        def render_once() -> bool:
            self._last_vtk_error = None
            try:
                render_window.Render()
            except Exception as exc:
                self._last_vtk_error = str(exc)
            if self._last_vtk_error is None and not self._render_context_verified:
                try:
                    capabilities = str(render_window.ReportCapabilities() or "")
                except Exception:
                    capabilities = ""
                unavailable = context_error(capabilities)
                if unavailable:
                    self._last_vtk_error = unavailable
                elif capabilities.strip():
                    self._render_context_verified = True
            return self._last_vtk_error is None

        if render_once():
            return True

        first_error = self._last_vtk_error or "Unknown VTK render error"
        context_unavailable = "no active opengl context" in first_error.lower()
        try:
            gpu_failed = (
                not context_unavailable
                and self._mapper is not None
                and self._mapper.GetLastUsedRenderMode()
                == vtk.vtkSmartVolumeMapper.GPURenderMode
            )
        except Exception:
            gpu_failed = False

        if gpu_failed:
            try:
                self._mapper.SetRequestedRenderModeToRayCast()
                if render_once():
                    self._volume_render_fallback_used = True
                    self.statusMessage.emit(
                        "GPU volume rendering failed; VTK recovered using CPU ray casting."
                    )
                    return True
                fallback_error = self._last_vtk_error or "Unknown VTK CPU fallback error"
            except Exception as exc:
                fallback_error = str(exc)
            self._last_vtk_error = f"{first_error}; VTK CPU ray-casting fallback failed: {fallback_error}"
        else:
            self._last_vtk_error = first_error

        activate = getattr(self, "_activate_cpu_fallback", None)
        if callable(activate):
            return bool(activate(self._last_vtk_error))
        self.statusMessage.emit(f"VTK 3D rendering failed: {self._last_vtk_error}")
        return False

    def reset_camera(self) -> None:
        if not self._require_gui_thread("camera update"):
            return
        self._cpu_renderer.reset_camera()
        if self._cpu_backend_active or not self._vtk_ok or not self._renderer:
            self._render()
            return
        self._renderer.ResetCamera()
        self._render()

    def set_camera_view(self, name: str) -> None:
        """Set camera to a standard anatomical view."""
        if not self._require_gui_thread("camera update"):
            return
        self._cpu_renderer.set_camera_view(name)
        if self._cpu_backend_active or not self._vtk_ok or not self._renderer:
            self._render()
            return
        cam = self._renderer.GetActiveCamera()
        fp = cam.GetFocalPoint()
        dist = cam.GetDistance()
        if dist <= 0:
            self._renderer.ResetCamera()
            dist = cam.GetDistance()
            fp = cam.GetFocalPoint()
        # VTK world coordinates are patient LPS: +X=left, +Y=posterior,
        # +Z=superior. Camera labels name the patient side being viewed from.
        name = name.lower()
        if name == 'anterior':
            cam.SetPosition(fp[0], fp[1] - dist, fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'posterior':
            cam.SetPosition(fp[0], fp[1] + dist, fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'left':
            cam.SetPosition(fp[0] + dist, fp[1], fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'right':
            cam.SetPosition(fp[0] - dist, fp[1], fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'superior':
            cam.SetPosition(fp[0], fp[1], fp[2] + dist)
            cam.SetViewUp(0, -1, 0)
        elif name == 'inferior':
            cam.SetPosition(fp[0], fp[1], fp[2] - dist)
            cam.SetViewUp(0, 1, 0)
        self._renderer.ResetCameraClippingRange()
        self._render()

    # ---------- Isosurface (bone/skull) ----------

    def _on_surface_toggled(self, checked: bool) -> None:
        if not self._require_gui_thread("isosurface visibility update"):
            return
        if checked:
            self._update_surface_from_spin()
        else:
            self._surface_generation += 1
            self._pending_surface_request = None
            self._request_cancel(self._surface_task)
            self._remove_surface_actor()
            self._cpu_renderer.clear_surface()
            self._render()

    def _update_surface_from_spin(self) -> None:
        if not self._require_gui_thread("isosurface control update"):
            return
        if not self.chk_surface.isChecked():
            self.chk_surface.blockSignals(True)
            self.chk_surface.setChecked(True)
            self.chk_surface.blockSignals(False)
        self.set_isosurface_async(float(self.iso_spin.value()))

    def set_isosurface_async(
        self,
        threshold: float,
        color=(0.92, 0.86, 0.76),
        opacity=1.0,
    ):
        """Extract/smooth a bone surface on a worker, then install its actor."""
        if not self._require_gui_thread("isosurface request"):
            return None
        if self._closing or not self._cpu_renderer.has_volume:
            return None
        self._cpu_renderer.set_isosurface(threshold, color, opacity)
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None or self._image_data is None:
            self._surface_generation += 1
            self._pending_surface_request = None
            self._request_cancel(self._surface_task)
            self._remove_surface_actor()
            self._render()
            self.statusMessage.emit(
                f"CPU isosurface preview prepared at {float(threshold):.0f} HU."
            )
            return None
        self._surface_generation += 1
        self._pending_surface_request = (
            float(threshold), tuple(color), float(opacity),
            self._surface_generation, self._volume_generation,
        )
        if self._surface_task is not None:
            self._request_cancel(self._surface_task)
            return self._surface_task
        return self._start_pending_surface()

    def _start_pending_surface(self):
        request = self._pending_surface_request
        if request is None or self._closing or self._surface_task is not None:
            return self._surface_task
        from ..qt_tasks import run_background_task

        threshold, color, opacity, generation, volume_generation = request
        self._pending_surface_request = None
        source_image = self._image_data
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._surface_task is handle:
                self._surface_task = None

        def current() -> bool:
            return (
                not self._closing
                and generation == self._surface_generation
                and volume_generation == self._volume_generation
            )

        def work(progress=None):
            if progress:
                progress(0, 1, "Extracting and smoothing surface...")
            marching = vtk.vtkMarchingCubes()
            marching.SetInputData(source_image)
            marching.SetValue(0, threshold)
            marching.ComputeNormalsOn()
            marching.Update()
            smoother = vtk.vtkWindowedSincPolyDataFilter()
            smoother.SetInputConnection(marching.GetOutputPort())
            smoother.SetNumberOfIterations(15)
            smoother.SetPassBand(0.1)
            smoother.FeatureEdgeSmoothingOff()
            smoother.BoundarySmoothingOff()
            smoother.NonManifoldSmoothingOn()
            smoother.NormalizeCoordinatesOn()
            smoother.Update()
            output = vtk.vtkPolyData()
            output.ShallowCopy(smoother.GetOutput())
            if progress:
                progress(1, 1, "Installing surface...")
            return output, marching, smoother

        def ready(result):
            if not self._require_gui_thread("isosurface result installation"):
                return
            clear_handle()
            if current():
                output, marching, smoother = result
                try:
                    self._remove_surface_actor()
                    mapper = vtk.vtkPolyDataMapper()
                    mapper.SetInputData(output)
                    mapper.ScalarVisibilityOff()
                    actor = vtk.vtkActor()
                    actor.SetMapper(mapper)
                    actor.GetProperty().SetColor(*color)
                    actor.GetProperty().SetOpacity(opacity)
                    actor.GetProperty().SetInterpolationToPhong()
                    actor.GetProperty().SetSpecular(0.25)
                    actor.GetProperty().SetSpecularPower(20)
                    self._renderer.AddActor(actor)
                    self._surface_actor = actor
                    self._surface_mapper = mapper
                    self._surface_pipeline = (output, marching, smoother)
                    if self._clip_planes is not None:
                        mapper.SetClippingPlanes(self._clip_planes)
                    self.statusMessage.emit(f"Isosurface extracted at {threshold:.0f} HU.")
                    self._render()
                except Exception as exc:
                    self.statusMessage.emit(f"Isosurface failed: {exc}")
            elif self._pending_surface_request is None and not self._closing:
                self.statusMessage.emit("Surface update discarded because the volume changed.")
            if self._pending_surface_request is not None:
                self._start_pending_surface()

        def failed(message):
            clear_handle()
            if current():
                self.statusMessage.emit(f"Isosurface failed: {message}")
            if self._pending_surface_request is not None:
                self._start_pending_surface()

        def cancelled():
            clear_handle()
            if current() and self._pending_surface_request is None:
                self.statusMessage.emit("Isosurface extraction cancelled.")
            if self._pending_surface_request is not None:
                self._start_pending_surface()

        self.statusMessage.emit(f"Extracting isosurface at {threshold:.0f} HU...")
        handle = run_background_task(
            self,
            title="Extract 3D Surface",
            label=f"Extracting surface at {threshold:.0f} HU...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=500,
        )
        handle_ref["handle"] = handle
        self._surface_task = handle
        return handle

    def set_isosurface(self, threshold: float, color=(0.92, 0.86, 0.76), opacity=1.0) -> None:
        """Synchronous compatibility path. UI actions use set_isosurface_async."""
        if not self._require_gui_thread("synchronous isosurface extraction"):
            return
        if self._closing or not self._cpu_renderer.has_volume:
            return
        self._cpu_renderer.set_isosurface(threshold, color, opacity)
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None or self._image_data is None:
            self._surface_generation += 1
            self._pending_surface_request = None
            self._request_cancel(self._surface_task)
            self._remove_surface_actor()
            self._render()
            self.statusMessage.emit(
                f"CPU isosurface preview prepared at {float(threshold):.0f} HU."
            )
            return
        self._surface_generation += 1
        self._pending_surface_request = None
        self._request_cancel(self._surface_task)
        self._remove_surface_actor()
        try:
            marching = vtk.vtkMarchingCubes()
            marching.SetInputData(self._image_data)
            marching.SetValue(0, float(threshold))
            marching.ComputeNormalsOn()
            marching.Update()

            smoother = vtk.vtkWindowedSincPolyDataFilter()
            smoother.SetInputConnection(marching.GetOutputPort())
            smoother.SetNumberOfIterations(15)
            smoother.SetPassBand(0.1)
            smoother.FeatureEdgeSmoothingOff()
            smoother.BoundarySmoothingOff()
            smoother.NonManifoldSmoothingOn()
            smoother.NormalizeCoordinatesOn()
            smoother.Update()

            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(smoother.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetOpacity(float(opacity))
            actor.GetProperty().SetInterpolationToPhong()
            actor.GetProperty().SetSpecular(0.25)
            actor.GetProperty().SetSpecularPower(20)
            self._renderer.AddActor(actor)
            self._surface_actor = actor
            self._surface_mapper = mapper
            self._surface_pipeline = (marching, smoother)
            self.statusMessage.emit(f"Isosurface extracted at {threshold:.0f} HU.")
            self._render()
        except Exception as exc:
            self.statusMessage.emit(f"Isosurface failed: {exc}")

    def clear_surface(self) -> None:
        if not self._require_gui_thread("surface removal"):
            return
        self._surface_generation += 1
        self._pending_surface_request = None
        self._request_cancel(self._surface_task)
        self._remove_surface_actor()
        self._cpu_renderer.clear_surface()
        self._render()

    # ---------- Clipping ----------

    def _reset_clip(self) -> None:
        if not self._require_gui_thread("clip range update"):
            return
        self.clip_min.blockSignals(True)
        self.clip_max.blockSignals(True)
        self.clip_min.setRange(0, 100)
        self.clip_max.setRange(0, 100)
        self.clip_min.setValue(0)
        self.clip_max.setValue(100)
        self.clip_min.blockSignals(False)
        self.clip_max.blockSignals(False)
        self._apply_clip()

    def _apply_clip(self) -> None:
        if not self._require_gui_thread("clip plane update"):
            return
        lo = min(self.clip_min.value(), self.clip_max.value())
        hi = max(self.clip_min.value(), self.clip_max.value())
        if lo >= hi:
            hi = min(100, lo + 1)
        self._cpu_renderer.set_clip_percent(lo, hi)
        if (
            self._cpu_backend_active
            or not self._vtk_ok
            or self._mapper is None
            or self._image_data is None
        ):
            self._render()
            return
        # Clip planes are axis-aligned in patient/world space. GetBounds()
        # accounts for vtkImageData origin and direction (including gantry tilt).
        bounds = self._image_data.GetBounds()
        zmin, zmax = float(bounds[4]), float(bounds[5])
        if not np.isfinite(zmin) or not np.isfinite(zmax) or zmax <= zmin:
            return
        z_lo = zmin + (zmax - zmin) * (lo / 100.0)
        z_hi = zmin + (zmax - zmin) * (hi / 100.0)

        try:
            plane_lo = vtk.vtkPlane()
            plane_lo.SetOrigin(0, 0, z_lo)
            plane_lo.SetNormal(0, 0, -1)  # keep above lower bound
            plane_hi = vtk.vtkPlane()
            plane_hi.SetOrigin(0, 0, z_hi)
            plane_hi.SetNormal(0, 0, 1)   # keep below upper bound

            planes = vtk.vtkPlaneCollection()
            planes.AddItem(plane_lo)
            planes.AddItem(plane_hi)
            self._clip_planes = planes
            self._mapper.SetClippingPlanes(planes)
            # Also clip surface if present
            if self._surface_mapper is not None:
                self._surface_mapper.SetClippingPlanes(planes)
            if self._mask_mapper is not None:
                self._mask_mapper.SetClippingPlanes(planes)
            for record in getattr(self, "_organ_actors", {}).values():
                mapper = record.get("mapper")
                if mapper is not None:
                    mapper.SetClippingPlanes(planes)
            self._render()
        except (RuntimeError, TypeError, ValueError) as exc:
            self.statusMessage.emit(f"Could not apply 3D clipping: {exc}")

    # ---------- Independent organ surfaces ----------

    @property
    def organ_ids(self) -> tuple[str, ...]:
        """Stable identifiers for loaded organ display representations."""
        return tuple(sorted(self._organ_sources))

    def _set_organ_scene_background(self, enabled: bool) -> None:
        """Use the soft Slicer-like gradient while organ surfaces are displayed."""
        renderer = getattr(self, "_renderer", None)
        if renderer is None or not callable(getattr(renderer, "SetBackground", None)):
            return
        if enabled:
            # Similar to the reference Slicer 3D view: muted lavender gradient
            # behind an opaque warm organ surface.
            background = (0.68, 0.69, 0.88)
            background2 = (0.48, 0.50, 0.78)
        else:
            background = (0.05, 0.06, 0.08)
            background2 = (0.14, 0.17, 0.21)
        try:
            renderer.SetBackground(*background)
            renderer.SetBackground2(*background2)
            renderer.GradientBackgroundOn()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            self.statusMessage.emit(f"Could not update 3D background: {exc}")

    def _normalize_organ_surface_spec(self, item: dict) -> dict:
        if not isinstance(item, dict):
            raise TypeError("Each organ surface must be supplied as a mapping")
        organ_id = str(item.get("organ_id") or "").strip()
        if not organ_id:
            raise ValueError("Organ surface is missing a stable organ_id")
        name = str(item.get("name") or organ_id)
        mask = np.asarray(item.get("mask_zyx"))
        if mask.ndim != 3 or any(int(value) <= 0 for value in mask.shape):
            raise ValueError(f"{name} display mask must be a non-empty 3-D array")
        if mask.dtype.kind not in "buif":
            raise ValueError(f"{name} display mask must contain real numeric or boolean values")
        spacing = np.asarray(item.get("spacing_xyz", (1.0, 1.0, 1.0)), dtype=np.float64).reshape(3)
        origin = np.asarray(item.get("origin_xyz", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        direction_value = item.get("direction_xyz")
        direction = (
            np.eye(3, dtype=np.float64)
            if direction_value is None
            else np.asarray(direction_value, dtype=np.float64).reshape(3, 3)
        )
        if (
            not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0)
            or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction))
            or abs(float(np.linalg.det(direction))) <= 1e-8
        ):
            raise ValueError(f"{name} display geometry is invalid or singular")
        color_style = _normalize_segment_surface_styles([{
            "label": 1,
            "color": item.get("color", (0.88, 0.48, 0.28)),
        }])[0]
        opacity = float(item.get("opacity", 0.95))
        if not np.isfinite(opacity):
            raise ValueError(f"{name} opacity must be finite")
        iterations = int(item.get("smoothing_iterations", 28))
        passband = float(item.get("smoothing_passband", 0.1))
        reduction = float(item.get("decimation", 0.0))
        if not 0 <= iterations <= 60:
            raise ValueError("Organ smoothing iterations must be between 0 and 60")
        if not np.isfinite(passband) or not 0.001 <= passband <= 1.0:
            raise ValueError("Organ smoothing passband must be between 0.001 and 1.0")
        if not np.isfinite(reduction) or not 0.0 <= reduction <= 0.95:
            raise ValueError("Organ mesh decimation must be between 0.0 and 0.95")
        cpu_mask = item.get("cpu_mask_zyx")
        if cpu_mask is None:
            volume = getattr(self, "_volume_np", None)
            if volume is not None and tuple(mask.shape) == tuple(np.shape(volume)):
                cpu_mask = mask
        if cpu_mask is not None:
            cpu_mask = np.asarray(cpu_mask)
            if cpu_mask.ndim != 3 or cpu_mask.dtype.kind not in "buif":
                raise ValueError(f"{name} CPU preview mask must be a real 3-D array")
            volume = getattr(self, "_volume_np", None)
            if volume is not None and tuple(cpu_mask.shape) != tuple(np.shape(volume)):
                raise ValueError(
                    f"{name} CPU preview mask shape {tuple(cpu_mask.shape)} does not match "
                    f"CT shape {tuple(np.shape(volume))}"
                )
        return {
            "organ_id": organ_id,
            "name": name,
            "source_path": str(item.get("source_path") or ""),
            "mask_zyx": mask,
            "spacing_xyz": tuple(float(value) for value in spacing),
            "origin_xyz": tuple(float(value) for value in origin),
            "direction_xyz": direction.copy(),
            "cpu_mask_zyx": cpu_mask,
            "color": color_style["color"],
            "opacity": float(np.clip(opacity, 0.0, 1.0)),
            "visible": bool(item.get("visible", True)),
            "smoothing_iterations": iterations,
            "smoothing_passband": passband,
            "decimation": reduction,
            "mesh_cache_key": str(item.get("mesh_cache_key") or ""),
            "original_voxel_count": max(0, int(item.get("original_voxel_count", 0) or 0)),
            "original_volume_mm3": float(item.get("original_volume_mm3", 0.0) or 0.0),
            "original_voxel_volume_mm3": float(
                item.get("original_voxel_volume_mm3", 0.0) or 0.0
            ),
            "validation": dict(item.get("validation") or {}),
            "warnings": tuple(str(value) for value in (item.get("warnings") or ())),
        }

    @staticmethod
    def _organ_mesh_cache_key(spec: dict, mask_snapshot: np.ndarray) -> str:
        base_key = str(spec.get("mesh_cache_key") or "")
        if not base_key:
            binary = np.ascontiguousarray(np.asarray(mask_snapshot) != 0, dtype=np.uint8)
            source_digest = hashlib.blake2b(digest_size=20)
            source_digest.update(memoryview(binary).cast("B"))
            base_key = source_digest.hexdigest()
        signature = (
            base_key,
            tuple(spec["spacing_xyz"]),
            tuple(spec["origin_xyz"]),
            tuple(np.asarray(spec["direction_xyz"]).reshape(-1)),
            int(spec["smoothing_iterations"]),
            float(spec["smoothing_passband"]),
            float(spec["decimation"]),
        )
        return hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()

    def _remove_organ_actor_internal(self, organ_id: str) -> None:
        record = getattr(self, "_organ_actors", {}).get(str(organ_id))
        if record is None:
            return
        actor = record.get("actor")
        renderer = getattr(self, "_renderer", None)
        if actor is not None and renderer is not None:
            try:
                renderer.RemoveActor(actor)
            except Exception:
                pass
        self._organ_actors.pop(str(organ_id), None)
        if not self._organ_actors:
            self._set_organ_scene_background(False)

    def _make_organ_actor(self, spec: dict, mesh_result: dict) -> dict:
        polydata = mesh_result.get("polydata")
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        try:
            actor.SetObjectName(str(spec["organ_id"]))
        except Exception:
            pass
        prop = actor.GetProperty()
        prop.SetColor(*spec["color"])
        prop.SetOpacity(float(spec["opacity"]))
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.19)
        prop.SetDiffuse(0.72)
        prop.SetSpecular(0.30)
        prop.SetSpecularPower(30.0)
        try:
            prop.SetSpecularColor(1.0, 0.97, 0.92)
        except Exception:
            pass
        if self._clip_planes is not None:
            mapper.SetClippingPlanes(self._clip_planes)
        actor.SetVisibility(
            1 if spec["visible"] and self.chk_mask.isChecked() else 0
        )
        self._renderer.AddActor(actor)
        self._set_organ_scene_background(True)
        return {
            "actor": actor,
            "mapper": mapper,
            "polydata": polydata,
            "pipeline": mesh_result.get("pipeline"),
            "mesh_cache_key": mesh_result.get("cache_key"),
            "source_path": spec["source_path"],
            "name": spec["name"],
            "visible": bool(spec["visible"]),
            "color": tuple(spec["color"]),
            "opacity": float(spec["opacity"]),
            "smoothing_iterations": int(spec["smoothing_iterations"]),
            "smoothing_passband": float(spec["smoothing_passband"]),
            "decimation": float(spec["decimation"]),
            "original_voxel_count": (
                int(spec["original_voxel_count"])
                if int(spec["original_voxel_count"]) > 0
                else int(mesh_result.get("voxel_count", 0))
            ),
            "original_volume_mm3": float(spec["original_volume_mm3"]),
            "validation": dict(spec["validation"]),
            "warnings": tuple(spec["warnings"]),
        }

    def set_organ_surfaces_async(self, organ_specs, *, snapshot_in_worker: bool = True):
        """Add/update selected organ actors without rebuilding other scene props.

        Each binary mesh is prepared in a worker; VTK actor creation, replacement,
        visibility, and rendering remain on the GUI thread. Updating an organ
        replaces only its own actor and leaves unrelated actors untouched.
        """
        if not self._require_gui_thread("organ surface request") or self._closing:
            return None
        try:
            normalized = [self._normalize_organ_surface_spec(item) for item in organ_specs]
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid organ surface request: {exc}")
            return None
        if not normalized:
            return None
        ids = [spec["organ_id"] for spec in normalized]
        if len(set(ids)) != len(ids):
            self.statusMessage.emit("Invalid organ surface request: duplicate organ_id values.")
            return None
        if getattr(self, "_organ_surface_task", None) is not None:
            self._pending_organ_specs.update(self._running_organ_specs)
        self._pending_organ_specs.update({spec["organ_id"]: spec for spec in normalized})
        self._organ_generation += 1
        self._cpu_overlay_generation += 1
        self._request_cancel(getattr(self, "_cpu_overlay_task", None))
        self._cpu_overlay_task = None
        if self._organ_surface_task is not None:
            self._request_cancel(self._organ_surface_task)
            return self._organ_surface_task
        return self._start_pending_organ_surfaces(bool(snapshot_in_worker))

    def set_organ_surface_async(self, organ_spec: dict, *, snapshot_in_worker: bool = True):
        """Single-organ convenience wrapper around the batched actor updater."""
        return self.set_organ_surfaces_async(
            [organ_spec], snapshot_in_worker=snapshot_in_worker
        )

    def _start_pending_organ_surfaces(self, snapshot_in_worker: bool = True):
        requests = dict(self._pending_organ_specs)
        if not requests or self._closing or self._organ_surface_task is not None:
            return self._organ_surface_task
        self._pending_organ_specs.clear()
        self._running_organ_specs = dict(requests)
        generation = self._organ_generation
        volume_generation = self._volume_generation
        cpu_generation = self._cpu_overlay_generation
        existing_sources = dict(self._organ_sources)
        combined_sources = dict(existing_sources)
        combined_sources.update(requests)
        mask_spec = self._cpu_mask_spec
        segment_spec = self._cpu_segment_spec
        volume = getattr(self, "_volume_np", None)
        volume_shape = tuple(int(value) for value in np.shape(volume)) if volume is not None else None
        strides_zyx = tuple(
            int(value) for value in getattr(self._cpu_renderer, "_volume_stride_zyx", (1, 1, 1))
        )
        spacing_xyz = tuple(float(value) for value in getattr(self, "_spacing_xyz", (1.0, 1.0, 1.0)))
        origin_xyz = tuple(float(value) for value in getattr(self, "_volume_origin_xyz", (0.0, 0.0, 0.0)))
        direction_xyz = np.asarray(
            getattr(self, "_volume_direction_xyz", np.eye(3)), dtype=np.float64
        ).reshape(3, 3).copy()
        cache_snapshot = dict(self._organ_mesh_cache)
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._organ_surface_task is handle:
                self._organ_surface_task = None

        def current() -> bool:
            return (
                not self._closing
                and generation == self._organ_generation
                and volume_generation == self._volume_generation
            )

        def work(progress=None):
            results = {}
            worker_sources = dict(combined_sources)
            total = max(1, len(requests))
            original_voxels = 0
            for index, (organ_id, spec) in enumerate(requests.items(), start=1):
                if progress:
                    progress(index - 1, total + 1, f"Preparing {spec['name']} display mesh...")
                source_mask = np.asarray(spec["mask_zyx"])
                mask_snapshot = (
                    np.array(source_mask, copy=True, order="C")
                    if snapshot_in_worker else source_mask
                )
                worker_spec = dict(spec)
                worker_spec["mask_zyx"] = mask_snapshot
                worker_sources[organ_id] = worker_spec
                spec = worker_spec
                cache_key = self._organ_mesh_cache_key(spec, mask_snapshot)
                cached = cache_snapshot.get(cache_key)
                if cached is not None:
                    polydata, pipeline = cached
                    voxel_count = int(np.count_nonzero(mask_snapshot))
                elif vtk is not None:
                    (
                        polydata, extractor, cleaner, smoother, decimator, normals,
                        image_data, buffer, voxel_count, pipeline,
                    ) = _extract_binary_mask_surface(
                        mask_snapshot,
                        spec["spacing_xyz"],
                        spec["origin_xyz"],
                        spec["direction_xyz"],
                        smoothing_iterations=spec["smoothing_iterations"],
                        smoothing_passband=spec["smoothing_passband"],
                        decimation=spec["decimation"],
                    )
                    pipeline = {
                        **(pipeline or {}),
                        "extractor": extractor,
                        "cleaner": cleaner,
                        "smoother": smoother,
                        "decimator": decimator,
                        "normals": normals,
                        "image_data": image_data,
                        "buffer": buffer,
                    }
                else:
                    polydata, pipeline = None, None
                    voxel_count = int(np.count_nonzero(mask_snapshot))
                results[organ_id] = {
                    "polydata": polydata,
                    "pipeline": pipeline,
                    "cache_key": cache_key,
                    "voxel_count": voxel_count,
                }
                declared_count = int(spec.get("original_voxel_count", 0) or 0)
                original_voxels += declared_count if declared_count > 0 else voxel_count
                if progress:
                    progress(index, total + 1, f"Prepared {spec['name']} mesh.")

            cpu_preview = None
            if volume_shape is not None:
                cpu_preview = _prepare_cpu_organ_preview(
                    worker_sources,
                    mask_spec,
                    segment_spec,
                    volume_shape_zyx=volume_shape,
                    strides_zyx=strides_zyx,
                    origin_xyz=origin_xyz,
                    direction_xyz=direction_xyz,
                    spacing_xyz=spacing_xyz,
                )
            if progress:
                progress(total + 1, total + 1, "Installing independent organ actors...")
            return results, cpu_preview, original_voxels

        def ready(result):
            if not self._require_gui_thread("organ actor installation"):
                return
            clear_handle()
            if current():
                meshes, cpu_preview, _requested_original_voxels = result
                try:
                    for organ_id, mesh_result in meshes.items():
                        spec = requests[organ_id]
                        self._remove_organ_actor_internal(organ_id)
                        if mesh_result["polydata"] is not None and self._renderer is not None:
                            record = self._make_organ_actor(spec, mesh_result)
                            self._organ_actors[organ_id] = record
                        self._organ_sources[organ_id] = spec
                        if mesh_result["polydata"] is not None:
                            self._organ_mesh_cache[mesh_result["cache_key"]] = (
                                mesh_result["polydata"], mesh_result.get("pipeline")
                            )
                            while len(self._organ_mesh_cache) > 8:
                                oldest_key = next(iter(self._organ_mesh_cache))
                                self._organ_mesh_cache.pop(oldest_key, None)
                    if cpu_preview is not None and cpu_generation == self._cpu_overlay_generation:
                        self._install_cpu_preview_payload(cpu_preview)
                    elif cpu_preview is not None:
                        self._schedule_cpu_overlay_refresh()
                    self._render()
                    actor_count = len(self._organ_actors)
                    total_original_voxels = sum(
                        max(0, int(record.get("original_voxel_count", 0) or 0))
                        for record in self._organ_actors.values()
                    )
                    self.organSurfacesReady.emit(
                        actor_count, int(total_original_voxels)
                    )
                    self.statusMessage.emit(
                        f"Organ surfaces ready · {actor_count} independent organ actor(s)."
                    )
                except Exception as exc:
                    self.statusMessage.emit(f"Organ surface installation failed: {exc}")
            if self._pending_organ_specs:
                self._start_pending_organ_surfaces(True)

        def failed(message):
            clear_handle()
            if current():
                self.statusMessage.emit(f"Organ surface preparation failed: {message}")
            if self._pending_organ_specs:
                self._start_pending_organ_surfaces(True)

        def cancelled():
            clear_handle()
            if self._pending_organ_specs and not self._closing:
                self._start_pending_organ_surfaces(True)

        from ..qt_tasks import run_background_task
        handle = run_background_task(
            self,
            title="Prepare Organ Surfaces",
            label="Building independent 3D organ meshes...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(requests) + 1),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        handle_ref["handle"] = handle
        self._organ_surface_task = handle
        return handle

    def _install_cpu_preview_payload(self, payload: dict) -> None:
        if not self._require_gui_thread("CPU organ preview installation"):
            return
        if not payload["styles"]:
            self._cpu_renderer.clear_segmentation()
            return
        self._cpu_renderer.install_prepared_multilabel_preview(
            payload["labels"],
            payload["styles"],
            boundary_zyx=payload["boundary"],
            origin_xyz=payload["origin_xyz"],
            direction_xyz=payload["direction_xyz"],
            spacing_xyz=payload["spacing_xyz"],
            voxel_count=payload["voxel_count"],
        )

    def _schedule_cpu_overlay_refresh(self) -> None:
        if self._closing or getattr(self, "_volume_np", None) is None:
            return
        if not self._organ_sources and self._cpu_mask_spec is None and self._cpu_segment_spec is None:
            self._cpu_renderer.clear_segmentation()
            return
        from ..qt_tasks import run_background_task

        self._cpu_overlay_generation += 1
        generation = self._cpu_overlay_generation
        self._request_cancel(self._cpu_overlay_task)
        organ_sources = dict(self._organ_sources)
        mask_spec = self._cpu_mask_spec
        segment_spec = self._cpu_segment_spec
        volume_shape = tuple(int(value) for value in np.shape(self._volume_np))
        strides_zyx = tuple(int(value) for value in self._cpu_renderer._volume_stride_zyx)
        spacing_xyz = tuple(float(value) for value in self._spacing_xyz)
        origin_xyz = tuple(float(value) for value in self._volume_origin_xyz)
        direction_xyz = np.asarray(self._volume_direction_xyz, dtype=np.float64).copy()
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._cpu_overlay_task is handle:
                self._cpu_overlay_task = None

        def work():
            return _prepare_cpu_organ_preview(
                organ_sources,
                mask_spec,
                segment_spec,
                volume_shape_zyx=volume_shape,
                strides_zyx=strides_zyx,
                origin_xyz=origin_xyz,
                direction_xyz=direction_xyz,
                spacing_xyz=spacing_xyz,
            )

        def ready(payload):
            if not self._require_gui_thread("CPU organ preview installation"):
                return
            clear_handle()
            if not self._closing and generation == self._cpu_overlay_generation:
                try:
                    self._install_cpu_preview_payload(payload)
                    self._render()
                except Exception as exc:
                    self.statusMessage.emit(f"CPU organ preview update failed: {exc}")

        def failed(message):
            clear_handle()
            if not self._closing and generation == self._cpu_overlay_generation:
                self.statusMessage.emit(f"CPU organ preview update failed: {message}")

        def cancelled():
            clear_handle()

        handle = run_background_task(
            self,
            title="Update CPU Organ Preview",
            label="Refreshing the low-resolution organ preview...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=250,
        )
        handle_ref["handle"] = handle
        self._cpu_overlay_task = handle

    def set_organ_visibility(self, organ_id: str, visible: bool) -> bool:
        if not self._require_gui_thread("organ visibility update"):
            return False
        key = str(organ_id)
        spec = self._organ_sources.get(key)
        if spec is None:
            return False
        spec["visible"] = bool(visible)
        record = self._organ_actors.get(key)
        if record is not None:
            record["visible"] = bool(visible)
            record["actor"].SetVisibility(
                1 if visible and self.chk_mask.isChecked() else 0
            )
        self._schedule_cpu_overlay_refresh()
        self._render()
        return True

    def isolate_organ(self, organ_id: str | None) -> bool:
        if not self._require_gui_thread("organ isolation update"):
            return False
        target = None if organ_id is None else str(organ_id)
        if target is not None and target not in self._organ_sources:
            return False
        for key, spec in self._organ_sources.items():
            visible = target is None or key == target
            spec["visible"] = visible
            record = self._organ_actors.get(key)
            if record is not None:
                record["visible"] = visible
                record["actor"].SetVisibility(
                    1 if visible and self.chk_mask.isChecked() else 0
                )
        self._schedule_cpu_overlay_refresh()
        self._render()
        return True

    def update_organ_style(
        self,
        organ_id: str,
        *,
        color=None,
        opacity: float | None = None,
        visible: bool | None = None,
    ) -> bool:
        if not self._require_gui_thread("organ style update"):
            return False
        key = str(organ_id)
        spec = self._organ_sources.get(key)
        if spec is None:
            return False
        if color is not None:
            normalized = _normalize_segment_surface_styles([{
                "label": 1,
                "color": color,
            }])[0]["color"]
            spec["color"] = normalized
        if opacity is not None:
            value = float(opacity)
            if not np.isfinite(value):
                raise ValueError("Organ opacity must be finite")
            spec["opacity"] = float(np.clip(value, 0.0, 1.0))
        if visible is not None:
            spec["visible"] = bool(visible)
        record = self._organ_actors.get(key)
        if record is not None:
            actor_property = record["actor"].GetProperty()
            actor_property.SetColor(*spec["color"])
            actor_property.SetOpacity(float(spec["opacity"]))
            record["color"] = tuple(spec["color"])
            record["opacity"] = float(spec["opacity"])
            record["visible"] = bool(spec["visible"])
            record["actor"].SetVisibility(
                1 if spec["visible"] and self.chk_mask.isChecked() else 0
            )
        self._schedule_cpu_overlay_refresh()
        self._render()
        return True

    def update_organ_surface_async(
        self,
        organ_id: str,
        *,
        smoothing_iterations: int | None = None,
        smoothing_passband: float | None = None,
        decimation: float | None = None,
    ):
        if not self._require_gui_thread("organ mesh settings update"):
            return None
        source = self._organ_sources.get(str(organ_id))
        if source is None:
            return None
        spec = dict(source)
        if smoothing_iterations is not None:
            spec["smoothing_iterations"] = int(smoothing_iterations)
        if smoothing_passband is not None:
            spec["smoothing_passband"] = float(smoothing_passband)
        if decimation is not None:
            spec["decimation"] = float(decimation)
        return self.set_organ_surface_async(spec)

    def remove_organ_surface(self, organ_id: str) -> bool:
        if not self._require_gui_thread("organ actor removal"):
            return False
        key = str(organ_id)
        existed = key in self._organ_sources or key in self._organ_actors
        if not existed:
            return False
        self._organ_generation += 1
        if self._organ_surface_task is not None:
            self._pending_organ_specs.update(self._running_organ_specs)
            self._pending_organ_specs.pop(key, None)
            self._running_organ_specs.pop(key, None)
            self._request_cancel(self._organ_surface_task)
        self._pending_organ_specs.pop(key, None)
        self._organ_sources.pop(key, None)
        self._remove_organ_actor_internal(key)
        self._schedule_cpu_overlay_refresh()
        self._render()
        if self._organ_surface_task is None and self._pending_organ_specs:
            self._start_pending_organ_surfaces(True)
        return True

    def clear_organ_surfaces(self) -> None:
        if not self._require_gui_thread("organ actor removal"):
            return
        self._organ_generation += 1
        self._pending_organ_specs.clear()
        self._running_organ_specs.clear()
        self._request_cancel(self._organ_surface_task)
        for organ_id in tuple(self._organ_actors):
            self._remove_organ_actor_internal(organ_id)
        self._organ_sources.clear()
        self._organ_mesh_cache.clear()
        self._schedule_cpu_overlay_refresh()
        self._render()

    def reset_camera_to_organs(self) -> None:
        if not self._require_gui_thread("organ camera reset"):
            return
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None:
            self._cpu_renderer.reset_camera()
            self._render()
            return
        bounds = []
        for record in self._organ_actors.values():
            actor = record.get("actor")
            if actor is None or not actor.GetVisibility():
                continue
            actor_bounds = actor.GetBounds()
            if len(actor_bounds) == 6 and np.all(np.isfinite(actor_bounds)):
                bounds.append(actor_bounds)
        if not bounds:
            self.reset_camera()
            return
        combined = (
            min(value[0] for value in bounds), max(value[1] for value in bounds),
            min(value[2] for value in bounds), max(value[3] for value in bounds),
            min(value[4] for value in bounds), max(value[5] for value in bounds),
        )
        self._renderer.ResetCamera(combined)
        self._renderer.ResetCameraClippingRange()
        self._render()

    # ---------- Mask overlay ----------

    def _validated_mask_array(self, mask_zyx: np.ndarray) -> np.ndarray:
        """Validate that a candidate mask is 3D and aligned to this volume."""
        mask = np.asarray(mask_zyx)
        if mask.ndim != 3 or any(int(size) <= 0 for size in mask.shape):
            raise ValueError("Expected a non-empty 3D mask (z, y, x)")
        if mask.dtype.kind not in "buif":
            raise ValueError("Mask must contain boolean, integer, or floating-point labels")
        volume = getattr(self, "_volume_np", None)
        if volume is not None and tuple(mask.shape) != tuple(np.shape(volume)):
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} does not match volume shape "
                f"{tuple(np.shape(volume))}"
            )
        return mask

    def _validated_label_volume(self, labels_zyx: np.ndarray) -> np.ndarray:
        """Validate a multi-label segmentation aligned with the CT volume."""
        labels = np.asarray(labels_zyx)
        if labels.ndim != 3 or any(int(size) <= 0 for size in labels.shape):
            raise ValueError("Expected a non-empty 3D label volume (z, y, x)")
        if labels.dtype.kind not in "bui":
            raise ValueError("Segment label volume must use boolean or integer labels")
        volume = getattr(self, "_volume_np", None)
        if volume is not None and tuple(labels.shape) != tuple(np.shape(volume)):
            raise ValueError(
                f"Label volume shape {tuple(labels.shape)} does not match CT volume "
                f"shape {tuple(np.shape(volume))}"
            )
        return labels

    def set_mask_surface_async(
        self,
        mask_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        color=(0.2, 0.5, 1.0),
        opacity=0.35,
        *,
        snapshot_in_worker: bool = False,
        label_value: int | None = None,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ):
        """Debounce mask updates and extract the mesh without blocking Qt.

        The default makes a strict call-time snapshot for arbitrary callers.
        Internal versioned producers may request ``snapshot_in_worker`` to
        move the full-volume copy off the GUI thread; newer requests invalidate
        any result whose source changed while that copy was in flight.
        """
        if not self._require_gui_thread("segmentation surface request"):
            return None
        if self._closing:
            return None
        try:
            source_mask = self._validated_mask_array(mask_zyx)
            if snapshot_in_worker:
                # This path is reserved for versioned producers such as
                # Slicer3DWindow: later maskChanged requests supersede an
                # overlapping copy before it can install a stale surface.
                mask_snapshot = source_mask
            else:
                # Strict API default: freeze arbitrary mutable caller input at
                # invocation time before asynchronous mesh work begins.
                mask_snapshot = np.array(source_mask, copy=True, order="C")
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid segmentation mask: {exc}")
            return None
        try:
            cpu_voxel_count = self._cpu_renderer.set_binary_mask(
                mask_snapshot,
                color,
                opacity,
                label_value=label_value,
                origin_xyz=origin_xyz,
                direction_xyz=direction_xyz,
                spacing_xyz=spacing_xyz,
            )
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid CPU segmentation preview: {exc}")
            return None
        self._cpu_mask_spec = {
            "mask_zyx": mask_snapshot,
            "label_value": label_value,
            "name": "Selected segment",
            "color": color,
            "opacity": float(opacity),
            "visible": True,
            "voxel_count": cpu_voxel_count,
        }
        self._cpu_segment_spec = None
        if getattr(self, "_organ_sources", None):
            self._schedule_cpu_overlay_refresh()
        self._mask_generation += 1
        self._pending_segment_surface_request = None
        self._request_cancel(self._segment_surface_task)
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None:
            self._pending_mask_request = None
            self._request_cancel(self._mask_surface_task)
            self._remove_mask_actor()
            self._render()
            self.statusMessage.emit("Segmentation surface ready in the CPU 3D preview.")
            self.maskSurfaceReady.emit(cpu_voxel_count)
            return None
        direction = (
            None if direction_xyz is None
            else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3).copy()
        )
        self._pending_mask_request = (
            mask_snapshot, tuple(float(v) for v in spacing_xyz), tuple(color), float(opacity),
            self._mask_generation, self._volume_generation, bool(snapshot_in_worker),
            None if label_value is None else int(label_value),
            tuple(float(v) for v in origin_xyz), direction,
        )
        if self._mask_surface_task is not None:
            self._request_cancel(self._mask_surface_task)
            return self._mask_surface_task
        return self._start_pending_mask_surface()

    def set_segment_surfaces_async(
        self,
        labels_zyx: np.ndarray,
        segment_styles,
        spacing_xyz: tuple[float, float, float],
        *,
        snapshot_in_worker: bool = True,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ):
        """Render every visible label as a separately colored 3D surface.

        The discrete VTK filter extracts all requested labels in one pass,
        rather than launching one full-volume mesh operation per organ.
        """
        if not self._require_gui_thread("multi-label surface request"):
            return None
        if self._closing:
            return None
        try:
            source_labels = self._validated_label_volume(labels_zyx)
            styles = _normalize_segment_surface_styles(segment_styles)
            if snapshot_in_worker:
                label_snapshot = source_labels
            else:
                label_snapshot = np.array(source_labels, copy=True, order="C")
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid segment labels: {exc}")
            return None
        try:
            cpu_segment_count, cpu_voxel_count = self._cpu_renderer.set_multi_label_mask(
                label_snapshot,
                styles,
                origin_xyz=origin_xyz,
                direction_xyz=direction_xyz,
                spacing_xyz=spacing_xyz,
            )
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid CPU segment preview: {exc}")
            return None
        self._cpu_mask_spec = None
        self._cpu_segment_spec = {
            "labels_zyx": label_snapshot,
            "styles": styles,
        }
        if self._organ_sources:
            self._schedule_cpu_overlay_refresh()
        self._mask_generation += 1
        self._pending_mask_request = None
        self._request_cancel(self._mask_surface_task)
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None:
            self._pending_segment_surface_request = None
            self._request_cancel(self._segment_surface_task)
            self._remove_mask_actor()
            self._render()
            self.statusMessage.emit(
                f"Rendered {cpu_segment_count} segmented structure(s) in the CPU 3D preview."
            )
            self.segmentSurfacesReady.emit(cpu_segment_count, cpu_voxel_count)
            return None
        direction = (
            None if direction_xyz is None
            else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3).copy()
        )
        self._pending_segment_surface_request = (
            label_snapshot,
            styles,
            tuple(float(value) for value in spacing_xyz),
            self._mask_generation,
            self._volume_generation,
            bool(snapshot_in_worker),
            tuple(float(value) for value in origin_xyz),
            direction,
        )
        if self._segment_surface_task is not None:
            self._request_cancel(self._segment_surface_task)
            return self._segment_surface_task
        return self._start_pending_segment_surface()

    def _start_pending_segment_surface(self):
        request = self._pending_segment_surface_request
        if request is None or self._closing or self._segment_surface_task is not None:
            return self._segment_surface_task
        from ..qt_tasks import run_background_task

        (
            labels_ref, styles, spacing_xyz, generation, volume_generation,
            snapshot_in_worker, origin_xyz, direction_xyz,
        ) = request
        self._pending_segment_surface_request = None
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._segment_surface_task is handle:
                self._segment_surface_task = None

        def current() -> bool:
            return (
                not self._closing
                and generation == self._mask_generation
                and volume_generation == self._volume_generation
            )

        def work(progress=None):
            source = np.asarray(labels_ref)
            if snapshot_in_worker:
                label_data = np.empty(source.shape, dtype=source.dtype, order="C")
                chunk_bytes = 8 * 1024 * 1024
                elements = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
                chunks = max(1, (int(source.size) + elements - 1) // elements)
                for index, start in enumerate(range(0, int(source.size), elements), start=1):
                    stop = min(int(source.size), start + elements)
                    if progress:
                        progress(
                            index - 1,
                            chunks + 1,
                            f"Snapshotting multi-label segmentation ({index}/{chunks})...",
                        )
                    label_data.flat[start:stop] = source.flat[start:stop]
                if progress:
                    progress(chunks, chunks + 1, "Building visible organ surfaces...")
            else:
                label_data = source
                if progress:
                    progress(0, 1, "Building visible organ surfaces...")

            if label_data.size:
                minimum, maximum = int(np.min(label_data)), int(np.max(label_data))
                if minimum < 0 or maximum > 255:
                    raise ValueError("Segment labels must be in the range 0 through 255")
            label_data = np.ascontiguousarray(label_data, dtype=np.uint8)
            counts = np.bincount(label_data.reshape(-1), minlength=256)
            visible_styles = tuple(
                style for style in styles
                if (
                    style["visible"]
                    and style["opacity"] > 0.0
                    and int(counts[style["label"]]) > 0
                )
            )
            labels_to_extract = tuple(style["label"] for style in visible_styles)
            if not labels_to_extract:
                return None, None, None, None, (), 0

            polydata, discrete, image_data, buffer = _extract_discrete_label_surface(
                label_data,
                labels_to_extract,
                spacing_xyz,
                origin_xyz,
                direction_xyz,
            )
            if polydata is None or polydata.GetNumberOfCells() == 0:
                return None, None, None, None, (), 0
            voxel_count = int(sum(int(counts[label]) for label in labels_to_extract))
            if progress:
                progress(1, 1, "Installing multi-organ 3D surfaces...")
            return (
                polydata,
                discrete,
                image_data,
                buffer,
                visible_styles,
                voxel_count,
            )

        def ready(result):
            if not self._require_gui_thread("multi-label surface installation"):
                return
            clear_handle()
            if current():
                polydata, discrete, image_data, buffer, visible_styles, voxel_count = result
                try:
                    self._remove_mask_actor()
                    if polydata is not None and visible_styles:
                        lookup = _segment_surface_lookup_table(visible_styles)
                        mapper = vtk.vtkPolyDataMapper()
                        mapper.SetInputData(polydata)
                        mapper.SetLookupTable(lookup)
                        mapper.SetScalarRange(0.0, 255.0)
                        mapper.SetScalarModeToUsePointData()
                        mapper.SetColorModeToMapScalars()
                        mapper.SetInterpolateScalarsBeforeMapping(False)
                        mapper.ScalarVisibilityOn()
                        actor = vtk.vtkActor()
                        actor.SetMapper(mapper)
                        actor.GetProperty().SetOpacity(1.0)
                        actor.GetProperty().SetInterpolationToPhong()
                        self._renderer.AddActor(actor)
                        self._mask_actor = actor
                        self._mask_mapper = mapper
                        self._mask_pipeline = (
                            polydata, discrete, image_data, buffer, lookup
                        )
                        if self._clip_planes is not None:
                            mapper.SetClippingPlanes(self._clip_planes)
                        actor.SetVisibility(1 if self.chk_mask.isChecked() else 0)
                        self.statusMessage.emit(
                            f"Rendered {len(visible_styles)} segmented structure(s)."
                        )
                    else:
                        self.statusMessage.emit("No visible non-empty segments to render.")
                    self._render()
                    self.segmentSurfacesReady.emit(len(visible_styles), voxel_count)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    self.statusMessage.emit(f"Multi-segment surface failed: {exc}")
            if self._pending_segment_surface_request is not None:
                self._start_pending_segment_surface()

        def failed(message):
            clear_handle()
            if current():
                self.statusMessage.emit(f"Multi-segment surface failed: {message}")
            if self._pending_segment_surface_request is not None:
                self._start_pending_segment_surface()

        def cancelled():
            clear_handle()
            if current() and self._pending_segment_surface_request is None:
                self.statusMessage.emit("Multi-segment surface update cancelled.")
            if self._pending_segment_surface_request is not None:
                self._start_pending_segment_surface()

        self.statusMessage.emit("Preparing all visible segment surfaces...")
        handle = run_background_task(
            self,
            title="Update Multi-Segment Surfaces",
            label="Building 3D organ surfaces...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=500,
        )
        handle_ref["handle"] = handle
        self._segment_surface_task = handle
        return handle

    def _start_pending_mask_surface(self):
        request = self._pending_mask_request
        if request is None or self._closing or self._mask_surface_task is not None:
            return self._mask_surface_task
        from ..qt_tasks import run_background_task

        (
            mask_ref, spacing_xyz, color, opacity, generation, volume_generation,
            snapshot_in_worker, label_value, origin_xyz, direction_xyz,
        ) = request
        self._pending_mask_request = None
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._mask_surface_task is handle:
                self._mask_surface_task = None

        def current() -> bool:
            return (
                not self._closing
                and generation == self._mask_generation
                and volume_generation == self._volume_generation
            )

        def work(progress=None):
            if snapshot_in_worker:
                source = np.asarray(mask_ref)
                mask_data = np.empty(source.shape, dtype=source.dtype, order="C")
                chunk_bytes = 8 * 1024 * 1024
                elements = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
                chunks = max(1, (int(source.size) + elements - 1) // elements)
                for index, start in enumerate(range(0, int(source.size), elements), start=1):
                    stop = min(int(source.size), start + elements)
                    if progress:
                        progress(index - 1, chunks + 1,
                                 f"Snapshotting segmentation mask ({index}/{chunks})...")
                    mask_data.flat[start:stop] = source.flat[start:stop]
                if progress:
                    progress(chunks, chunks + 1, "Preparing segmentation mask surface...")
            else:
                if progress:
                    progress(0, 1, "Preparing segmentation mask surface...")
                mask_data = mask_ref
            source_mask = np.asarray(mask_data)
            binary_view = source_mask > 0 if label_value is None else source_mask == label_value
            binary = np.ascontiguousarray(binary_view, dtype=np.uint8)
            voxel_count = int(np.count_nonzero(binary))
            if voxel_count == 0:
                return None, None, None, None, None, None, None, None, voxel_count, None
            (
                polydata, flying, cleaner, smoother, decimator, normals,
                image_data, buffer, voxel_count, pipeline,
            ) = _extract_binary_mask_surface(
                binary,
                spacing_xyz,
                origin_xyz,
                direction_xyz,
                smoothing_iterations=15,
                smoothing_passband=0.12,
            )
            if progress:
                if snapshot_in_worker:
                    progress(chunks + 1, chunks + 1, "Installing smoothed segmentation surface...")
                else:
                    progress(1, 1, "Installing smoothed segmentation surface...")
            return (
                polydata, flying, cleaner, smoother, decimator, normals,
                image_data, buffer, voxel_count, pipeline,
            )

        def ready(result):
            if not self._require_gui_thread("binary surface installation"):
                return
            clear_handle()
            if current():
                (
                    polydata, flying, cleaner, smoother, decimator, normals,
                    image_data, buffer, voxel_count, pipeline,
                ) = result
                try:
                    self._remove_mask_actor()
                    if polydata is not None:
                        mapper = vtk.vtkPolyDataMapper()
                        mapper.SetInputData(polydata)
                        mapper.ScalarVisibilityOff()
                        actor = vtk.vtkActor()
                        actor.SetMapper(mapper)
                        actor.GetProperty().SetColor(*color)
                        actor.GetProperty().SetOpacity(opacity)
                        actor.GetProperty().SetInterpolationToPhong()
                        actor.GetProperty().SetAmbient(0.2)
                        actor.GetProperty().SetDiffuse(0.75)
                        actor.GetProperty().SetSpecular(0.3)
                        actor.GetProperty().SetSpecularPower(24)
                        self._renderer.AddActor(actor)
                        self._mask_actor = actor
                        self._mask_mapper = mapper
                        self._mask_pipeline = (
                            polydata, flying, smoother, normals, image_data, buffer,
                            cleaner, decimator, pipeline,
                        )
                        if self._clip_planes is not None:
                            mapper.SetClippingPlanes(self._clip_planes)
                        actor.SetVisibility(1 if self.chk_mask.isChecked() else 0)
                        self.statusMessage.emit("Segmentation surface ready.")
                    self._render()
                    self.maskSurfaceReady.emit(voxel_count)
                except Exception as exc:
                    self.statusMessage.emit(f"Mask surface failed: {exc}")
            if self._pending_mask_request is not None:
                self._start_pending_mask_surface()

        def failed(message):
            clear_handle()
            if current():
                self.statusMessage.emit(f"Mask surface failed: {message}")
            if self._pending_mask_request is not None:
                self._start_pending_mask_surface()

        def cancelled():
            clear_handle()
            if current() and self._pending_mask_request is None:
                self.statusMessage.emit("Mask surface update cancelled.")
            if self._pending_mask_request is not None:
                self._start_pending_mask_surface()

        self.statusMessage.emit("Preparing segmentation surface...")
        handle = run_background_task(
            self,
            title="Update Segmentation Surface",
            label="Building 3D mask surface...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=500,
        )
        handle_ref["handle"] = handle
        self._mask_surface_task = handle
        return handle

    def set_mask_surface(
        self,
        mask_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        color=(0.2, 0.5, 1.0),
        opacity=0.35,
        *,
        label_value: int | None = None,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
    ) -> None:
        """Synchronous compatibility path for non-interactive callers."""
        if not self._require_gui_thread("synchronous segmentation surface update"):
            return
        if self._closing:
            return
        try:
            source_mask = self._validated_mask_array(mask_zyx)
            cpu_voxel_count = self._cpu_renderer.set_binary_mask(
                source_mask,
                color,
                opacity,
                label_value=label_value,
                origin_xyz=origin_xyz,
                direction_xyz=direction_xyz,
                spacing_xyz=spacing_xyz,
            )
        except (TypeError, ValueError, MemoryError) as exc:
            self.statusMessage.emit(f"Invalid segmentation mask: {exc}")
            return
        self._cpu_mask_spec = {
            "mask_zyx": source_mask,
            "label_value": label_value,
            "name": "Selected segment",
            "color": color,
            "opacity": float(opacity),
            "visible": True,
            "voxel_count": cpu_voxel_count,
        }
        self._cpu_segment_spec = None
        if self._organ_sources:
            self._schedule_cpu_overlay_refresh()
        self._mask_generation += 1
        self._pending_mask_request = None
        self._pending_segment_surface_request = None
        self._request_cancel(self._mask_surface_task)
        self._request_cancel(self._segment_surface_task)
        self._remove_mask_actor()
        if self._cpu_backend_active or not self._vtk_ok or self._renderer is None:
            self._render()
            self.statusMessage.emit("Segmentation surface ready in the CPU 3D preview.")
            self.maskSurfaceReady.emit(cpu_voxel_count)
            return
        mask = (source_mask > 0 if label_value is None else source_mask == int(label_value)).astype(np.uint8)
        if not np.any(mask):
            self._render()
            self.maskSurfaceReady.emit(0)
            return
        try:
            (
                polydata, flying, cleaner, smoother, decimator, normals,
                img, buffer, _voxel_count, pipeline,
            ) = _extract_binary_mask_surface(
                mask,
                spacing_xyz,
                origin_xyz,
                direction_xyz,
                smoothing_iterations=15,
                smoothing_passband=0.12,
            )
            if polydata is None:
                self._render()
                self.maskSurfaceReady.emit(0)
                return
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(polydata)
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetOpacity(float(opacity))
            actor.GetProperty().SetInterpolationToPhong()
            actor.GetProperty().SetAmbient(0.2)
            actor.GetProperty().SetDiffuse(0.75)
            actor.GetProperty().SetSpecular(0.3)
            actor.GetProperty().SetSpecularPower(24)
            self._renderer.AddActor(actor)
            self._mask_actor = actor
            self._mask_mapper = mapper
            self._mask_pipeline = (
                polydata, flying, smoother, normals, img, buffer,
                cleaner, decimator, pipeline,
            )
            if self._clip_planes is not None:
                mapper.SetClippingPlanes(self._clip_planes)
            actor.SetVisibility(1 if self.chk_mask.isChecked() else 0)
            self._render()
            self.maskSurfaceReady.emit(int(np.count_nonzero(mask)))
        except Exception as exc:
            self.statusMessage.emit(f"Mask surface failed: {exc}")

    def clear_mask_surface(self) -> None:
        if not self._require_gui_thread("segmentation surface removal"):
            return
        self._mask_generation += 1
        self._pending_mask_request = None
        self._pending_segment_surface_request = None
        self._request_cancel(self._mask_surface_task)
        self._request_cancel(self._segment_surface_task)
        self._remove_mask_actor()
        self._cpu_mask_spec = None
        self._cpu_segment_spec = None
        if self._organ_sources:
            self._schedule_cpu_overlay_refresh()
        else:
            self._cpu_renderer.clear_segmentation()
        self._render()

    def _on_mask_toggled(self, checked: bool) -> None:
        if not self._require_gui_thread("segmentation visibility update"):
            return
        self._cpu_renderer.set_segmentation_visible(checked)
        if self._mask_actor is not None:
            self._mask_actor.SetVisibility(1 if checked else 0)
        for record in self._organ_actors.values():
            actor = record.get("actor")
            if actor is not None:
                actor.SetVisibility(1 if checked and record.get("visible", True) else 0)
        self._render()

    def _on_volume_toggled(self, checked: bool) -> None:
        if not self._require_gui_thread("volume visibility update"):
            return
        self._cpu_renderer.set_volume_visible(checked)
        if self._volume is not None:
            self._volume.SetVisibility(1 if checked else 0)
        self._render()

    # ---------- Convenience ----------

    def apply_skull_reconstruction(self) -> None:
        """One-click skull reconstruction preset (head CT)."""
        if not self._require_gui_thread("skull reconstruction update"):
            return
        idx = self.preset_combo.findText("Skull (Head CT)")
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self.iso_spin.setValue(250)
        if self.chk_surface.isChecked():
            self.set_isosurface_async(250.0)
        else:
            self.chk_surface.setChecked(True)
        self.set_camera_view('anterior')
        self.statusMessage.emit("Skull reconstruction applied (bone preset + surface at 250 HU).")

    def apply_trunk_bone_view(self) -> None:
        """One-click trunk bone view (thorax/abdomen/pelvis)."""
        if not self._require_gui_thread("trunk bone view update"):
            return
        idx = self.preset_combo.findText("Trunk Bone (Thorax/Abd/Pelvis)")
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self.iso_spin.setValue(250)
        if self.chk_surface.isChecked():
            self.set_isosurface_async(250.0)
        else:
            self.chk_surface.setChecked(True)
        self.set_camera_view('anterior')
        self.statusMessage.emit("Trunk bone view applied (thorax/abdomen/pelvis).")

    def capture_screenshot(self, path: str) -> bool:
        if not self._require_gui_thread("3D screenshot capture"):
            return False
        if self._cpu_backend_active:
            try:
                frame = self._cpu_renderer.render_current_image()
                return bool(frame.save(path))
            except Exception:
                return False
        if not self._vtk_ok or not self.vtk_widget:
            return False
        try:
            w2if = vtk.vtkWindowToImageFilter()
            w2if.SetInput(self.vtk_widget.GetRenderWindow())
            w2if.ReadFrontBufferOff()
            w2if.Update()
            writer = vtk.vtkPNGWriter()
            writer.SetFileName(path)
            writer.SetInputConnection(w2if.GetOutputPort())
            writer.Write()
            return True
        except Exception:
            return False
