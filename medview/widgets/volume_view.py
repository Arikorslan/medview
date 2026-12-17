"""VTK-based 3D volume rendering widget (with graceful fallback).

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


import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QSlider,
    QPushButton, QCheckBox, QSizePolicy, QSpinBox,
)

try:
    import vtk
    from vtk.util import numpy_support
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    _VTK_OK = True
except Exception:
    vtk = None  # type: ignore
    numpy_support = None  # type: ignore
    QVTKRenderWindowInteractor = None  # type: ignore
    _VTK_OK = False


def vtk_available() -> bool:
    return _VTK_OK


def _numpy_to_vtk_image(
    volume_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    origin_xyz=(0.0, 0.0, 0.0),
    *,
    deep: bool = True,
    return_buffer: bool = False,
):
    """Convert a C-order ``(z,y,x)`` array to VTK with x as the fast axis.

    A C-order ``(z,y,x)`` buffer is already laid out x-fastest, matching VTK's
    point ordering. This avoids an unnecessary transpose/flatten copy for large
    volumes. When ``deep=False``, callers must retain the returned NumPy buffer.
    """
    vol = np.asarray(volume_zyx)
    if vol.ndim != 3:
        raise ValueError("Expected 3D volume (z,y,x)")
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
    sx, sy, sz = spacing_xyz
    img.SetSpacing(float(sx), float(sy), float(sz))
    img.SetOrigin(float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2]))
    img.GetPointData().SetScalars(vtk_arr)
    return (img, buffer) if return_buffer else img


class VolumeViewWidget(QWidget):
    """3D volume render panel."""

    statusMessage = Signal(str)
    maximizeRequested = Signal()
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vtk_ok = _VTK_OK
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
        self._volume_task = None
        self._mask_surface_task = None
        self._pending_mask_request = None
        self._surface_task = None
        self._pending_surface_request = None
        self._volume_generation = 0
        self._mask_generation = 0
        self._surface_generation = 0
        self._closing = False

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
        controls.addStretch(1)
        layout.addLayout(controls)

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
        layout.addLayout(controls2)

        if self._vtk_ok:
            self.vtk_widget = QVTKRenderWindowInteractor(self)
            self.vtk_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            layout.addWidget(self.vtk_widget, 1)
            self._setup_renderer()
        else:
            self.vtk_widget = None
            fallback = QLabel("3D volume rendering requires VTK.\nInstall with: pip install vtk")
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback.setStyleSheet("color: #c7d0da; background: #101216; border: 1px solid #3a3e46; padding: 24px;")
            fallback.setMinimumHeight(240)
            layout.addWidget(fallback, 1)

    def _setup_renderer(self) -> None:
        self._renderer = vtk.vtkRenderer()
        self._renderer.SetBackground(0.05, 0.06, 0.08)
        self._renderer.SetBackground2(0.14, 0.17, 0.21)
        self._renderer.GradientBackgroundOn()
        rw = self.vtk_widget.GetRenderWindow()
        rw.AddRenderer(self._renderer)
        self._iren = rw.GetInteractor()
        try:
            self._iren.Initialize()
        except Exception:
            pass

        try:
            axes = vtk.vtkAxesActor()
            self._orientation_widget = vtk.vtkOrientationMarkerWidget()
            self._orientation_widget.SetOrientationMarker(axes)
            self._orientation_widget.SetInteractor(self._iren)
            self._orientation_widget.SetViewport(0.0, 0.0, 0.18, 0.28)
            self._orientation_widget.SetEnabled(1)
            self._orientation_widget.InteractiveOff()
            self._axes = axes
        except Exception:
            self._orientation_widget = None

    def has_volume(self) -> bool:
        return self._image_data is not None

    def set_volume(
        self,
        volume_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        modality: str = "CT",
        *,
        scalar_range: tuple[float, float] | None = None,
    ) -> None:
        """Synchronous compatibility path; interactive workspaces use async."""
        if not self._vtk_ok:
            self.statusMessage.emit("VTK is not available for 3D rendering.")
            return
        self._volume_generation += 1
        self._cancel_handle("_volume_task")
        try:
            image_data, buffer = _numpy_to_vtk_image(
                volume_zyx, spacing_xyz, deep=False, return_buffer=True
            )
            if scalar_range is None:
                scalars = np.asarray(volume_zyx)
                scalar_range = (float(np.min(scalars)), float(np.max(scalars)))
            self._install_volume_data(
                image_data, buffer, volume_zyx, spacing_xyz, modality, scalar_range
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
    ):
        """Prepare the VTK image and range off-thread; install/render on GUI."""
        if not self._vtk_ok:
            self.statusMessage.emit("VTK is not available for 3D rendering.")
            return None
        if self._closing:
            return None
        from ..qt_tasks import run_background_task

        self._volume_generation += 1
        generation = self._volume_generation
        self._cancel_handle("_volume_task")
        self.statusMessage.emit("Preparing 3D volume in the background...")

        def work(progress=None):
            if progress:
                progress(0, 1, "Preparing VTK volume data...")
            image_data, buffer = _numpy_to_vtk_image(
                volume_zyx, spacing_xyz, deep=False, return_buffer=True
            )
            data_range = scalar_range
            if data_range is None:
                values = np.asarray(volume_zyx)
                data_range = (float(np.min(values)), float(np.max(values)))
            if progress:
                progress(1, 1, "Installing 3D volume...")
            return image_data, buffer, data_range

        def current() -> bool:
            return not self._closing and generation == self._volume_generation

        def ready(result):
            if not current():
                return
            self._volume_task = None
            image_data, buffer, data_range = result
            try:
                self._install_volume_data(
                    image_data, buffer, volume_zyx, spacing_xyz, modality, data_range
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
    ) -> None:
        # Any meshes made from the previous image are no longer valid. Do not
        # let a slow filter install an actor against the newly installed volume.
        self._invalidate_surface_requests()
        self._remove_surface_actor()
        self._remove_mask_actor()
        vmin, vmax = map(float, scalar_range)
        if vmax <= vmin:
            vmax = vmin + 1.0
        self._image_data = image_data
        self._volume_buffer = buffer
        self._scalar_range = (vmin, vmax)
        self._spacing_xyz = tuple(float(v) for v in spacing_xyz)
        self._volume_np = volume_zyx
        self._modality = modality

        self._build_volume_actor()
        self._apply_preset_name(self.preset_combo.currentText())
        self._reset_clip()
        self._renderer.ResetCamera()
        self._render()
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
        self._request_cancel(self._surface_task)
        self._request_cancel(self._mask_surface_task)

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
        """Cancel 3D preparation/mesh work before the owning window is destroyed."""
        if self._closing:
            return
        self._closing = True
        self._volume_generation += 1
        self._invalidate_surface_requests()
        handles = (self._volume_task, self._surface_task, self._mask_surface_task)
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
        self._volume_task = None
        self._surface_task = None
        self._mask_surface_task = None

    def _build_volume_actor(self) -> None:
        if self._volume is not None:
            try:
                self._renderer.RemoveVolume(self._volume)
            except Exception:
                pass
        mapper = vtk.vtkSmartVolumeMapper()
        try:
            mapper.SetInputData(self._image_data)
        except Exception:
            mapper.SetInputDataObject(self._image_data)
        try:
            mapper.SetRequestedRenderModeToGPU()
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
        self._renderer.AddVolume(volume)
        self._volume = volume
        self._mapper = mapper
        self._property = prop

    def _apply_preset_name(self, name: str) -> None:
        if not self._vtk_ok or self._image_data is None or self._property is None:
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

    def _render(self) -> None:
        if not self._vtk_ok or not self.vtk_widget:
            return
        try:
            self.vtk_widget.GetRenderWindow().Render()
        except Exception:
            pass

    def reset_camera(self) -> None:
        if not self._vtk_ok or not self._renderer:
            return
        self._renderer.ResetCamera()
        self._render()

    def set_camera_view(self, name: str) -> None:
        """Set camera to a standard anatomical view."""
        if not self._vtk_ok or not self._renderer:
            return
        cam = self._renderer.GetActiveCamera()
        fp = cam.GetFocalPoint()
        dist = cam.GetDistance()
        if dist <= 0:
            self._renderer.ResetCamera()
            dist = cam.GetDistance()
            fp = cam.GetFocalPoint()
        name = name.lower()
        if name == 'anterior':
            cam.SetPosition(fp[0], fp[1] - dist, fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'posterior':
            cam.SetPosition(fp[0], fp[1] + dist, fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'left':
            cam.SetPosition(fp[0] - dist, fp[1], fp[2])
            cam.SetViewUp(0, 0, 1)
        elif name == 'right':
            cam.SetPosition(fp[0] + dist, fp[1], fp[2])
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
        if checked:
            self._update_surface_from_spin()
        else:
            self._surface_generation += 1
            self._pending_surface_request = None
            self._request_cancel(self._surface_task)
            self._remove_surface_actor()
            self._render()

    def _update_surface_from_spin(self) -> None:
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
        if not self._vtk_ok or self._renderer is None or self._image_data is None:
            return None
        if self._closing:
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
        if not self._vtk_ok or self._renderer is None or self._image_data is None:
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
        self._surface_generation += 1
        self._pending_surface_request = None
        self._request_cancel(self._surface_task)
        self._remove_surface_actor()
        self._render()

    # ---------- Clipping ----------

    def _reset_clip(self) -> None:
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
        if not self._vtk_ok or self._mapper is None or self._image_data is None:
            return
        lo = min(self.clip_min.value(), self.clip_max.value())
        hi = max(self.clip_min.value(), self.clip_max.value())
        if lo >= hi:
            hi = min(100, lo + 1)
        # Convert percent to Z bounds in world coords
        extent = self._image_data.GetExtent()  # (xmin,xmax,ymin,ymax,zmin,zmax)
        spacing = self._image_data.GetSpacing()
        origin = self._image_data.GetOrigin()
        zmin = origin[2] + extent[4] * spacing[2]
        zmax = origin[2] + extent[5] * spacing[2]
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
            self._render()
        except Exception:
            pass

    # ---------- Mask overlay ----------

    def set_mask_surface_async(
        self,
        mask_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        color=(0.2, 0.5, 1.0),
        opacity=0.35,
        *,
        snapshot_in_worker: bool = False,
    ):
        """Debounce mask updates and extract the mesh without blocking Qt.

        The default makes a strict call-time snapshot for arbitrary callers.
        Internal versioned producers may request ``snapshot_in_worker`` to
        move the full-volume copy off the GUI thread; newer requests invalidate
        any result whose source changed while that copy was in flight.
        """
        if self._closing or not self._vtk_ok or self._renderer is None:
            return None
        try:
            if snapshot_in_worker:
                # This path is reserved for versioned producers such as
                # Slicer3DWindow: later maskChanged requests supersede an
                # overlapping copy before it can install a stale surface.
                mask_snapshot = np.asarray(mask_zyx)
            else:
                # Strict API default: freeze arbitrary mutable caller input at
                # invocation time before asynchronous mesh work begins.
                mask_snapshot = np.array(mask_zyx, copy=True, order="C")
        except Exception as exc:
            self.statusMessage.emit(f"Could not snapshot segmentation mask: {exc}")
            return None
        self._mask_generation += 1
        self._pending_mask_request = (
            mask_snapshot, tuple(float(v) for v in spacing_xyz), tuple(color), float(opacity),
            self._mask_generation, self._volume_generation, bool(snapshot_in_worker),
        )
        if self._mask_surface_task is not None:
            self._request_cancel(self._mask_surface_task)
            return self._mask_surface_task
        return self._start_pending_mask_surface()

    def _start_pending_mask_surface(self):
        request = self._pending_mask_request
        if request is None or self._closing or self._mask_surface_task is not None:
            return self._mask_surface_task
        from ..qt_tasks import run_background_task

        mask_ref, spacing_xyz, color, opacity, generation, volume_generation, snapshot_in_worker = request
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
            binary = np.ascontiguousarray(np.asarray(mask_data) > 0, dtype=np.uint8)
            voxel_count = int(np.count_nonzero(binary))
            if voxel_count == 0:
                return None, None, None, None, voxel_count
            image_data, buffer = _numpy_to_vtk_image(
                binary, spacing_xyz, deep=False, return_buffer=True
            )
            marching = vtk.vtkMarchingCubes()
            marching.SetInputData(image_data)
            marching.SetValue(0, 0.5)
            marching.Update()
            polydata = vtk.vtkPolyData()
            polydata.ShallowCopy(marching.GetOutput())
            if progress:
                if snapshot_in_worker:
                    progress(chunks + 1, chunks + 1, "Installing segmentation surface...")
                else:
                    progress(1, 1, "Installing segmentation surface...")
            return polydata, marching, image_data, buffer, voxel_count

        def ready(result):
            clear_handle()
            if current():
                polydata, marching, image_data, buffer, voxel_count = result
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
                        self._renderer.AddActor(actor)
                        self._mask_actor = actor
                        self._mask_mapper = mapper
                        self._mask_pipeline = (polydata, marching, image_data, buffer)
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
    ) -> None:
        """Synchronous compatibility path for non-interactive callers."""
        if not self._vtk_ok or self._renderer is None:
            return
        self._mask_generation += 1
        self._pending_mask_request = None
        self._request_cancel(self._mask_surface_task)
        self._remove_mask_actor()
        mask = (np.asarray(mask_zyx) > 0).astype(np.uint8)
        if not np.any(mask):
            self._render()
            self.maskSurfaceReady.emit(0)
            return
        try:
            img, buffer = _numpy_to_vtk_image(mask, spacing_xyz, deep=False, return_buffer=True)
            marching = vtk.vtkMarchingCubes()
            marching.SetInputData(img)
            marching.SetValue(0, 0.5)
            marching.Update()
            polydata = vtk.vtkPolyData()
            polydata.ShallowCopy(marching.GetOutput())
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(polydata)
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetOpacity(float(opacity))
            actor.GetProperty().SetInterpolationToPhong()
            self._renderer.AddActor(actor)
            self._mask_actor = actor
            self._mask_mapper = mapper
            self._mask_pipeline = (polydata, marching, img, buffer)
            if self._clip_planes is not None:
                mapper.SetClippingPlanes(self._clip_planes)
            actor.SetVisibility(1 if self.chk_mask.isChecked() else 0)
            self._render()
            self.maskSurfaceReady.emit(int(np.count_nonzero(mask)))
        except Exception as exc:
            self.statusMessage.emit(f"Mask surface failed: {exc}")

    def clear_mask_surface(self) -> None:
        self._mask_generation += 1
        self._pending_mask_request = None
        self._request_cancel(self._mask_surface_task)
        self._remove_mask_actor()
        self._render()

    def _on_mask_toggled(self, checked: bool) -> None:
        if self._mask_actor is not None:
            self._mask_actor.SetVisibility(1 if checked else 0)
            self._render()

    # ---------- Convenience ----------

    def apply_skull_reconstruction(self) -> None:
        """One-click skull reconstruction preset (head CT)."""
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
