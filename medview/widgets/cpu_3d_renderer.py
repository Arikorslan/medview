"""Small, OpenGL-independent CPU volume renderer used as the last-resort 3D view.

The renderer is deliberately self-contained: it uses NumPy for orthographic
ray casting and Qt's raster painter for display. It therefore remains usable
when VTK cannot create a WGL/GLX context (or when the optional VTK package is
not installed). The CPU path is a lower-resolution preview renderer, not a
replacement for VTK's high-quality volume renderer.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget

_MAX_VOLUME_DIMENSION = 160
_MAX_FRAME_DIMENSION = 360
_MAX_RAY_SAMPLES = 160
_BACKGROUND_RGB = np.asarray((16, 19, 24), dtype=np.float32) / 255.0


def _sample_strides(shape_zyx: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return z/y/x strides that keep the preview volume at a modest size."""
    return tuple(
        max(1, math.ceil(int(size) / _MAX_VOLUME_DIMENSION))
        for size in shape_zyx
    )


def _finite_scalar_range(volume: np.ndarray) -> tuple[float, float]:
    """Get a finite display range without allocating a full-volume mask."""
    values = np.asarray(volume)
    if values.dtype.kind not in "buif":
        raise ValueError("Volume must contain real numeric values")
    if values.dtype.kind == "f":
        minimum = np.inf
        maximum = -np.inf
        flat = values.flat
        chunk_size = 1_000_000
        for start in range(0, int(values.size), chunk_size):
            chunk = np.asarray(flat[start:min(int(values.size), start + chunk_size)])
            finite = chunk[np.isfinite(chunk)]
            if finite.size:
                minimum = min(minimum, float(np.min(finite)))
                maximum = max(maximum, float(np.max(finite)))
        if not np.isfinite(minimum) or not np.isfinite(maximum):
            return 0.0, 1.0
        if not np.isfinite(float(minimum)) or not np.isfinite(float(maximum)):
            raise ValueError("Volume intensity range cannot be represented as finite floats")
        value_range = (float(minimum), float(maximum))
    else:
        value_range = (float(np.min(values)), float(np.max(values)))
    low, high = value_range
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Volume intensity range must be finite")
    if high <= low:
        high = low + 1.0
    return low, high


def _boundary_voxels(labels: np.ndarray) -> np.ndarray:
    """Mark non-zero voxels that touch the background or another label."""
    values = np.asarray(labels)
    occupied = values != 0
    boundary = np.zeros(values.shape, dtype=bool)
    if not np.any(occupied):
        return boundary
    for axis in range(3):
        first = [slice(None)] * 3
        last = [slice(None)] * 3
        first[axis] = 0
        last[axis] = -1
        boundary[tuple(first)] |= occupied[tuple(first)]
        boundary[tuple(last)] |= occupied[tuple(last)]

        current = [slice(None)] * 3
        neighbor = [slice(None)] * 3
        current[axis] = slice(1, None)
        neighbor[axis] = slice(None, -1)
        current_key = tuple(current)
        neighbor_key = tuple(neighbor)
        boundary[current_key] |= (
            occupied[current_key] & (values[current_key] != values[neighbor_key])
        )
        boundary[neighbor_key] |= (
            occupied[neighbor_key] & (values[neighbor_key] != values[current_key])
        )
    return boundary


def _smooth_binary_preview(mask: np.ndarray) -> np.ndarray:
    """Apply a light, dependency-free 3-D blur to a downsampled preview mask."""
    values = np.asarray(mask, dtype=np.float32)
    if values.ndim != 3 or int(np.count_nonzero(values)) < 32:
        return np.asarray(values > 0.0, dtype=np.uint8)
    for axis in range(3):
        padding = [(0, 0)] * 3
        padding[axis] = (1, 1)
        padded = np.pad(values, padding, mode="edge")
        left = [slice(None)] * 3
        center = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(0, -2)
        center[axis] = slice(1, -1)
        right[axis] = slice(2, None)
        values = (
            padded[tuple(left)]
            + 2.0 * padded[tuple(center)]
            + padded[tuple(right)]
        ) * 0.25
    return np.asarray(values >= 0.5, dtype=np.uint8)


def _normalize_rgb(color: Any) -> tuple[float, float, float]:
    if isinstance(color, str):
        value = color.strip().removeprefix("#")
        if len(value) != 6:
            raise ValueError(f"Invalid RGB color: {color!r}")
        try:
            channels = [int(value[index:index + 2], 16) / 255.0 for index in (0, 2, 4)]
        except ValueError as exc:
            raise ValueError(f"Invalid RGB color: {color!r}") from exc
    else:
        channels_array = np.asarray(color, dtype=np.float64).reshape(-1)
        if channels_array.size != 3 or not np.all(np.isfinite(channels_array)):
            raise ValueError("RGB color must contain three finite values")
        if float(np.max(np.abs(channels_array))) > 1.0:
            channels_array = channels_array / 255.0
        channels = channels_array.tolist()
    return tuple(float(value) for value in np.clip(channels, 0.0, 1.0))


def _normalize_styles(styles) -> tuple[dict[str, Any], ...]:
    normalized: dict[int, dict[str, Any]] = {}
    for item in styles or ():
        if not isinstance(item, dict):
            raise TypeError("Each segment style must be a mapping")
        label = int(item.get("label", 0))
        if not 1 <= label <= 255:
            raise ValueError(f"Segment labels must be between 1 and 255; got {label}")
        opacity = float(item.get("opacity", 0.35))
        if not np.isfinite(opacity):
            raise ValueError("Segment opacity must be finite")
        normalized[label] = {
            "label": label,
            "name": str(item.get("name") or f"Segment {label}"),
            "color": _normalize_rgb(item.get("color", (0.2, 0.5, 1.0))),
            "opacity": float(np.clip(opacity, 0.0, 1.0)),
            "visible": bool(item.get("visible", True)),
        }
    return tuple(normalized[label] for label in sorted(normalized))


def _count_requested_labels(labels: np.ndarray, label_ids: tuple[int, ...]) -> dict[int, int]:
    """Count selected labels in bounded chunks without making a full-size copy."""
    counts = {label: 0 for label in label_ids}
    if not counts:
        return counts
    source = np.asarray(labels)
    flat_size = int(source.size)
    chunk_size = 2 * 1024 * 1024
    if source.dtype.kind in "bu" and source.dtype.itemsize == 1:
        for start in range(0, flat_size, chunk_size):
            chunk = source.flat[start:min(flat_size, start + chunk_size)]
            histogram = np.bincount(chunk, minlength=256)
            for label in label_ids:
                counts[label] += int(histogram[label])
        return counts
    for start in range(0, flat_size, chunk_size):
        chunk = np.asarray(source.flat[start:min(flat_size, start + chunk_size)])
        for label in label_ids:
            counts[label] += int(np.count_nonzero(chunk == label))
    return counts


class Cpu3DRenderer(QWidget):
    """Low-resolution CPU ray caster with mouse orbit, pan, zoom, and picking."""

    pointPicked = Signal(float, float, float)
    renderError = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoFillBackground(False)

        self._volume_source: np.ndarray | None = None
        self._volume_data: np.ndarray | None = None
        self._volume_stride_zyx = (1, 1, 1)
        self._spacing_xyz = (1.0, 1.0, 1.0)
        self._origin_xyz = np.zeros(3, dtype=np.float64)
        self._direction_xyz = np.eye(3, dtype=np.float64)
        self._volume_affine = np.eye(3, dtype=np.float64)
        self._volume_inverse = np.eye(3, dtype=np.float64)
        self._scalar_range = (0.0, 1.0)
        self._modality = "CT"

        self._segmentation_data: np.ndarray | None = None
        self._segmentation_boundary: np.ndarray | None = None
        self._segmentation_origin = np.zeros(3, dtype=np.float64)
        self._segmentation_affine = np.eye(3, dtype=np.float64)
        self._segmentation_inverse = np.eye(3, dtype=np.float64)
        self._segmentation_styles: tuple[dict[str, Any], ...] = ()
        self._segmentation_color_lut = np.zeros((256, 3), dtype=np.float32)
        self._segmentation_alpha_lut = np.zeros(256, dtype=np.float32)
        self._segmentation_visible_lut = np.zeros(256, dtype=bool)
        self._segmentation_voxel_count = 0

        self._surface_boundary: np.ndarray | None = None
        self._surface_threshold: float | None = None
        self._surface_color = np.asarray((0.92, 0.86, 0.76), dtype=np.float32)
        self._surface_opacity = 1.0

        self._preset = "CT Bone"
        self._opacity = 0.65
        self._volume_visible = True
        self._segmentation_visible = True
        self._clip_percent = (0.0, 100.0)

        self._azimuth = -60.0
        self._elevation = 20.0
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._pressed_button = Qt.MouseButton.NoButton
        self._last_mouse_position = QPoint()
        self._drag_distance = 0

        self._last_frame: QImage | None = None
        self._last_ray_state: dict[str, Any] | None = None
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(35)
        self._render_timer.timeout.connect(self._render_for_widget)

    @property
    def has_volume(self) -> bool:
        return self._volume_data is not None

    def set_volume(
        self,
        volume_zyx: np.ndarray,
        spacing_xyz=(1.0, 1.0, 1.0),
        *,
        scalar_range: tuple[float, float] | None = None,
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=None,
        modality: str = "CT",
    ) -> None:
        volume = np.asarray(volume_zyx)
        if volume.ndim != 3 or any(int(size) <= 0 for size in volume.shape):
            raise ValueError("Expected a non-empty 3D volume (z, y, x)")
        if volume.dtype.kind not in "buif":
            raise ValueError("Volume must contain real numeric values")
        spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3)
        # Own geometry inputs so caller mutation cannot desynchronize the
        # stored origin/direction from their already-computed affine matrices.
        origin = np.array(origin_xyz, dtype=np.float64, copy=True).reshape(3)
        direction = (
            np.eye(3, dtype=np.float64)
            if direction_xyz is None
            else np.array(direction_xyz, dtype=np.float64, copy=True).reshape(3, 3)
        )
        if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
            raise ValueError("Spacing must contain three positive finite values")
        if not np.all(np.isfinite(origin)):
            raise ValueError("Origin must contain three finite values")
        if not np.all(np.isfinite(direction)) or abs(float(np.linalg.det(direction))) <= 1e-8:
            raise ValueError("Direction matrix must be finite and non-singular")

        strides_zyx = _sample_strides(tuple(int(value) for value in volume.shape))
        stride_z, stride_y, stride_x = strides_zyx
        preview = volume[::stride_z, ::stride_y, ::stride_x]
        stride_xyz = np.asarray((stride_x, stride_y, stride_z), dtype=np.float64)
        preview_spacing = spacing * stride_xyz
        affine = direction @ np.diag(preview_spacing)
        try:
            inverse = np.linalg.inv(affine)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Volume geometry is singular") from exc

        if scalar_range is None:
            value_range = _finite_scalar_range(volume)
        else:
            value_range = tuple(float(value) for value in scalar_range)
            if len(value_range) != 2 or not np.all(np.isfinite(value_range)):
                raise ValueError("Scalar range must contain two finite values")
        lo, hi = value_range
        if hi <= lo:
            hi = lo + 1.0

        self._volume_source = volume
        self._volume_data = preview
        self._volume_stride_zyx = strides_zyx
        self._spacing_xyz = tuple(float(value) for value in preview_spacing)
        self._origin_xyz = origin
        self._direction_xyz = direction
        self._volume_affine = affine
        self._volume_inverse = inverse
        self._scalar_range = (lo, hi)
        self._modality = str(modality or "CT")
        self.clear_segmentation()
        self.clear_surface()
        self._clip_percent = (0.0, 100.0)
        self.reset_camera()
        self.request_render()

    def set_preset(self, name: str, opacity: float | None = None) -> None:
        self._preset = str(name or "CT Bone")
        if opacity is not None:
            opacity_value = float(opacity)
            if not np.isfinite(opacity_value):
                raise ValueError("Volume opacity must be finite")
            self._opacity = float(np.clip(opacity_value, 0.0, 1.0))
        self.request_render()

    def set_volume_visible(self, visible: bool) -> None:
        self._volume_visible = bool(visible)
        self.request_render()

    def set_segmentation_visible(self, visible: bool) -> None:
        self._segmentation_visible = bool(visible)
        self.request_render()

    def set_clip_percent(self, minimum: float, maximum: float) -> None:
        lo = float(np.clip(minimum, 0.0, 100.0))
        hi = float(np.clip(maximum, 0.0, 100.0))
        if lo > hi:
            lo, hi = hi, lo
        if lo >= hi:
            hi = min(100.0, lo + 1.0)
            if lo >= hi:
                lo = max(0.0, hi - 1.0)
        self._clip_percent = (lo, hi)
        self.request_render()

    def set_binary_mask(
        self,
        mask_zyx: np.ndarray,
        color=(0.2, 0.5, 1.0),
        opacity=0.35,
        *,
        label_value: int | None = None,
        origin_xyz=None,
        direction_xyz=None,
        spacing_xyz=None,
    ) -> int:
        mask = np.asarray(mask_zyx)
        if mask.ndim != 3 or any(int(size) <= 0 for size in mask.shape):
            raise ValueError("Expected a non-empty 3D segmentation mask (z, y, x)")
        if mask.dtype.kind not in "buif":
            raise ValueError("Mask must contain boolean, integer, or floating-point labels")
        if self._volume_source is not None and mask.shape != self._volume_source.shape:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} does not match volume shape "
                f"{tuple(self._volume_source.shape)}"
            )
        strides = self._volume_stride_zyx if self._volume_source is not None and mask.shape == self._volume_source.shape else _sample_strides(mask.shape)
        stride_z, stride_y, stride_x = strides
        sampled = mask[::stride_z, ::stride_y, ::stride_x]
        opacity_value = float(opacity)
        if not np.isfinite(opacity_value):
            raise ValueError("Segmentation opacity must be finite")
        selected = sampled > 0 if label_value is None else sampled == int(label_value)
        # Keep fallback surfaces single-colored and reduce voxel stair-stepping
        # without altering the original mask or its reported voxel count.
        labels = _smooth_binary_preview(selected)
        styles = ({
            "label": 1,
            "name": "Selected segment",
            "color": _normalize_rgb(color),
            "opacity": float(np.clip(opacity_value, 0.0, 1.0)),
            "visible": True,
        },)
        count = self._count_binary(mask, label_value)
        self._install_segmentation(labels, styles, origin_xyz, direction_xyz, spacing_xyz, strides)
        self._segmentation_voxel_count = count
        return count

    def set_multi_label_mask(
        self,
        labels_zyx: np.ndarray,
        segment_styles,
        *,
        origin_xyz=None,
        direction_xyz=None,
        spacing_xyz=None,
    ) -> tuple[int, int]:
        labels = np.asarray(labels_zyx)
        if labels.ndim != 3 or any(int(size) <= 0 for size in labels.shape):
            raise ValueError("Expected a non-empty 3D label volume (z, y, x)")
        if labels.dtype.kind not in "bui":
            raise ValueError("Segment label volume must use boolean or integer labels")
        if labels.size:
            minimum, maximum = int(np.min(labels)), int(np.max(labels))
            if minimum < 0 or maximum > 255:
                raise ValueError("Segment labels must be in the range 0 through 255")
        styles = _normalize_styles(segment_styles)
        label_ids = tuple(style["label"] for style in styles)
        counts = _count_requested_labels(labels, label_ids)
        strides = self._volume_stride_zyx if self._volume_source is not None and labels.shape == self._volume_source.shape else _sample_strides(labels.shape)
        stride_z, stride_y, stride_x = strides
        sampled = labels[::stride_z, ::stride_y, ::stride_x]
        sampled_u8 = np.asarray(sampled, dtype=np.uint8)
        self._install_segmentation(sampled_u8, styles, origin_xyz, direction_xyz, spacing_xyz, strides)
        visible_styles = tuple(
            style for style in styles
            if style["visible"] and style["opacity"] > 0.0 and counts.get(style["label"], 0) > 0
        )
        total_voxels = int(sum(counts.get(style["label"], 0) for style in visible_styles))
        self._segmentation_voxel_count = total_voxels
        self.request_render()
        return len(visible_styles), total_voxels

    def install_prepared_multilabel_preview(
        self,
        labels_zyx: np.ndarray,
        segment_styles,
        *,
        boundary_zyx: np.ndarray,
        origin_xyz,
        direction_xyz,
        spacing_xyz,
        voxel_count: int = 0,
    ) -> None:
        """Install a worker-prepared, downsampled fallback overlay cheaply."""
        labels = np.asarray(labels_zyx)
        boundary = np.asarray(boundary_zyx, dtype=bool)
        if labels.ndim != 3 or labels.dtype != np.uint8:
            raise ValueError("Prepared CPU preview labels must be a 3-D uint8 array")
        if boundary.shape != labels.shape:
            raise ValueError("Prepared CPU preview boundary shape does not match labels")
        if not labels.flags.c_contiguous or not boundary.flags.c_contiguous:
            raise ValueError("Prepared CPU preview arrays must be C-contiguous")
        styles = _normalize_styles(segment_styles)
        self._install_segmentation(
            labels,
            styles,
            origin_xyz,
            direction_xyz,
            spacing_xyz,
            (1, 1, 1),
            prepared_boundary=boundary,
            copy_labels=False,
        )
        self._segmentation_voxel_count = max(0, int(voxel_count))
        self.request_render()

    def _install_segmentation(
        self,
        labels: np.ndarray,
        styles: tuple[dict[str, Any], ...],
        origin_xyz,
        direction_xyz,
        spacing_xyz,
        strides_zyx: tuple[int, int, int],
        *,
        prepared_boundary: np.ndarray | None = None,
        copy_labels: bool = True,
    ) -> None:
        stride_z, stride_y, stride_x = strides_zyx
        stride_xyz = np.asarray((stride_x, stride_y, stride_z), dtype=np.float64)
        if spacing_xyz is None:
            base_spacing = np.asarray(self._spacing_xyz, dtype=np.float64)
            # _spacing_xyz is already scaled for volume decimation; undo it when
            # a separately shaped mask needs its own automatically selected stride.
            if self._volume_source is not None and tuple(labels.shape) == tuple(self._volume_data.shape):
                mask_spacing = base_spacing
            else:
                mask_spacing = np.asarray((1.0, 1.0, 1.0), dtype=np.float64) * stride_xyz
        else:
            mask_spacing = np.asarray(spacing_xyz, dtype=np.float64).reshape(3) * stride_xyz
        if spacing_xyz is None and self._volume_source is not None:
            source_spacing = np.asarray(self._spacing_xyz, dtype=np.float64) / np.asarray(
                (self._volume_stride_zyx[2], self._volume_stride_zyx[1], self._volume_stride_zyx[0]),
                dtype=np.float64,
            )
            if tuple(labels.shape) == tuple(self._volume_data.shape):
                mask_spacing = np.asarray(self._spacing_xyz, dtype=np.float64)
            elif tuple(labels.shape) == tuple(self._volume_source.shape):
                mask_spacing = source_spacing * stride_xyz
        if not np.all(np.isfinite(mask_spacing)) or np.any(mask_spacing <= 0.0):
            raise ValueError("Segmentation spacing must contain three positive finite values")

        origin = (
            self._origin_xyz.copy()
            if origin_xyz is None
            else np.asarray(origin_xyz, dtype=np.float64).reshape(3)
        )
        direction = (
            self._direction_xyz.copy()
            if direction_xyz is None
            else np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
        )
        if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction)):
            raise ValueError("Segmentation geometry must contain finite values")
        determinant = float(np.linalg.det(direction))
        if not np.isfinite(determinant) or abs(determinant) <= 1e-8:
            raise ValueError("Segmentation direction must be non-singular")
        affine = direction @ np.diag(mask_spacing)
        if not np.all(np.isfinite(affine)):
            raise ValueError("Segmentation affine must contain finite values")
        try:
            inverse = np.linalg.inv(affine)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Segmentation geometry is singular") from exc

        # Ordinary public callers receive an owned snapshot. The 3D view's
        # background worker may instead hand over a read-only, contiguous label
        # array and its already-computed boundary to keep GUI installation cheap.
        self._segmentation_data = np.array(
            labels, dtype=np.uint8, copy=copy_labels, order="C"
        )
        if prepared_boundary is not None:
            boundary = np.asarray(prepared_boundary, dtype=bool)
            if boundary.shape != self._segmentation_data.shape:
                raise ValueError("Prepared segmentation boundary shape does not match labels")
            self._segmentation_boundary = boundary
        else:
            self._segmentation_boundary = _boundary_voxels(self._segmentation_data)
        self._segmentation_origin = np.array(origin, dtype=np.float64, copy=True)
        self._segmentation_affine = affine
        self._segmentation_inverse = inverse
        self._segmentation_styles = styles
        self._segmentation_color_lut.fill(0.0)
        self._segmentation_alpha_lut.fill(0.0)
        self._segmentation_visible_lut.fill(False)
        for style in styles:
            label = int(style["label"])
            self._segmentation_color_lut[label] = style["color"]
            self._segmentation_alpha_lut[label] = style["opacity"]
            self._segmentation_visible_lut[label] = bool(style["visible"] and style["opacity"] > 0.0)
        self.request_render()

    @staticmethod
    def _count_binary(mask: np.ndarray, label_value: int | None) -> int:
        source = np.asarray(mask)
        count = 0
        flat_size = int(source.size)
        chunk_size = 2 * 1024 * 1024
        for start in range(0, flat_size, chunk_size):
            chunk = np.asarray(source.flat[start:min(flat_size, start + chunk_size)])
            if source.dtype.kind == "f" and not np.all(np.isfinite(chunk)):
                raise ValueError("Segmentation mask contains NaN or Inf values")
            if label_value is None:
                selected = chunk if source.dtype.kind in "bu" else chunk > 0
            else:
                selected = chunk == int(label_value)
            count += int(np.count_nonzero(selected))
        return count

    def clear_segmentation(self) -> None:
        self._segmentation_data = None
        self._segmentation_boundary = None
        self._segmentation_styles = ()
        self._segmentation_color_lut.fill(0.0)
        self._segmentation_alpha_lut.fill(0.0)
        self._segmentation_visible_lut.fill(False)
        self._segmentation_voxel_count = 0
        self.request_render()

    def set_isosurface(self, threshold: float, color=(0.92, 0.86, 0.76), opacity=1.0) -> None:
        if self._volume_data is None:
            self.clear_surface()
            return
        threshold_value = float(threshold)
        if not np.isfinite(threshold_value):
            raise ValueError("Surface threshold must be finite")
        selected = np.asarray(self._volume_data >= threshold_value, dtype=np.uint8)
        opacity_value = float(opacity)
        if not np.isfinite(opacity_value):
            raise ValueError("Surface opacity must be finite")
        self._surface_boundary = _boundary_voxels(selected)
        self._surface_threshold = threshold_value
        self._surface_color = np.asarray(_normalize_rgb(color), dtype=np.float32)
        self._surface_opacity = float(np.clip(opacity_value, 0.0, 1.0))
        self.request_render()

    def clear_surface(self) -> None:
        self._surface_boundary = None
        self._surface_threshold = None
        self.request_render()

    def reset_camera(self) -> None:
        self._azimuth = -60.0
        self._elevation = 20.0
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.request_render()

    def set_camera_view(self, name: str) -> None:
        view = str(name or "anterior").lower()
        if view == "anterior":
            self._azimuth, self._elevation = -90.0, 0.0
        elif view == "posterior":
            self._azimuth, self._elevation = 90.0, 0.0
        elif view == "left":
            self._azimuth, self._elevation = 0.0, 0.0
        elif view == "right":
            self._azimuth, self._elevation = 180.0, 0.0
        elif view == "superior":
            self._azimuth, self._elevation = -90.0, 89.5
        elif view == "inferior":
            self._azimuth, self._elevation = 90.0, -89.5
        else:
            return
        self.request_render()

    def adopt_camera(
        self,
        position,
        focal_point,
        *,
        parallel_scale: float | None = None,
        view_angle: float | None = None,
    ) -> None:
        """Approximate the current VTK orbit/zoom when switching to CPU mode."""
        position_array = np.asarray(position, dtype=np.float64).reshape(3)
        focal = np.asarray(focal_point, dtype=np.float64).reshape(3)
        offset = position_array - focal
        distance = float(np.linalg.norm(offset))
        if not np.isfinite(distance) or distance <= 1e-8:
            return
        direction = offset / distance
        self._azimuth = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
        self._elevation = math.degrees(float(np.arcsin(np.clip(direction[2], -1.0, 1.0))))
        _, right, up = self._camera_basis()
        if self._volume_data is not None:
            dimensions = np.asarray(
                (self._volume_data.shape[2], self._volume_data.shape[1], self._volume_data.shape[0]),
                dtype=np.float64,
            )
            center_index = (dimensions - 1.0) / 2.0
            center = self._origin_xyz + self._volume_affine @ center_index
            focus_delta = focal - center
            self._pan_x = float(np.dot(focus_delta, right))
            self._pan_y = float(np.dot(focus_delta, up))
            corners_index = np.asarray(
                [
                    (x, y, z)
                    for x in (-0.5, dimensions[0] - 0.5)
                    for y in (-0.5, dimensions[1] - 0.5)
                    for z in (-0.5, dimensions[2] - 0.5)
                ],
                dtype=np.float64,
            )
            corners_world = self._origin_xyz + corners_index @ self._volume_affine.T
            relative = corners_world - center
            range_x = max(float(np.ptp(relative @ right)), 1e-6)
            range_y = max(float(np.ptp(relative @ up)), 1e-6)
            aspect = max(0.5, self.width() / max(1.0, float(self.height())))
            base_height = max(range_y, range_x / aspect) * 1.08
            if parallel_scale is not None and np.isfinite(parallel_scale) and parallel_scale > 1e-8:
                view_height = 2.0 * float(parallel_scale)
            elif view_angle is not None and np.isfinite(view_angle):
                view_height = 2.0 * distance * math.tan(
                    math.radians(float(np.clip(view_angle, 1.0, 179.0))) / 2.0
                )
            else:
                view_height = base_height
            if view_height > 1e-8:
                self._zoom = float(np.clip(base_height / view_height, 0.25, 8.0))
        self.request_render()

    def request_render(self) -> None:
        # A pending camera/volume/mask change makes the previous pick rays stale.
        self._last_ray_state = None
        if self.isVisible() and not self._render_timer.isActive():
            self._render_timer.start()

    def shutdown(self) -> None:
        self._render_timer.stop()

    @staticmethod
    def _bounded_frame_size(width: int, height: int) -> tuple[int, int]:
        """Cap raster size uniformly so display scaling keeps the true aspect."""
        width = max(1, int(width))
        height = max(1, int(height))
        scale = min(1.0, _MAX_FRAME_DIMENSION / max(width, height))
        return max(1, round(width * scale)), max(1, round(height * scale))

    def render_frame(self, width: int, height: int) -> np.ndarray:
        """Ray-cast and return an RGBA frame; exposed for diagnostics/tests."""
        self._last_ray_state = None
        if self._volume_data is None:
            raise RuntimeError("No volume is installed")
        width, height = self._bounded_frame_size(width, height)
        camera, right, up = self._camera_basis()
        volume_shape_zyx = self._volume_data.shape
        dimensions_xyz = np.asarray(
            (volume_shape_zyx[2], volume_shape_zyx[1], volume_shape_zyx[0]),
            dtype=np.float64,
        )
        corners_index = np.asarray(
            [
                (x, y, z)
                for x in (-0.5, dimensions_xyz[0] - 0.5)
                for y in (-0.5, dimensions_xyz[1] - 0.5)
                for z in (-0.5, dimensions_xyz[2] - 0.5)
            ],
            dtype=np.float64,
        )
        corners_world = self._origin_xyz + corners_index @ self._volume_affine.T
        volume_center_index = (dimensions_xyz - 1.0) / 2.0
        volume_center = self._origin_xyz + self._volume_affine @ volume_center_index
        relative_corners = corners_world - volume_center
        projected_x = relative_corners @ right
        projected_y = relative_corners @ up
        range_x = max(float(np.ptp(projected_x)), 1e-6)
        range_y = max(float(np.ptp(projected_y)), 1e-6)
        aspect = width / max(1.0, float(height))
        span_x = max(range_x, range_y * aspect) * 1.08 / max(0.25, self._zoom)
        units_per_pixel = span_x / width
        center_distance = float(np.linalg.norm(corners_world.max(axis=0) - corners_world.min(axis=0)))
        ray_start_distance = max(center_distance * 2.0, 1.0)
        target = (
            volume_center
            + right * self._pan_x
            + up * self._pan_y
            + camera * ray_start_distance
        )
        x_offsets = (np.arange(width, dtype=np.float64) + 0.5 - width / 2.0) * units_per_pixel
        y_offsets = (height / 2.0 - np.arange(height, dtype=np.float64) - 0.5) * units_per_pixel
        world_origins = (
            target[None, None, :]
            + x_offsets[None, :, None] * right[None, None, :]
            + y_offsets[:, None, None] * up[None, None, :]
        )

        index_origins = (world_origins - self._origin_xyz) @ self._volume_inverse.T
        index_direction = self._volume_inverse @ (-camera)
        ray_enter, ray_exit, ray_valid = self._intersect_box(
            index_origins,
            index_direction,
            dimensions_xyz,
        )
        ray_enter, ray_exit, ray_valid = self._apply_z_clip(
            world_origins, -camera, ray_enter, ray_exit, ray_valid, corners_world
        )
        if not np.any(ray_valid):
            return self._background_frame(height, width)

        sample_count = max(
            24,
            min(_MAX_RAY_SAMPLES, math.ceil(float(np.max(dimensions_xyz)) * 1.1)),
        )
        base_rgb = np.zeros((height, width, 3), dtype=np.float32)
        base_alpha = np.zeros((height, width), dtype=np.float32)
        has_surface = self._surface_boundary is not None and self._surface_opacity > 0.0
        has_segmentation = (
            self._segmentation_visible
            and self._segmentation_data is not None
            and self._segmentation_boundary is not None
            and bool(np.any(self._segmentation_visible_lut))
        )
        has_overlay = has_surface or has_segmentation
        overlay_accum_rgb = (
            np.zeros((height, width, 3), dtype=np.float32) if has_overlay else None
        )
        overlay_accum_alpha = (
            np.zeros((height, width), dtype=np.float32) if has_overlay else None
        )
        preset_lower = self._preset.lower()
        is_mip = "mip" in preset_lower and "minip" not in preset_lower
        is_minip = "minip" in preset_lower
        projection = np.full((height, width), -np.inf if is_mip else np.inf, dtype=np.float32)
        projection_found = np.zeros((height, width), dtype=bool)

        seg_origins = None
        seg_direction = None
        if self._segmentation_data is not None:
            seg_origins = (world_origins - self._segmentation_origin) @ self._segmentation_inverse.T
            seg_direction = self._segmentation_inverse @ (-camera)

        volume_dims = dimensions_xyz.astype(np.int64)
        seg_shape_zyx = (
            self._segmentation_data.shape
            if self._segmentation_data is not None
            else (0, 0, 0)
        )
        seg_dims = np.asarray(
            (seg_shape_zyx[2], seg_shape_zyx[1], seg_shape_zyx[0]),
            dtype=np.int64,
        )
        clip_low, clip_high = self._clip_world_z(corners_world)
        volume_data = self._volume_data

        for sample_index in range(sample_count):
            fraction = (sample_index + 0.5) / sample_count
            distance = ray_enter + (ray_exit - ray_enter) * fraction
            valid = ray_valid & (distance >= ray_enter) & (distance <= ray_exit)
            if not np.any(valid):
                continue
            world_z = world_origins[..., 2] - camera[2] * distance
            valid &= (world_z >= clip_low) & (world_z <= clip_high)
            if not np.any(valid):
                continue

            ix = np.rint(index_origins[..., 0] + index_direction[0] * distance).astype(np.int32)
            iy = np.rint(index_origins[..., 1] + index_direction[1] * distance).astype(np.int32)
            iz = np.rint(index_origins[..., 2] + index_direction[2] * distance).astype(np.int32)
            np.clip(ix, 0, volume_dims[0] - 1, out=ix)
            np.clip(iy, 0, volume_dims[1] - 1, out=iy)
            np.clip(iz, 0, volume_dims[2] - 1, out=iz)

            if self._volume_visible:
                values = np.asarray(volume_data[iz, iy, ix], dtype=np.float32)
                finite = np.isfinite(values)
                valid_volume = valid & finite
                if is_mip:
                    projection = np.maximum(projection, np.where(valid_volume, values, -np.inf))
                    projection_found |= valid_volume
                elif is_minip:
                    projection = np.minimum(projection, np.where(valid_volume, values, np.inf))
                    projection_found |= valid_volume
                else:
                    sample_rgb, sample_alpha = self._transfer(values)
                    sample_alpha *= valid_volume
                    self._composite(
                        base_rgb,
                        base_alpha,
                        sample_rgb,
                        sample_alpha,
                    )

            if has_overlay:
                sample_overlay_rgb = np.zeros((height, width, 3), dtype=np.float32)
                sample_overlay_alpha = np.zeros((height, width), dtype=np.float32)
                if has_surface:
                    surface_hit = self._surface_boundary[iz, iy, ix] & valid
                    alpha = surface_hit.astype(np.float32) * self._surface_opacity
                    self._composite(
                        sample_overlay_rgb,
                        sample_overlay_alpha,
                        np.broadcast_to(self._surface_color, sample_overlay_rgb.shape),
                        alpha,
                    )
                if has_segmentation:
                    seg_index = seg_origins + seg_direction * distance[..., None]
                    sx = np.rint(seg_index[..., 0]).astype(np.int32)
                    sy = np.rint(seg_index[..., 1]).astype(np.int32)
                    sz = np.rint(seg_index[..., 2]).astype(np.int32)
                    seg_in_bounds = (
                        (sx >= 0) & (sx < seg_dims[0])
                        & (sy >= 0) & (sy < seg_dims[1])
                        & (sz >= 0) & (sz < seg_dims[2])
                    )
                    np.clip(sx, 0, max(0, seg_dims[0] - 1), out=sx)
                    np.clip(sy, 0, max(0, seg_dims[1] - 1), out=sy)
                    np.clip(sz, 0, max(0, seg_dims[2] - 1), out=sz)
                    seg_values = self._segmentation_data[sz, sy, sx]
                    seg_hit = (
                        valid
                        & seg_in_bounds
                        & self._segmentation_boundary[sz, sy, sx]
                        & self._segmentation_visible_lut[seg_values]
                    )
                    seg_alpha = self._segmentation_alpha_lut[seg_values] * seg_hit
                    seg_colors = self._segmentation_color_lut[seg_values]
                    self._composite(
                        sample_overlay_rgb,
                        sample_overlay_alpha,
                        seg_colors,
                        seg_alpha,
                    )

                if is_mip or is_minip:
                    self._composite_premultiplied(
                        overlay_accum_rgb,
                        overlay_accum_alpha,
                        sample_overlay_rgb,
                        sample_overlay_alpha,
                    )
                else:
                    self._composite_premultiplied(
                        base_rgb,
                        base_alpha,
                        sample_overlay_rgb,
                        sample_overlay_alpha,
                    )

        if is_mip or is_minip:
            if self._volume_visible:
                projection[~projection_found] = self._scalar_range[0]
                base_rgb, base_alpha = self._projection_color(projection, projection_found)
            if has_overlay:
                self._composite_premultiplied(
                    base_rgb, base_alpha, overlay_accum_rgb, overlay_accum_alpha
                )

        final_rgb = base_rgb + _BACKGROUND_RGB[None, None, :] * (1.0 - base_alpha[..., None])
        final_rgb = np.clip(final_rgb, 0.0, 1.0)
        frame = np.empty((height, width, 4), dtype=np.uint8)
        frame[..., :3] = np.rint(final_rgb * 255.0).astype(np.uint8)
        frame[..., 3] = 255

        self._last_ray_state = {
            "width": width,
            "height": height,
            "world_origins": world_origins,
            "volume_index_origins": index_origins,
            "volume_index_direction": index_direction,
            "ray_enter": ray_enter,
            "ray_exit": ray_exit,
            "ray_valid": ray_valid,
            "sample_count": sample_count,
            "camera": camera,
            "clip_low": clip_low,
            "clip_high": clip_high,
        }
        return frame

    def _camera_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        azimuth = math.radians(self._azimuth)
        elevation = math.radians(float(np.clip(self._elevation, -89.5, 89.5)))
        camera = np.asarray(
            (
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                math.sin(elevation),
            ),
            dtype=np.float64,
        )
        camera /= max(float(np.linalg.norm(camera)), 1e-12)
        look = -camera
        reference_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        right = np.cross(look, reference_up)
        if float(np.linalg.norm(right)) < 1e-8:
            reference_up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
            right = np.cross(look, reference_up)
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up = np.cross(right, look)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        return camera, right, up

    @staticmethod
    def _intersect_box(
        index_origins: np.ndarray,
        index_direction: np.ndarray,
        dimensions_xyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = index_origins.shape[:2]
        enter = np.full(shape, -np.inf, dtype=np.float64)
        exit = np.full(shape, np.inf, dtype=np.float64)
        valid = np.ones(shape, dtype=bool)
        for axis in range(3):
            low = -0.5
            high = float(dimensions_xyz[axis]) - 0.5
            direction = float(index_direction[axis])
            origin = index_origins[..., axis]
            if abs(direction) < 1e-12:
                valid &= (origin >= low) & (origin <= high)
                continue
            first = (low - origin) / direction
            last = (high - origin) / direction
            enter = np.maximum(enter, np.minimum(first, last))
            exit = np.minimum(exit, np.maximum(first, last))
        enter = np.maximum(enter, 0.0)
        valid &= exit >= enter
        return enter, exit, valid

    def _clip_world_z(self, corners_world: np.ndarray) -> tuple[float, float]:
        minimum_z = float(np.min(corners_world[:, 2]))
        maximum_z = float(np.max(corners_world[:, 2]))
        lo, hi = self._clip_percent
        return (
            minimum_z + (maximum_z - minimum_z) * (lo / 100.0),
            minimum_z + (maximum_z - minimum_z) * (hi / 100.0),
        )

    def _apply_z_clip(
        self,
        world_origins: np.ndarray,
        ray_direction: np.ndarray,
        enter: np.ndarray,
        exit: np.ndarray,
        valid: np.ndarray,
        corners_world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_low, z_high = self._clip_world_z(corners_world)
        z_direction = float(ray_direction[2])
        if abs(z_direction) < 1e-12:
            inside = (world_origins[..., 2] >= z_low) & (world_origins[..., 2] <= z_high)
            valid &= inside
            return enter, exit, valid
        first = (z_low - world_origins[..., 2]) / z_direction
        last = (z_high - world_origins[..., 2]) / z_direction
        enter = np.maximum(enter, np.minimum(first, last))
        exit = np.minimum(exit, np.maximum(first, last))
        valid &= exit >= enter
        return enter, exit, valid

    def _transfer(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        minimum, maximum = self._scalar_range
        preset = self._preset.lower()
        opacity_scale = max(0.02, self._opacity)
        if "skull" in preset or "bone" in preset:
            ramp = np.clip((values - 150.0) / 1350.0, 0.0, 1.0)
            rgb = np.stack(
                (0.70 + 0.29 * ramp, 0.64 + 0.30 * ramp, 0.52 + 0.43 * ramp),
                axis=-1,
            )
            alpha = np.clip((values - 140.0) / 500.0, 0.0, 1.0) * (0.10 * opacity_scale)
        elif "lung" in preset:
            ramp = np.clip((values + 900.0) / 1800.0, 0.0, 1.0)
            rgb = np.stack((0.20 + 0.75 * ramp, 0.25 + 0.70 * ramp, 0.70 + 0.25 * ramp), axis=-1)
            alpha = np.clip((values + 950.0) / 1100.0, 0.0, 1.0) * (0.075 * opacity_scale)
        elif "angio" in preset or "vessel" in preset:
            ramp = np.clip((values - 0.0) / 700.0, 0.0, 1.0)
            rgb = np.stack((0.70 + 0.30 * ramp, 0.10 + 0.75 * ramp, 0.08 + 0.52 * ramp), axis=-1)
            alpha = np.clip((values - 100.0) / 500.0, 0.0, 1.0) * (0.10 * opacity_scale)
        elif "soft" in preset:
            ramp = np.clip((values + 160.0) / 400.0, 0.0, 1.0)
            rgb = np.stack((0.48 + 0.46 * ramp, 0.20 + 0.65 * ramp, 0.18 + 0.58 * ramp), axis=-1)
            alpha = np.clip((values + 180.0) / 420.0, 0.0, 1.0) * (0.085 * opacity_scale)
        elif "iso" in preset:
            ramp = np.clip((values - 100.0) / 500.0, 0.0, 1.0)
            rgb = np.stack((0.75 + 0.24 * ramp, 0.65 + 0.28 * ramp, 0.50 + 0.42 * ramp), axis=-1)
            alpha = np.clip((values - 200.0) / 300.0, 0.0, 1.0) * (0.11 * opacity_scale)
        else:
            ramp = np.clip((values - minimum) / max(maximum - minimum, 1e-6), 0.0, 1.0)
            rgb = np.repeat(ramp[..., None], 3, axis=-1)
            alpha = ramp * (0.10 * opacity_scale)
        finite = np.isfinite(values)
        alpha = np.where(finite, alpha, 0.0).astype(np.float32, copy=False)
        rgb = np.where(finite[..., None], rgb, 0.0)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False), alpha

    def _projection_color(
        self,
        projection: np.ndarray,
        found: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        minimum, maximum = self._scalar_range
        ramp = np.clip((projection - minimum) / max(maximum - minimum, 1e-6), 0.0, 1.0)
        rgb = np.repeat(ramp[..., None], 3, axis=-1).astype(np.float32, copy=False)
        alpha = found.astype(np.float32)
        return rgb, alpha

    @staticmethod
    def _composite(
        destination_rgb: np.ndarray,
        destination_alpha: np.ndarray,
        source_rgb: np.ndarray,
        source_alpha: np.ndarray,
    ) -> None:
        alpha = np.clip(np.asarray(source_alpha, dtype=np.float32), 0.0, 1.0)
        remaining = 1.0 - destination_alpha
        weight = remaining * alpha
        destination_rgb += np.asarray(source_rgb, dtype=np.float32) * weight[..., None]
        destination_alpha += weight

    @staticmethod
    def _composite_premultiplied(
        destination_rgb: np.ndarray,
        destination_alpha: np.ndarray,
        source_rgb: np.ndarray,
        source_alpha: np.ndarray,
    ) -> None:
        """Composite an already-premultiplied source over a premultiplied target."""
        remaining = 1.0 - destination_alpha
        destination_rgb += np.asarray(source_rgb, dtype=np.float32) * remaining[..., None]
        destination_alpha += np.asarray(source_alpha, dtype=np.float32) * remaining

    @staticmethod
    def _background_frame(height: int, width: int) -> np.ndarray:
        frame = np.empty((height, width, 4), dtype=np.uint8)
        frame[..., :3] = np.asarray((16, 19, 24), dtype=np.uint8)
        frame[..., 3] = 255
        return frame

    @staticmethod
    def _image_from_rgba(rgba: np.ndarray) -> QImage:
        return QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            int(rgba.strides[0]),
            QImage.Format.Format_RGBA8888,
        ).copy()

    def render_current_image(self) -> QImage:
        """Render the latest viewport state to an owned, aspect-correct image."""
        if self._volume_data is None:
            raise RuntimeError("No volume is installed")
        dpr = max(1.0, float(self.devicePixelRatioF()))
        width, height = self._bounded_frame_size(
            round(max(1, self.width()) * dpr),
            round(max(1, self.height()) * dpr),
        )
        image = self._image_from_rgba(self.render_frame(width, height))
        self._last_frame = image
        self.update()
        return image

    def _render_for_widget(self) -> None:
        if not self.isVisible() or self._volume_data is None:
            return
        try:
            self.render_current_image()
        except Exception as exc:  # noqa: BLE001 -- report CPU renderer failures to the parent view.
            self.renderError.emit(f"CPU 3D rendering failed: {type(exc).__name__}: {exc}")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(16, 19, 24))
        if self._last_frame is not None and not self._last_frame.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(self.rect(), self._last_frame)
        else:
            painter.setPen(QColor(190, 200, 210))
            message = (
                "CPU software 3D renderer — waiting for volume"
                if self._volume_data is None
                else "Preparing CPU 3D preview…"
            )
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)
        painter.end()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.request_render()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.request_render()

    def mousePressEvent(self, event) -> None:
        self._pressed_button = event.button()
        self._last_mouse_position = event.position().toPoint()
        self._drag_distance = 0
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        position = event.position().toPoint()
        delta = position - self._last_mouse_position
        self._last_mouse_position = position
        if self._pressed_button == Qt.MouseButton.LeftButton:
            self._azimuth = (self._azimuth + float(delta.x()) * 0.65) % 360.0
            self._elevation = float(np.clip(self._elevation - delta.y() * 0.55, -89.0, 89.0))
            self._drag_distance += abs(delta.x()) + abs(delta.y())
            self.request_render()
        elif (
            self._pressed_button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton)
            and self._volume_data is not None
        ):
            dimensions = np.asarray(
                (self._volume_data.shape[2], self._volume_data.shape[1], self._volume_data.shape[0]),
                dtype=np.float64,
            )
            diagonal = float(np.linalg.norm(dimensions * np.asarray(self._spacing_xyz)))
            units_per_pixel = diagonal * 1.08 / max(1.0, self.height()) / self._zoom
            self._pan_x -= float(delta.x()) * units_per_pixel
            self._pan_y += float(delta.y()) * units_per_pixel
            self._drag_distance += abs(delta.x()) + abs(delta.y())
            self.request_render()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        button = event.button()
        if (
            button == Qt.MouseButton.LeftButton
            and self._drag_distance <= 4
            and self._segmentation_visible
            and self._segmentation_data is not None
        ):
            self._pick_segmentation(event.position().toPoint())
        self._pressed_button = Qt.MouseButton.NoButton
        event.accept()

    def wheelEvent(self, event) -> None:
        steps = float(event.angleDelta().y()) / 120.0
        if steps:
            self._zoom = float(np.clip(self._zoom * math.exp(steps * 0.12), 0.25, 8.0))
            self.request_render()
        event.accept()

    def _pick_segmentation(self, position: QPoint) -> None:
        state = self._last_ray_state
        if state is None or self._segmentation_data is None:
            return
        width = int(state["width"])
        height = int(state["height"])
        if self.width() <= 0 or self.height() <= 0:
            return
        x = int(np.clip(round(position.x() * width / self.width()), 0, width - 1))
        y = int(np.clip(round(position.y() * height / self.height()), 0, height - 1))
        camera = state["camera"]
        ray_enter = float(state["ray_enter"][y, x])
        ray_exit = float(state["ray_exit"][y, x])
        if not bool(state["ray_valid"][y, x]) or ray_exit < ray_enter:
            return
        origin = state["world_origins"][y, x]
        seg_origin = (origin - self._segmentation_origin) @ self._segmentation_inverse.T
        seg_direction = self._segmentation_inverse @ (-camera)
        dimensions = np.asarray(
            (self._segmentation_data.shape[2], self._segmentation_data.shape[1], self._segmentation_data.shape[0]),
            dtype=np.int64,
        )
        sample_count = int(state["sample_count"])
        for sample_index in range(sample_count):
            fraction = (sample_index + 0.5) / sample_count
            distance = ray_enter + (ray_exit - ray_enter) * fraction
            world_z = origin[2] - camera[2] * distance
            if not state["clip_low"] <= world_z <= state["clip_high"]:
                continue
            index = seg_origin + seg_direction * distance
            voxel = np.rint(index).astype(np.int64)
            if np.any(voxel < 0) or np.any(voxel >= dimensions):
                continue
            ix, iy, iz = (int(value) for value in voxel)
            label = int(self._segmentation_data[iz, iy, ix])
            if (
                label == 0
                or not self._segmentation_visible_lut[label]
                or not self._segmentation_boundary[iz, iy, ix]
            ):
                continue
            world = self._segmentation_origin + self._segmentation_affine @ voxel.astype(np.float64)
            self.pointPicked.emit(float(world[0]), float(world[1]), float(world[2]))
            return
