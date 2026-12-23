"""Numpy-based MPR (Multi-Planar Reconstruction) dialog.

Builds a voxel volume from the currently loaded series and shows
Axial / Coronal / Sagittal orthogonal views with independent sliders.
Includes basic spacing-aware aspect ratio and crosshair synchronization.

No VTK dependency.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QGridLayout,
    QWidget,
    QSizePolicy,
    QComboBox,
    QSpinBox,
    QMenu,
)

from ..dicom_loader import DicomImage, apply_window_level_array
from ..volume_preparation import PreparedVolume, prepare_series_volume


def _normalize_to_u8(
    volume_slice: np.ndarray,
    wc: float,
    ww: float,
    *,
    photometric: str = "MONOCHROME2",
    invert: bool = False,
    voi_lut_function: str = "LINEAR",
    dataset=None,
    use_voi_lut: bool = False,
) -> np.ndarray:
    """DICOM-consistent grayscale normalization shared with the native view."""
    return apply_window_level_array(
        volume_slice,
        wc,
        ww,
        photometric=photometric,
        invert=invert,
        voi_lut_function=voi_lut_function,
        dataset=dataset,
        use_voi_lut=use_voi_lut,
    )


def _np_to_qimage(arr_u8: np.ndarray) -> QImage:
    arr_u8 = np.ascontiguousarray(arr_u8)
    h, w = arr_u8.shape
    qimg = QImage(arr_u8.data, w, h, w, QImage.Format.Format_Grayscale8)
    return qimg.copy()


def _estimate_slice_spacing(images: list[DicomImage]) -> float | None:
    """Estimate slice spacing (mm) from ImagePositionPatient or SliceLocation."""
    # Try ImagePositionPatient difference
    positions = []
    for im in images:
        if getattr(im, "frame_index", 0) and im.slice_location is not None:
            # Multi-frame frames share a dataset-level IPP; their per-frame
            # slice_location is the only usable position.
            positions.append((0.0, 0.0, float(im.slice_location)))
            continue
        try:
            ipp = getattr(im.dataset, "ImagePositionPatient", None)
            if ipp and len(ipp) >= 3:
                positions.append((float(ipp[0]), float(ipp[1]), float(ipp[2])))
        except Exception:
            continue
    if len(positions) >= 2:
        # Use distance between first two sorted by Z (or overall)
        # positions are in original file order? we sorted images already
        diffs = []
        for i in range(1, len(positions)):
            a = positions[i - 1]
            b = positions[i]
            d = ((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2) ** 0.5
            if d > 1e-3:
                diffs.append(d)
        if diffs:
            # median
            diffs.sort()
            return diffs[len(diffs)//2]

    # Fallback: SliceLocation difference
    locs = []
    for im in images:
        if im.slice_location is not None:
            locs.append(float(im.slice_location))
    if len(locs) >= 2:
        diffs = [abs(locs[i] - locs[i-1]) for i in range(1, len(locs)) if abs(locs[i]-locs[i-1]) > 1e-3]
        if diffs:
            diffs.sort()
            return diffs[len(diffs)//2]

    # Fallback: SpacingBetweenSlices / SliceThickness
    for attr in ("SpacingBetweenSlices", "SliceThickness"):
        for im in images:
            try:
                v = getattr(im.dataset, attr, None)
                if v is not None:
                    val = float(v)
                    if val > 0:
                        return val
            except Exception:
                continue
    return None


class _SliceView(QWidget):
    """One MPR plane view with a slider and crosshair overlay."""

    crosshairPicked = Signal(int, int)  # x, y in source image coords
    doubleClicked = Signal()

    def __init__(self, title: str, color: QColor, parent=None):
        super().__init__(parent)
        self._color = color
        self._pixmap: Optional[QPixmap] = None
        self._crosshair_x: Optional[int] = None
        self._crosshair_y: Optional[int] = None
        self._image_size = (0, 0)  # (w,h) of source image
        self._display_rect = None  # (xoff,yoff,w,h) of pixmap inside label
        self._dragging = False
        # Manual width/height size factors (1.0 = fitted) for correcting the
        # displayed aspect ratio of derived views.
        self._size_w = 1.0
        self._size_h = 1.0
        self._context_menu_open = False
        self._context_menu_last_close = 0.0
        self._ctx_global_pos = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0,0,0,0)
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-weight: 600; color: #dfe2e8;")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.hint_label = QLabel("Double-click to maximize")
        self.hint_label.setStyleSheet("color: #7f8a96; font-size: 10px;")
        header.addWidget(self.hint_label)
        layout.addLayout(header)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(260, 260)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setStyleSheet("background: #000; border: 1px solid #3a3e46;")
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        layout.addWidget(self.image_label, 1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        layout.addWidget(self.slider)

        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #9aa3af; font-size: 11px;")
        layout.addWidget(self.info_label)

    def set_image(self, qimg: QImage, crosshair_x: Optional[int], crosshair_y: Optional[int], info: str = "") -> None:
        self._image_size = (qimg.width(), qimg.height())
        self._crosshair_x = crosshair_x
        self._crosshair_y = crosshair_y
        self._pixmap = QPixmap.fromImage(qimg)
        self.info_label.setText(info)
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self) -> None:
        if not self._pixmap or self._pixmap.isNull():
            self.image_label.clear()
            self._display_rect = None
            return

        target = self.image_label.size()
        base = self._pixmap.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        size_w = max(0.25, min(4.0, float(getattr(self, '_size_w', 1.0) or 1.0)))
        size_h = max(0.25, min(4.0, float(getattr(self, '_size_h', 1.0) or 1.0)))
        if abs(size_w - 1.0) > 1e-3 or abs(size_h - 1.0) > 1e-3:
            sw = max(1, int(round(base.width() * size_w)))
            sh = max(1, int(round(base.height() * size_h)))
            scaled = self._pixmap.scaled(sw, sh, Qt.AspectRatioMode.IgnoreAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
        else:
            scaled = base
        xoff = (self.image_label.width() - scaled.width()) // 2
        yoff = (self.image_label.height() - scaled.height()) // 2
        self._display_rect = (xoff, yoff, scaled.width(), scaled.height())

        # Draw crosshair on the scaled pixmap
        if self._crosshair_x is not None and self._crosshair_y is not None and self._image_size[0] > 0 and self._image_size[1] > 0:
            sx = scaled.width() / self._image_size[0]
            sy = scaled.height() / self._image_size[1]
            cx = int(self._crosshair_x * sx)
            cy = int(self._crosshair_y * sy)

            pm = QPixmap(scaled)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            pen = QPen(self._color)
            pen.setWidth(1)
            pen.setStyle(Qt.PenStyle.SolidLine)
            p.setPen(pen)
            p.drawLine(0, cy, pm.width(), cy)
            p.drawLine(cx, 0, cx, pm.height())
            p.end()
            scaled = pm

        self.image_label.setPixmap(scaled)

    # ---------- manual size / aspect adjustment ----------
    def set_view_size_scale(self, sx: float, sy: float) -> None:
        """Set manual width/height scale factors (1.0 = fitted) and repaint."""
        self._size_w = max(0.25, min(4.0, float(sx)))
        self._size_h = max(0.25, min(4.0, float(sy)))
        self._update_scaled()

    def reset_view_size(self) -> None:
        self.set_view_size_scale(1.0, 1.0)

    def _menu_adjust_size(self, _checked=False):
        from .view_size_popup import show_view_size_popup
        show_view_size_popup(self, getattr(self, '_ctx_global_pos', None))

    def _menu_reset_size(self, _checked=False):
        self.reset_view_size()

    def _show_context_menu(self, event=None):
        if getattr(self, '_context_menu_open', False):
            return
        import time
        now = time.monotonic()
        if now - float(getattr(self, '_context_menu_last_close', 0.0) or 0.0) < 0.25:
            return
        try:
            from PySide6.QtGui import QCursor
            gp = QCursor.pos()
        except Exception:
            gp = None
        self._ctx_global_pos = gp
        self._context_menu_open = True
        try:
            menu = QMenu(self)
            self._context_menu = menu
            a_size = menu.addAction("Adjust Size\u2026")
            a_size.setToolTip("Width / height sliders to correct the image size and aspect ratio")
            a_reset = menu.addAction("Reset Size (100%)")
            a_reset.setEnabled(abs(self._size_w - 1.0) > 1e-3 or abs(self._size_h - 1.0) > 1e-3)
            a_size.triggered.connect(self._menu_adjust_size)
            a_reset.triggered.connect(self._menu_reset_size)

            def _closed(*_args):
                self._context_menu_open = False
                try:
                    self._context_menu_last_close = time.monotonic()
                except Exception:
                    self._context_menu_last_close = 0.0

            menu.aboutToHide.connect(_closed)
            menu.popup(gp)
        except Exception:
            self._context_menu_open = False

    def eventFilter(self, obj, event):
        if obj is self.image_label:
            et = event.type()
            if et == event.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.doubleClicked.emit()
                return True
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.RightButton:
                self._show_context_menu(event)
                return True
            if et == event.Type.ContextMenu:
                return True
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._emit_pick(event)
                return True
            if et == event.Type.MouseMove and self._dragging:
                self._emit_pick(event)
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = False
                return True
        return super().eventFilter(obj, event)

    def _emit_pick(self, event) -> None:
        if not self._display_rect or not self._pixmap or self._image_size[0] <= 0 or self._image_size[1] <= 0:
            return
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        xoff, yoff, dw, dh = self._display_rect
        x = pos.x() - xoff
        y = pos.y() - yoff
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return
        ix = int(x * self._image_size[0] / max(1, dw))
        iy = int(y * self._image_size[1] / max(1, dh))
        ix = max(0, min(self._image_size[0] - 1, ix))
        iy = max(0, min(self._image_size[1] - 1, iy))
        self.crosshairPicked.emit(ix, iy)


class MPRDialog(QWidget):
    """Orthogonal MPR viewer for a series volume.

    Can be used as a standalone window or embedded as a widget.
    """

    def __init__(self, images: list[DicomImage], parent=None, standalone: bool = True):
        super().__init__(parent)
        if standalone:
            self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("MPR (Multi-Planar Reconstruction)")
        self.resize(1300, 860)

        self.images = list(images)
        self.volume: Optional[np.ndarray] = None
        self.geometry = None
        self._volume_images: list[DicomImage] = []
        self._wc = 40.0
        self._ww = 400.0
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0
        self._photometric = "MONOCHROME2"
        self._voi_lut_function = "LINEAR"
        self._display_dataset = None
        self._default_wc = 40.0
        self._default_ww = 400.0
        self._use_voi_lut = False
        self._volume_prepare_task = None
        self._volume_prepare_generation = 0
        self._mpr_refresh_task = None
        self._mpr_pending_request = None
        self._mpr_generation = 0
        self._closing = False
        self._mpr_debounce_timer = QTimer(self)
        self._mpr_debounce_timer.setSingleShot(True)
        self._mpr_debounce_timer.setInterval(25)
        self._mpr_debounce_timer.timeout.connect(self._start_pending_mpr_refresh)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        header = QLabel(
            "Orthogonal MPR reconstructed from the loaded series (numpy). "
            "Crosshairs are synchronized across planes. Aspect ratio is spacing-aware when DICOM spacing is available."
        )
        header.setWordWrap(True)
        header.setStyleSheet("color: #9aa3af; padding: 4px;")
        layout.addWidget(header)

        grid = QGridLayout()
        grid.setSpacing(8)
        layout.addLayout(grid, 1)
        self._grid = grid
        self._maximized_view = None

        self.axial = _SliceView("Axial (Z)", QColor(0, 200, 255))
        self.coronal = _SliceView("Coronal (Y)", QColor(255, 220, 80))
        self.sagittal = _SliceView("Sagittal (X)", QColor(120, 255, 140))

        grid.addWidget(self.axial, 0, 0)
        grid.addWidget(self.coronal, 0, 1)
        grid.addWidget(self.sagittal, 1, 0, 1, 2)

        self._view_positions = {
            self.axial: (0, 0, 1, 1),
            self.coronal: (0, 1, 1, 1),
            self.sagittal: (1, 0, 1, 2),
        }

        # W/L + projection controls
        wl_row = QHBoxLayout()
        wl_row.addWidget(QLabel("Window Center:"))
        self.wc_slider = QSlider(Qt.Orientation.Horizontal)
        self.wc_slider.setRange(-1024, 3000)
        self.wc_slider.setValue(40)
        wl_row.addWidget(self.wc_slider)
        self.wc_label = QLabel("40")
        self.wc_label.setMinimumWidth(50)
        wl_row.addWidget(self.wc_label)

        wl_row.addSpacing(16)
        wl_row.addWidget(QLabel("Window Width:"))
        self.ww_slider = QSlider(Qt.Orientation.Horizontal)
        self.ww_slider.setRange(1, 4000)
        self.ww_slider.setValue(400)
        wl_row.addWidget(self.ww_slider)
        self.ww_label = QLabel("400")
        self.ww_label.setMinimumWidth(50)
        wl_row.addWidget(self.ww_label)

        wl_row.addSpacing(16)
        wl_row.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["MPR", "MIP", "MinIP", "AIP/Mean"])
        wl_row.addWidget(self.mode_combo)

        wl_row.addSpacing(8)
        wl_row.addWidget(QLabel("Slab (slices):"))
        self.slab_spin = QSpinBox()
        self.slab_spin.setRange(1, 200)
        self.slab_spin.setValue(1)
        wl_row.addWidget(self.slab_spin)
        layout.addLayout(wl_row)

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9aa3af; padding: 4px;")
        layout.addWidget(self.status)

        self._wire()
        if self.images:
            self.status.setText("Preparing MPR volume in the background...")
            self.prepare_volume_async()
        else:
            self.status.setText("No input series is available for MPR.")

    def _build_volume(self) -> None:
        """Synchronous compatibility path for already-decoded inputs."""
        try:
            prepared = prepare_series_volume(
                self.images, decode_missing=False, min_slices=2
            )
        except Exception as exc:
            self.status.setText(f"MPR volume unavailable: {exc}")
            return
        self._install_prepared_volume(prepared)

    def prepare_volume_async(self):
        """Decode and stack DICOM slices without blocking the MPR dialog."""
        if self.volume is not None or self._volume_prepare_task is not None or self._closing:
            return self._volume_prepare_task
        from ..qt_tasks import run_background_task

        self._volume_prepare_generation += 1
        generation = self._volume_prepare_generation
        images = list(self.images)

        def work(progress=None):
            return prepare_series_volume(
                images, progress=progress, decode_missing=True, min_slices=2
            )

        def current() -> bool:
            return not self._closing and generation == self._volume_prepare_generation

        def ready(prepared):
            if not current():
                return
            self._volume_prepare_task = None
            self._install_prepared_volume(prepared)
            self._refresh_all()

        def failed(message):
            if current():
                self._volume_prepare_task = None
                self.status.setText(f"MPR volume preparation failed: {message}")

        def cancelled():
            if current():
                self._volume_prepare_task = None
                self.status.setText("MPR volume preparation cancelled.")

        self._volume_prepare_task = run_background_task(
            self,
            title="Prepare MPR Volume",
            label="Decoding slices and preparing orthogonal views...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(images)),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        return self._volume_prepare_task

    def _install_prepared_volume(self, prepared: PreparedVolume) -> None:
        self._volume_images = list(prepared.images)
        self.geometry = prepared.geometry
        self.volume = np.asarray(prepared.volume, dtype=np.float32)
        self._wc = float(getattr(prepared.images[len(prepared.images) // 2], "window_center", 40.0))
        self._ww = float(getattr(prepared.images[len(prepared.images) // 2], "window_width", 400.0))
        self._spacing_row = float(prepared.spacing_row)
        self._spacing_col = float(prepared.spacing_col)
        self._slice_spacing = float(prepared.spacing_slice)
        display_image = prepared.images[len(prepared.images) // 2]
        self._photometric = str(getattr(display_image, "photometric", "MONOCHROME2"))
        self._voi_lut_function = str(getattr(display_image, "voi_lut_function", "LINEAR"))
        self._display_dataset = getattr(display_image, "dataset", None)
        self._default_wc = self._wc
        self._default_ww = self._ww
        self._use_voi_lut = bool(getattr(self._display_dataset, "VOILUTSequence", None))

        self.wc_slider.blockSignals(True)
        self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(self._wc)))
        self.ww_slider.setValue(int(round(max(1, self._ww))))
        self.wc_slider.blockSignals(False)
        self.ww_slider.blockSignals(False)
        self.wc_label.setText(str(int(round(self._wc))))
        self.ww_label.setText(str(int(round(self._ww))))

        z, y, x = self.volume.shape
        self.status.setText(
            f"Volume: {z} slices x {y} rows x {x} cols  |  "
            f"px={self._spacing_row:.3f}x{self._spacing_col:.3f}mm  |  "
            f"k-step={self._slice_spacing:.3f}mm  |  "
            f"plane gap={self.geometry.slice_plane_spacing:.3f}mm  |  Spacing-aware MPR active."
        )
        for slider, count, value in (
            (self.axial.slider, z, z // 2),
            (self.coronal.slider, y, y // 2),
            (self.sagittal.slider, x, x // 2),
        ):
            slider.blockSignals(True)
            slider.setRange(0, max(0, count - 1))
            slider.setValue(value)
            slider.blockSignals(False)

    def _wire(self) -> None:
        self.axial.slider.valueChanged.connect(self._refresh_all)
        self.coronal.slider.valueChanged.connect(self._refresh_all)
        self.sagittal.slider.valueChanged.connect(self._refresh_all)
        self.wc_slider.valueChanged.connect(self._on_wl_changed)
        self.ww_slider.valueChanged.connect(self._on_wl_changed)
        self.mode_combo.currentTextChanged.connect(self._refresh_all)
        self.slab_spin.valueChanged.connect(self._refresh_all)

        self.axial.crosshairPicked.connect(self._on_axial_pick)
        self.coronal.crosshairPicked.connect(self._on_coronal_pick)
        self.sagittal.crosshairPicked.connect(self._on_sagittal_pick)
        self.axial.doubleClicked.connect(lambda: self._toggle_maximize(self.axial))
        self.coronal.doubleClicked.connect(lambda: self._toggle_maximize(self.coronal))
        self.sagittal.doubleClicked.connect(lambda: self._toggle_maximize(self.sagittal))


    def _toggle_maximize(self, view) -> None:
        if self._maximized_view is view:
            # restore
            self._maximized_view = None
            for v, (r, c, rs, cs) in self._view_positions.items():
                self._grid.removeWidget(v)
                self._grid.addWidget(v, r, c, rs, cs)
                v.setVisible(True)
                v.hint_label.setText("Double-click to maximize")
        else:
            self._maximized_view = view
            for v in self._view_positions:
                if v is view:
                    self._grid.removeWidget(v)
                    self._grid.addWidget(v, 0, 0, 2, 2)
                    v.setVisible(True)
                    v.hint_label.setText("Double-click to restore")
                else:
                    v.setVisible(False)
        self._refresh_all()

    def _view_point_to_volume(self, view, x: int, y: int, nx: int, ny: int) -> tuple[int, int]:
        """Convert a view click (in display-image pixels) to volume voxel indices.

        ``_SliceView`` reports pick coordinates in the coordinate system of the
        QImage it was given.  That image is spacing-stretched by ``_scale_image``
        before ``set_image``, so for anisotropic series a view pixel is not a
        voxel — the click must be rescaled by (volume dims / displayed dims).
        """
        try:
            iw, ih = getattr(view, "_image_size", (0, 0)) or (0, 0)
        except Exception:
            iw, ih = 0, 0
        sx = (nx / float(iw)) if iw else 1.0
        sy = (ny / float(ih)) if ih else 1.0
        vx = int(max(0, min(nx - 1, round(x * sx))))
        vy = int(max(0, min(ny - 1, round(y * sy))))
        return vx, vy

    def _on_axial_pick(self, x: int, y: int) -> None:
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        xi, yi = self._view_point_to_volume(self.axial, x, y, x_dim, y_dim)
        self.sagittal.slider.setValue(max(0, min(x_dim - 1, xi)))
        self.coronal.slider.setValue(max(0, min(y_dim - 1, yi)))

    def _on_coronal_pick(self, x: int, y: int) -> None:
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        # Coronal view: x = X, y = Z (display, flipped: top = superior = max z)
        xi, zi_display = self._view_point_to_volume(self.coronal, x, y, x_dim, z)
        zi = (z - 1 - zi_display)
        self.sagittal.slider.setValue(xi)
        self.axial.slider.setValue(zi)

    def _on_sagittal_pick(self, x: int, y: int) -> None:
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        # Sagittal view: x = Y, y = Z (display, flipped)
        yi, zi_display = self._view_point_to_volume(self.sagittal, x, y, y_dim, z)
        zi = (z - 1 - zi_display)
        self.coronal.slider.setValue(yi)
        self.axial.slider.setValue(zi)
    def _on_wl_changed(self) -> None:
        self._wc = float(self.wc_slider.value())
        self._ww = float(max(1, self.ww_slider.value()))
        self.wc_label.setText(str(int(self._wc)))
        self.ww_label.setText(str(int(self._ww)))
        self._use_voi_lut = bool(
            getattr(self._display_dataset, "VOILUTSequence", None)
            and abs(self._wc - self._default_wc) <= 0.5
            and abs(self._ww - self._default_ww) <= 0.5
        )
        self._refresh_all()

    def _refresh_all(self) -> None:
        """Schedule orthogonal plane projection on a coalesced worker task."""
        if self.volume is None or self._closing:
            return
        z, y, x = self.volume.shape
        if min(z, y, x) <= 0:
            return
        self._mpr_generation += 1
        self._mpr_pending_request = {
            "generation": self._mpr_generation,
            "volume": self.volume,
            "indices": (
                min(max(0, self.axial.slider.value()), z - 1),
                min(max(0, self.coronal.slider.value()), y - 1),
                min(max(0, self.sagittal.slider.value()), x - 1),
            ),
            "mode": self.mode_combo.currentText(),
            "slab": int(self.slab_spin.value()),
            "wc": float(self._wc),
            "ww": float(self._ww),
            "photometric": self._photometric,
            "voi_lut_function": self._voi_lut_function,
            "dataset": self._display_dataset,
            "use_voi_lut": bool(self._use_voi_lut),
            "invert": bool(self._invert) if hasattr(self, "_invert") else False,
            "spacing": (
                float(self._spacing_row), float(self._spacing_col),
                float(self._slice_spacing),
            ),
        }
        self._mpr_debounce_timer.start()

    def _start_pending_mpr_refresh(self) -> None:
        request = self._mpr_pending_request
        if request is None or self._closing:
            return
        if self._mpr_refresh_task is not None:
            try:
                self._mpr_refresh_task.cancel()
            except Exception:
                pass
            return

        from ..qt_tasks import run_background_task

        self._mpr_pending_request = None
        generation = request["generation"]
        volume = request["volume"]
        zi, yi, xi = request["indices"]
        mode = request["mode"]
        slab = request["slab"]
        wc = request["wc"]
        ww = request["ww"]
        photometric = request["photometric"]
        voi_lut_function = request["voi_lut_function"]
        dataset = request["dataset"]
        use_voi_lut = request["use_voi_lut"]
        invert = request["invert"]
        display = {
            "photometric": photometric,
            "voi_lut_function": voi_lut_function,
            "dataset": dataset,
            "use_voi_lut": use_voi_lut,
            "invert": invert,
        }
        spacing_row, spacing_col, slice_spacing = request["spacing"]
        scale_image = self._scale_image
        handle_ref = {}

        def clear_handle() -> None:
            handle = handle_ref.get("handle")
            if self._mpr_refresh_task is handle:
                self._mpr_refresh_task = None

        def current() -> bool:
            return not self._closing and generation == self._mpr_generation

        def work(progress=None):
            z, y, x = volume.shape
            half = max(0, slab // 2)

            def project(stack: np.ndarray) -> np.ndarray:
                if stack.shape[0] == 1 or mode == "MPR":
                    return stack[stack.shape[0] // 2]
                if mode == "MIP":
                    return np.max(stack, axis=0)
                if mode == "MinIP":
                    return np.min(stack, axis=0)
                return np.mean(stack, axis=0)

            z0, z1 = max(0, zi - half), min(z, zi + half + 1)
            axial = project(volume[z0:z1, :, :])
            y0, y1 = max(0, yi - half), min(y, yi + half + 1)
            coronal = project(np.transpose(volume[::-1, y0:y1, :], (1, 0, 2)))
            x0, x1 = max(0, xi - half), min(x, xi + half + 1)
            sagittal = project(np.transpose(volume[::-1, :, x0:x1], (2, 0, 1)))

            if progress:
                progress(1, 3, "Preparing axial MPR...")
            axial_img = scale_image(
                _np_to_qimage(_normalize_to_u8(axial, wc, ww, **display)),
                scale_x=spacing_col, scale_y=spacing_row,
            )
            if progress:
                progress(2, 3, "Preparing coronal MPR...")
            coronal_img = scale_image(
                _np_to_qimage(_normalize_to_u8(coronal, wc, ww, **display)),
                scale_x=spacing_col, scale_y=slice_spacing,
            )
            if progress:
                progress(3, 3, "Preparing sagittal MPR...")
            sagittal_img = scale_image(
                _np_to_qimage(_normalize_to_u8(sagittal, wc, ww, **display)),
                scale_x=spacing_row, scale_y=slice_spacing,
            )
            return {
                "images": (axial_img, coronal_img, sagittal_img),
                "shapes": (axial.shape, coronal.shape, sagittal.shape),
                "indices": (zi, yi, xi),
                "volume_shape": (z, y, x),
                "mode": mode,
                "slab": slab,
            }

        def ready(result):
            clear_handle()
            if current():
                try:
                    zi_result, yi_result, xi_result = result["indices"]
                    z_result, y_result, x_result = result["volume_shape"]
                    axial_shape, coronal_shape, sagittal_shape = result["shapes"]
                    axial_img, coronal_img, sagittal_img = result["images"]
                    mode_text = result["mode"]
                    slab_count = result["slab"]
                    self.axial.set_image(
                        axial_img,
                        int(round(xi_result * axial_img.width() / max(1, axial_shape[1]))),
                        int(round(yi_result * axial_img.height() / max(1, axial_shape[0]))),
                        f"Slice {zi_result + 1} / {z_result} | {mode_text} slab={slab_count}",
                    )
                    zi_display = z_result - 1 - zi_result
                    self.coronal.set_image(
                        coronal_img,
                        int(round(xi_result * coronal_img.width() / max(1, coronal_shape[1]))),
                        int(round(zi_display * coronal_img.height() / max(1, coronal_shape[0]))),
                        f"Row {yi_result + 1} / {y_result} | {mode_text} slab={slab_count}",
                    )
                    self.sagittal.set_image(
                        sagittal_img,
                        int(round(yi_result * sagittal_img.width() / max(1, sagittal_shape[1]))),
                        int(round(zi_display * sagittal_img.height() / max(1, sagittal_shape[0]))),
                        f"Col {xi_result + 1} / {x_result} | {mode_text} slab={slab_count}",
                    )
                except Exception as exc:
                    self.status.setText(f"MPR display update failed: {exc}")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        def failed(message):
            clear_handle()
            if current():
                self.status.setText(f"MPR refresh failed: {message}")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        def cancelled():
            clear_handle()
            if current() and self._mpr_pending_request is None:
                self.status.setText("MPR refresh cancelled; showing the previous view.")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        self._mpr_refresh_task = run_background_task(
            self,
            title="Refresh MPR Views",
            label="Preparing orthogonal multiplanar views...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=3,
            cancellable=True,
            modal=False,
            minimum_duration_ms=500,
        )
        handle_ref["handle"] = self._mpr_refresh_task

    def shutdown_background(self) -> None:
        """Cancel volume and MPR workers before the dialog closes."""
        if self._closing:
            return
        self._closing = True
        self._volume_prepare_generation += 1
        self._mpr_generation += 1
        self._mpr_pending_request = None
        self._mpr_debounce_timer.stop()
        from ..background import stop_thread
        for handle in (self._volume_prepare_task, self._mpr_refresh_task):
            if handle is not None:
                try:
                    handle.cancel()
                    stop_thread(handle.thread, timeout_ms=0)
                except Exception:
                    pass
        for handle in tuple(getattr(self, "_background_tasks", ()) or ()):
            try:
                handle.cancel()
                stop_thread(handle.thread, timeout_ms=0)
            except Exception:
                pass
        self._volume_prepare_task = None
        self._mpr_refresh_task = None

    def closeEvent(self, event) -> None:
        self.shutdown_background()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._maximized_view is not None:
            self._toggle_maximize(self._maximized_view)
            event.accept()
            return
        super().keyPressEvent(event)

    def _scale_image(self, img: QImage, scale_x: float, scale_y: float) -> QImage:
        """Scale image to respect physical spacing (aspect ratio correction)."""
        if scale_x <= 0 or scale_y <= 0:
            return img
        # Normalize so smallest is 1
        base = min(scale_x, scale_y)
        sx = scale_x / base
        sy = scale_y / base
        # Avoid extreme scaling
        sx = max(0.2, min(10.0, sx))
        sy = max(0.2, min(10.0, sy))
        new_w = max(1, int(round(img.width() * sx)))
        new_h = max(1, int(round(img.height() * sy)))
        if new_w == img.width() and new_h == img.height():
            return img
        return img.scaled(new_w, new_h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
