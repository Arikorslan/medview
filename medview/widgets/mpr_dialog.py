"""Numpy-based MPR (Multi-Planar Reconstruction) dialog.

Builds a 3D volume from the currently loaded series and shows
Axial / Coronal / Sagittal orthogonal views with independent sliders.
Includes basic spacing-aware aspect ratio and crosshair synchronization.

No VTK dependency.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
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

from ..dicom_loader import DicomImage


def _normalize_to_u8(volume_slice: np.ndarray, wc: float, ww: float) -> np.ndarray:
    ww = max(1.0, float(ww))
    wc = float(wc)
    lo = wc - ww / 2.0
    hi = wc + ww / 2.0
    out = np.clip(volume_slice, lo, hi)
    out = (out - lo) / (hi - lo) * 255.0
    return np.ascontiguousarray(out.astype(np.uint8))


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

        self.images = images
        self.volume: Optional[np.ndarray] = None
        self._wc = 40.0
        self._ww = 400.0
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0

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

        self._build_volume()
        self._wire()
        self._refresh_all()

    def _build_volume(self) -> None:
        imgs = [im for im in self.images if im.modality_pixels is not None and im.modality_pixels.ndim == 2]
        if not imgs:
            self.status.setText("No suitable images to build a volume.")
            return

        # Ensure consistent shape
        rows, cols = imgs[0].rows, imgs[0].cols
        filtered = [im for im in imgs if im.rows == rows and im.cols == cols]
        if len(filtered) < 2:
            self.status.setText("Need at least 2 slices with the same dimensions for MPR.")
            if filtered:
                self.volume = filtered[0].modality_pixels[np.newaxis, :, :]
            return

        # Sort by slice location / instance number
        def key(im: DicomImage):
            loc = im.slice_location if im.slice_location is not None else float("inf")
            inst = im.instance_number if im.instance_number is not None else 10**9
            # Multi-frame files share InstanceNumber across frames; frame_index
            # preserves the native frame order as the tiebreaker.
            return (loc, inst, int(getattr(im, "frame_index", 0) or 0))

        filtered.sort(key=key)
        self.volume = np.stack([im.modality_pixels for im in filtered], axis=0)  # (Z, Y, X)
        self._wc = float(filtered[len(filtered) // 2].window_center)
        self._ww = float(filtered[len(filtered) // 2].window_width)

        # Spacing
        sp = filtered[0].pixel_spacing
        self._spacing_row = float(sp[0]) if sp else 1.0
        self._spacing_col = float(sp[1]) if sp else 1.0
        sl = _estimate_slice_spacing(filtered)
        self._slice_spacing = float(sl) if sl and sl > 0 else 1.0

        self.wc_slider.blockSignals(True)
        self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(self._wc)))
        self.ww_slider.setValue(int(round(max(1, self._ww))))
        self.wc_slider.blockSignals(False)
        self.ww_slider.blockSignals(False)
        self.wc_label.setText(str(int(round(self._wc))))
        self.ww_label.setText(str(int(round(self._ww))))

        z, y, x = self.volume.shape
        sp_text = f"px={self._spacing_row:.3f}x{self._spacing_col:.3f}mm"
        sl_text = f"slice={self._slice_spacing:.3f}mm"
        self.status.setText(
            f"Volume: {z} slices x {y} rows x {x} cols  |  {sp_text}  |  {sl_text}  |  "
            f"Spacing-aware aspect ratio enabled (basic orthogonal MPR)."
        )

        # Configure sliders
        self.axial.slider.setRange(0, z - 1)
        self.axial.slider.setValue(z // 2)
        self.coronal.slider.setRange(0, y - 1)
        self.coronal.slider.setValue(y // 2)
        self.sagittal.slider.setRange(0, x - 1)
        self.sagittal.slider.setValue(x // 2)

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
        self._refresh_all()

    def _refresh_all(self) -> None:
        if self.volume is None:
            return
        z, y, x = self.volume.shape

        zi = min(max(0, self.axial.slider.value()), z - 1)
        yi = min(max(0, self.coronal.slider.value()), y - 1)
        xi = min(max(0, self.sagittal.slider.value()), x - 1)

        mode = self.mode_combo.currentText() if hasattr(self, "mode_combo") else "MPR"
        slab = int(self.slab_spin.value()) if hasattr(self, "slab_spin") else 1
        half = max(0, slab // 2)

        def project(arr2d_stack: np.ndarray) -> np.ndarray:
            # arr2d_stack shape: (N, H, W)
            if arr2d_stack.shape[0] == 1 or mode == "MPR":
                return arr2d_stack[arr2d_stack.shape[0] // 2]
            if mode == "MIP":
                return np.max(arr2d_stack, axis=0)
            if mode == "MinIP":
                return np.min(arr2d_stack, axis=0)
            # AIP/Mean
            return np.mean(arr2d_stack, axis=0)

        # Axial: stack along Z
        z0 = max(0, zi - half)
        z1 = min(z, zi + half + 1)
        axial = project(self.volume[z0:z1, :, :])      # (Y, X)

        # Coronal: stack along Y (flip Z so superior is at top)
        y0 = max(0, yi - half)
        y1 = min(y, yi + half + 1)
        coronal = project(np.transpose(self.volume[::-1, y0:y1, :], (1, 0, 2)))    # (slabY, Z, X) -> (Z,X)

        # Sagittal: stack along X (flip Z so superior is at top)
        x0 = max(0, xi - half)
        x1 = min(x, xi + half + 1)
        sagittal = project(np.transpose(self.volume[::-1, :, x0:x1], (2, 0, 1)))   # (slabX, Z, Y) -> (Z,Y)

        # Axial: x horizontal, y vertical. Crosshair at (xi, yi)
        axial_img = _np_to_qimage(_normalize_to_u8(axial, self._wc, self._ww))
        axial_img = self._scale_image(axial_img, scale_x=self._spacing_col, scale_y=self._spacing_row)
        axial_cx = int(round(xi * (axial_img.width() / max(1, axial.shape[1]))))
        axial_cy = int(round(yi * (axial_img.height() / max(1, axial.shape[0]))))
        self.axial.set_image(axial_img, axial_cx, axial_cy, f"Slice {zi + 1} / {z} | {mode} slab={slab}")

        # Coronal: x horizontal (X), y vertical (Z, flipped so superior at top). Crosshair at (xi, zi_flipped)
        coronal_img = _np_to_qimage(_normalize_to_u8(coronal, self._wc, self._ww))
        coronal_img = self._scale_image(coronal_img, scale_x=self._spacing_col, scale_y=self._slice_spacing)
        cor_cx = int(round(xi * (coronal_img.width() / max(1, coronal.shape[1]))))
        zi_display = (z - 1 - zi)
        cor_cy = int(round(zi_display * (coronal_img.height() / max(1, coronal.shape[0]))))
        self.coronal.set_image(coronal_img, cor_cx, cor_cy, f"Row {yi + 1} / {y} | {mode} slab={slab}")

        # Sagittal: x horizontal (Y), y vertical (Z, flipped so superior at top). Crosshair at (yi, zi_flipped)
        sagittal_img = _np_to_qimage(_normalize_to_u8(sagittal, self._wc, self._ww))
        sagittal_img = self._scale_image(sagittal_img, scale_x=self._spacing_row, scale_y=self._slice_spacing)
        sag_cx = int(round(yi * (sagittal_img.width() / max(1, sagittal.shape[1]))))
        sag_cy = int(round(zi_display * (sagittal_img.height() / max(1, sagittal.shape[0]))))
        self.sagittal.set_image(sagittal_img, sag_cx, sag_cy, f"Col {xi + 1} / {x} | {mode} slab={slab}")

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
