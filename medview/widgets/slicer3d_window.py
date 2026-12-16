"""Advanced 3D slicer window: Axial/Coronal/Sagittal MPR + VTK 3D volume."""
from __future__ import annotations

from .. import notifications


from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QPoint, Signal
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QGridLayout,
    QSizePolicy, QComboBox, QSpinBox, QPushButton, QSplitter, QFrame,
    QFileDialog, QMenu,
)

from ..dicom_loader import DicomImage
from .mpr_dialog import _normalize_to_u8, _np_to_qimage, _estimate_slice_spacing
from .volume_view import VolumeViewWidget
from .body_localizer import BodyLocalizerWidget
from ..localization import LocalizationStore
from ..mpr.volume_geometry import geometry_from_images


class _InteractiveSliceView(QWidget):
    """MPR plane view with mouse crosshair interaction."""

    crosshairPicked = Signal(int, int)  # x,y in source-image coords
    doubleClicked = Signal()

    def __init__(self, title: str, color: QColor, orientation: str, parent=None):
        super().__init__(parent)
        self._color = color
        self.orientation = orientation  # 'axial'|'coronal'|'sagittal'
        self._pixmap: Optional[QPixmap] = None
        self._crosshair_x: Optional[int] = None
        self._crosshair_y: Optional[int] = None
        self._image_size = (0, 0)
        self._display_rect = None  # QRect of pixmap inside label
        self._dragging = False
        # Manual width/height size factors (1.0 = fitted) for correcting the
        # displayed aspect ratio of derived views.
        self._size_w = 1.0
        self._size_h = 1.0
        self._context_menu_open = False
        self._context_menu_last_close = 0.0
        self._ctx_global_pos = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-weight: 700; color: #d7ecff; font-size: 12px;")
        top.addWidget(self.title_label)
        top.addStretch(1)
        self.pos_label = QLabel("")
        self.pos_label.setStyleSheet("color: #8fb6d8; font-size: 11px;")
        top.addWidget(self.pos_label)
        self.hint_label = QLabel("Double-click: maximize")
        self.hint_label.setStyleSheet("color: #6f8498; font-size: 10px; margin-left: 8px;")
        top.addWidget(self.hint_label)
        layout.addLayout(top)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 220)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setStyleSheet("background: #000; border: 1px solid #243445;")
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        layout.addWidget(self.image_label, 1)

        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        slider_row.addWidget(self.slider, 1)
        self.index_label = QLabel("")
        self.index_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        self.index_label.setMinimumWidth(90)
        slider_row.addWidget(self.index_label)
        layout.addLayout(slider_row)

        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #89a0b5; font-size: 11px;")
        layout.addWidget(self.info_label)

    def set_image(self, qimg: QImage, crosshair_x: Optional[int], crosshair_y: Optional[int], info: str = "", pos_text: str = "") -> None:
        self._image_size = (qimg.width(), qimg.height())
        self._crosshair_x = crosshair_x
        self._crosshair_y = crosshair_y
        self._pixmap = QPixmap.fromImage(qimg)
        self.info_label.setText(info)
        self.pos_label.setText(pos_text)
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self) -> None:
        if not self._pixmap or self._pixmap.isNull():
            self.image_label.clear()
            return
        target = self.image_label.size()
        base = self._pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        size_w = max(0.25, min(4.0, float(getattr(self, '_size_w', 1.0) or 1.0)))
        size_h = max(0.25, min(4.0, float(getattr(self, '_size_h', 1.0) or 1.0)))
        if abs(size_w - 1.0) > 1e-3 or abs(size_h - 1.0) > 1e-3:
            sw = max(1, int(round(base.width() * size_w)))
            sh = max(1, int(round(base.height() * size_h)))
            scaled = self._pixmap.scaled(sw, sh, Qt.AspectRatioMode.IgnoreAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
        else:
            scaled = base
        # compute display rect (pixmap is centered in label)
        xoff = (self.image_label.width() - scaled.width()) // 2
        yoff = (self.image_label.height() - scaled.height()) // 2
        self._display_rect = (xoff, yoff, scaled.width(), scaled.height())

        if self._crosshair_x is not None and self._crosshair_y is not None and self._image_size[0] > 0 and self._image_size[1] > 0:
            sx = scaled.width() / self._image_size[0]
            sy = scaled.height() / self._image_size[1]
            cx = int(self._crosshair_x * sx)
            cy = int(self._crosshair_y * sy)
            pm = QPixmap(scaled)
            p = QPainter(pm)
            pen = QPen(self._color)
            pen.setWidth(1)
            p.setPen(pen)
            p.drawLine(0, cy, pm.width(), cy)
            p.drawLine(cx, 0, cx, pm.height())
            # center dot
            p.setBrush(self._color)
            p.drawEllipse(QPoint(cx, cy), 2, 2)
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
                self._emit_pick(event.position().toPoint() if hasattr(event, 'position') else event.pos())
                return True
            if et == event.Type.MouseMove and self._dragging:
                self._emit_pick(event.position().toPoint() if hasattr(event, 'position') else event.pos())
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = False
                return True
        return super().eventFilter(obj, event)

    def _emit_pick(self, pos: QPoint) -> None:
        if not self._display_rect or not self._pixmap or self._image_size[0] <= 0 or self._image_size[1] <= 0:
            return
        xoff, yoff, dw, dh = self._display_rect
        # pos is in label coordinates
        x = pos.x() - xoff
        y = pos.y() - yoff
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return
        ix = int(x * self._image_size[0] / max(1, dw))
        iy = int(y * self._image_size[1] / max(1, dh))
        ix = max(0, min(self._image_size[0] - 1, ix))
        iy = max(0, min(self._image_size[1] - 1, iy))
        self.crosshairPicked.emit(ix, iy)


class Slicer3DWindow(QWidget):
    """Advanced 4-panel slicer: 3x MPR + 3D volume render."""

    def __init__(self, images: list[DicomImage], mask_volume: Optional[np.ndarray] = None, parent=None, standalone: bool = True):
        if standalone:
            super().__init__(parent, Qt.WindowType.Window)
        else:
            super().__init__(parent)
        self.setWindowTitle("Advanced 3D Slicer — MedView")
        if standalone:
            self.resize(1600, 950)
        self.images = images
        self.volume: Optional[np.ndarray] = None
        self.mask_volume = mask_volume
        self._wc = 40.0
        self._ww = 400.0
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0
        self._loading = False
        self.geometry = None
        self.localization = LocalizationStore()

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Header / toolbar
        header = QHBoxLayout()
        title = QLabel("Advanced 3D Slicer")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #e8f3ff;")
        header.addWidget(title)
        header.addSpacing(16)
        header.addWidget(QLabel("W/L:"))
        self.wc_slider = QSlider(Qt.Orientation.Horizontal); self.wc_slider.setRange(-1024, 3000); self.wc_slider.setFixedWidth(160)
        self.ww_slider = QSlider(Qt.Orientation.Horizontal); self.ww_slider.setRange(1, 4000); self.ww_slider.setFixedWidth(160)
        header.addWidget(QLabel("C")); header.addWidget(self.wc_slider)
        self.wc_label = QLabel("40"); self.wc_label.setFixedWidth(45); header.addWidget(self.wc_label)
        header.addWidget(QLabel("W")); header.addWidget(self.ww_slider)
        self.ww_label = QLabel("400"); self.ww_label.setFixedWidth(45); header.addWidget(self.ww_label)
        header.addSpacing(10)
        header.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox(); self.mode_combo.addItems(["MPR", "MIP", "MinIP", "AIP/Mean"])
        header.addWidget(self.mode_combo)
        header.addWidget(QLabel("Slab:"))
        self.slab_spin = QSpinBox(); self.slab_spin.setRange(1, 200); self.slab_spin.setValue(1)
        header.addWidget(self.slab_spin)
        header.addSpacing(10)
        self.btn_reset = QPushButton("Reset Crosshair")
        self.btn_reset.clicked.connect(self._reset_crosshair)
        header.addWidget(self.btn_reset)
        self.btn_export = QPushButton("Export Screenshot")
        self.btn_export.clicked.connect(self._export_screenshot)
        header.addWidget(self.btn_export)

        self.btn_add_landmark = QPushButton("Add Landmark")
        self.btn_add_landmark.clicked.connect(self._add_landmark_here)
        header.addWidget(self.btn_add_landmark)
        self.btn_export_landmarks = QPushButton("Export Landmarks")
        self.btn_export_landmarks.clicked.connect(self._export_landmarks)
        header.addWidget(self.btn_export_landmarks)

        self.coord_label = QLabel("Coord: -")
        self.coord_label.setStyleSheet("color:#9fd0ff; font-size:11px;")
        header.addWidget(self.coord_label)
        header.addStretch(1)
        root.addLayout(header)

        # Quick 3D reconstruction actions
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addWidget(QLabel("3D Reconstruction:"))
        self.btn_skull = QPushButton("Skull (Head CT)")
        self.btn_skull.clicked.connect(self._apply_skull_recon)
        actions.addWidget(self.btn_skull)
        self.btn_trunk_bone = QPushButton("Trunk Bone (Thorax/Abd/Pelvis)")
        self.btn_trunk_bone.clicked.connect(self._apply_trunk_bone)
        actions.addWidget(self.btn_trunk_bone)
        self.btn_body = QPushButton("Body Soft Tissue")
        self.btn_body.clicked.connect(self._apply_body_soft_tissue)
        actions.addWidget(self.btn_body)
        self.btn_lung = QPushButton("Lung View")
        self.btn_lung.clicked.connect(self._apply_lung_view)
        actions.addWidget(self.btn_lung)
        actions.addSpacing(10)
        actions.addWidget(QLabel("Camera:"))
        for label, view in [("Ant","anterior"),("Post","posterior"),("L","left"),("R","right"),("Sup","superior"),("Inf","inferior")]:
            b = QPushButton(label)
            b.setFixedWidth(44)
            b.clicked.connect(lambda _=False, v=view: self.volume_view.set_camera_view(v))
            actions.addWidget(b)
        actions.addStretch(1)
        root.addLayout(actions)

        # Main split: left MPR 2x2-ish, right 3D
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        mpr_container = QWidget()
        grid = QGridLayout(mpr_container)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        self.axial = _InteractiveSliceView("Axial (Z)", QColor(0, 220, 255), 'axial')
        self.coronal = _InteractiveSliceView("Coronal (Y)", QColor(255, 210, 80), 'coronal')
        self.sagittal = _InteractiveSliceView("Sagittal (X)", QColor(120, 255, 140), 'sagittal')
        grid.addWidget(self.axial, 0, 0)
        grid.addWidget(self.coronal, 0, 1)
        grid.addWidget(self.sagittal, 1, 0)
        # 3D panel in grid bottom-right
        self.volume_view = VolumeViewWidget()
        grid.addWidget(self.volume_view, 1, 1)
        splitter.addWidget(mpr_container)

        self._mpr_grid = grid
        self._mpr_container = mpr_container
        self._maximized_view = None
        self._view_positions = {
            self.axial: (0, 0, 1, 1),
            self.coronal: (0, 1, 1, 1),
            self.sagittal: (1, 0, 1, 1),
            self.volume_view: (1, 1, 1, 1),
        }

        # right side info panel
        side = QFrame()
        side.setMaximumWidth(280)
        side.setStyleSheet("QFrame { background: #151a20; border: 1px solid #263241; border-radius: 6px; } QLabel { border: none; }")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(10, 10, 10, 10)
        side_layout.setSpacing(8)
        side_title = QLabel("Volume Info")
        side_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8f3ff;")
        side_layout.addWidget(side_title)
        self.info_text = QLabel("No volume loaded.")
        self.info_text.setWordWrap(True)
        self.info_text.setStyleSheet("color: #b8c8d8; font-size: 11px;")
        side_layout.addWidget(self.info_text)

        side_layout.addSpacing(8)
        seg_title = QLabel("Segmentation Overlay")
        seg_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8f3ff;")
        side_layout.addWidget(seg_title)
        self.seg_info = QLabel("No segmentation mask loaded.\nUse Segmentation window to create one.")
        self.seg_info.setWordWrap(True)
        self.seg_info.setStyleSheet("color: #b8c8d8; font-size: 11px;")
        side_layout.addWidget(self.seg_info)
        btn_clear_mask = QPushButton("Clear Mask Overlay")
        btn_clear_mask.clicked.connect(self.clear_mask)
        side_layout.addWidget(btn_clear_mask)

        side_layout.addSpacing(8)
        loc_title = QLabel("Body Localizer (CT/MRI)")
        loc_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8f3ff;")
        side_layout.addWidget(loc_title)
        self.body_localizer = BodyLocalizerWidget()
        self.body_localizer.setMinimumHeight(260)
        side_layout.addWidget(self.body_localizer, 1)
        side_layout.addStretch(1)
        splitter.addWidget(side)
        splitter.setSizes([1250, 320])

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9fb3c8; padding: 4px;")
        root.addWidget(self.status)

        self._build_volume()
        self._wire()
        self._refresh_all()
        self._init_3d()

        self._theme = "light"
        self.apply_theme("light")

    def _apply_style(self) -> None:
        # Backward-compatible name.
        self.apply_theme(getattr(self, "_theme", "light"))

    def apply_theme(self, theme: str) -> None:
        """Apply dark/light theme. DICOM/3D image areas remain dark."""
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        dark = self._theme == "dark"
        if dark:
            self.setStyleSheet("""
                QWidget { background-color: #2f333b; color: #e4e8ee; font-size: 12px; }
                QLabel { background: transparent; color: #e4e8ee; }
                QSlider::groove:horizontal { height: 5px; background: #5e6875; border-radius: 2px; }
                QSlider::handle:horizontal { background: #f3f7fb; border: 2px solid #7fb2e8; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #272b32; color: #e6eaef; border: 1px solid #5f6978; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #3d4450; color: #e6eaef; border: 1px solid #6a7585; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #4a5260; border-color: #8ab7e6; }
                QSplitter::handle { background: #596373; }
                QGroupBox { border: 1px solid #5d6776; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #2b2f37; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #f5f7fa; }
                QTextEdit, QPlainTextEdit { background: #272b32; color: #e4e8ee; border: 1px solid #5f6978; }
                QScrollArea { background: #2f333b; border: none; }
            """)
            muted = "#c5ced8"; sub_c = "#e3e8ee"; hint = "#b7c2cf"; info_c = "#dbe2ea"; pos_c = "#d2deea"; coord_c = "#c5dbf5"
            panel_bg = "#2b2f37"; panel_border = "#596373"
        else:
            self.setStyleSheet("""
                QWidget { background-color: #f5f7fa; color: #1f2a33; font-size: 12px; }
                QLabel { background: transparent; color: #1f2a33; }
                QSlider::groove:horizontal { height: 5px; background: #c8d5e3; border-radius: 2px; }
                QSlider::handle:horizontal { background: #ffffff; border: 2px solid #4a90e2; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #f2f5f8; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #e6eef8; border-color: #4a90e2; }
                QSplitter::handle { background: #ccd7e3; }
                QGroupBox { border: 1px solid #ccd7e3; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #fbfcfe; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #243242; }
                QTextEdit, QPlainTextEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; }
                QScrollArea { background: #f5f7fa; border: none; }
            """)
            muted = "#5f6f82"; sub_c = "#243242"; hint = "#6b7c90"; info_c = "#44566b"; pos_c = "#4f6b86"; coord_c = "#2f5f8f"
            panel_bg = "#fbfcfe"; panel_border = "#ccd7e3"

        # Keep DICOM/volume viewports dark.
        for view in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None), getattr(self, 'volume_view', None)):
            if view is None:
                continue
            try:
                view.image_label.setStyleSheet("background: #000; border: 1px solid #3a3a3a;")
                if hasattr(view, 'title_label'):
                    view.title_label.setStyleSheet(f"font-weight: 700; color: {sub_c}; font-size: 12px; background: transparent;")
                if hasattr(view, 'pos_label'):
                    view.pos_label.setStyleSheet(f"color: {pos_c}; font-size: 11px; background: transparent;")
                if hasattr(view, 'hint_label'):
                    view.hint_label.setStyleSheet(f"color: {hint}; font-size: 10px; margin-left: 8px; background: transparent;")
                if hasattr(view, 'info_label'):
                    view.info_label.setStyleSheet(f"color: {muted}; font-size: 11px; background: transparent;")
                if hasattr(view, 'index_label'):
                    view.index_label.setStyleSheet(f"color: {muted}; font-size: 11px; background: transparent;")
            except Exception:
                pass

        # Side panel
        try:
            if hasattr(self, 'info_text'):
                self.info_text.setStyleSheet(f"color: {info_c}; font-size: 11px; background: transparent;")
            if hasattr(self, 'seg_info'):
                self.seg_info.setStyleSheet(f"color: {info_c}; font-size: 11px; background: transparent;")
            if hasattr(self, 'coord_label'):
                self.coord_label.setStyleSheet(f"color: {coord_c}; font-size: 11px; background: transparent;")
            if hasattr(self, 'status'):
                self.status.setStyleSheet(f"color: {muted}; padding: 4px; background: transparent;")
        except Exception:
            pass

        # Best-effort update for hardcoded label colors.
        dark_to_light = {
            '#e8f3ff': '#1f2a33',
            '#d7ecff': sub_c,
            '#9fb3c8': muted,
            '#8fb6d8': pos_c,
            '#89a0b5': muted,
            '#6f8498': hint,
            '#b8c8d8': info_c,
            '#9fd0ff': coord_c,
        }
        try:
            from PySide6.QtWidgets import QLabel as _QLabel, QFrame as _QFrame
            for lbl in self.findChildren(_QLabel):
                ss = lbl.styleSheet()
                if not ss or 'background: #000' in ss or 'background:#000' in ss:
                    continue
                new_ss = ss
                mapping = dark_to_light if not dark else {v: k for k, v in dark_to_light.items() if k != v}
                for old_c, new_c in mapping.items():
                    new_ss = new_ss.replace(old_c, new_c)
                if new_ss != ss:
                    lbl.setStyleSheet(new_ss)
            for frm in self.findChildren(_QFrame):
                ss = frm.styleSheet()
                if not ss:
                    continue
                if '#151a20' in ss or '#263241' in ss or panel_bg in ss or panel_border in ss:
                    # normalize side panel style
                    if 'background:' in ss or 'background-color:' in ss:
                        frm.setStyleSheet(f"QFrame {{ background: {panel_bg}; border: 1px solid {panel_border}; border-radius: 6px; }} QLabel {{ border: none; background: transparent; }}")
        except Exception:
            pass

    def _current_crosshair_zyx(self) -> tuple[int, int, int]:
        if self.volume is None:
            return (0, 0, 0)
        z = int(self.axial.slider.value())
        y = int(self.coronal.slider.value())
        x = int(self.sagittal.slider.value())
        return z, y, x

    def _update_coord_label(self):
        if not hasattr(self, 'coord_label') or self.volume is None:
            return
        z, y, x = self._current_crosshair_zyx()
        text = f"Voxel z={z} y={y} x={x}"
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                text += f" | Patient LPS (mm): {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}"
            except Exception:
                pass
        try:
            val = float(self.volume[z, y, x])
            text += f" | Value: {val:.1f}"
        except Exception:
            pass
        self.coord_label.setText(text)

    def _add_landmark_here(self):
        if self.volume is None:
            return
        z, y, x = self._current_crosshair_zyx()
        patient = [0.0, 0.0, 0.0]
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                patient = [float(p[0]), float(p[1]), float(p[2])]
            except Exception:
                pass
        name = f"Landmark {len(self.localization.landmarks) + 1}"
        lm = self.localization.add_landmark(name=name, patient_xyz=patient, voxel_zyx=[z, y, x], category="User")
        self.status.setText(f"Added {lm.landmark_id} at LPS ({patient[0]:.1f},{patient[1]:.1f},{patient[2]:.1f}) mm / voxel (z={z},y={y},x={x})")
        self._refresh_all()

    def _export_landmarks(self):
        if not self.localization.landmarks and not self.localization.lesions:
            notifications.information(self, "Export landmarks", "No landmarks to export.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export landmarks", "landmarks.json", "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        try:
            if path.lower().endswith('.csv') or 'CSV' in selected:
                self.localization.export_csv(path)
            else:
                self.localization.save_json(path)
            self.status.setText(f"Landmarks exported: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def _build_volume(self) -> None:
        imgs = [im for im in self.images if im.modality_pixels is not None and im.modality_pixels.ndim == 2]
        if not imgs:
            self.status.setText("No suitable images to build a volume.")
            return
        rows, cols = imgs[0].rows, imgs[0].cols
        filtered = [im for im in imgs if im.rows == rows and im.cols == cols]
        if len(filtered) < 2:
            self.status.setText("Need at least 2 slices with same dimensions for 3D slicing.")
            if filtered:
                self.volume = filtered[0].modality_pixels[np.newaxis, :, :]
            return
        def key(im: DicomImage):
            loc = im.slice_location if im.slice_location is not None else float("inf")
            inst = im.instance_number if im.instance_number is not None else 10**9
            # Multi-frame series: every frame of a file shares instance_number,
            # so frame_index is the tie-breaker that preserves frame order.
            fidx = int(getattr(im, "frame_index", 0) or 0)
            return (loc, inst, fidx)
        filtered.sort(key=key)
        self.volume = np.stack([im.modality_pixels for im in filtered], axis=0)
        mid = filtered[len(filtered)//2]
        self._wc = float(mid.window_center)
        self._ww = float(mid.window_width)
        sp = filtered[0].pixel_spacing
        self._spacing_row = float(sp[0]) if sp else 1.0
        self._spacing_col = float(sp[1]) if sp else 1.0
        sl = _estimate_slice_spacing(filtered)
        self._slice_spacing = float(sl) if sl and sl > 0 else 1.0

        self.wc_slider.blockSignals(True); self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(self._wc)))
        self.ww_slider.setValue(int(round(max(1, self._ww))))
        self.wc_slider.blockSignals(False); self.ww_slider.blockSignals(False)
        self.wc_label.setText(str(int(round(self._wc))))
        self.ww_label.setText(str(int(round(self._ww))))

        z, y, x = self.volume.shape
        self.axial.slider.setRange(0, z - 1); self.axial.slider.setValue(z // 2)
        self.coronal.slider.setRange(0, y - 1); self.coronal.slider.setValue(y // 2)
        self.sagittal.slider.setRange(0, x - 1); self.sagittal.slider.setValue(x // 2)

        try:
            self.geometry = geometry_from_images(filtered)
        except Exception:
            self.geometry = None

        modality = filtered[0].modality
        extra = ""
        if self.geometry is not None:
            extra = f"\nOrigin (LPS): {self.geometry.origin[0]:.1f}, {self.geometry.origin[1]:.1f}, {self.geometry.origin[2]:.1f} mm"
        self.info_text.setText(
            f"Modality: {modality}\n"
            f"Slices (Z): {z}\nRows (Y): {y}\nCols (X): {x}\n"
            f"Pixel spacing: {self._spacing_row:.3f} x {self._spacing_col:.3f} mm\n"
            f"Slice spacing: {self._slice_spacing:.3f} mm\n"
            f"Volume size: {x*self._spacing_col:.1f} x {y*self._spacing_row:.1f} x {z*self._slice_spacing:.1f} mm\n"
            f"Scalar range: {int(np.min(self.volume))} .. {int(np.max(self.volume))}" + extra
        )
        self.status.setText(f"Volume loaded: {z}x{y}x{x}. Spacing-aware MPR active. Drag crosshairs in any MPR view.")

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
        # Also allow double-click on 3D panel title area via event filter is complex; add a button behavior via mouseDoubleClickEvent override below

    def _toggle_maximize(self, view) -> None:
        if self._maximized_view is view:
            self._maximized_view = None
            for v, (r, c, rs, cs) in self._view_positions.items():
                self._mpr_grid.removeWidget(v)
                self._mpr_grid.addWidget(v, r, c, rs, cs)
                v.setVisible(True)
                if hasattr(v, 'hint_label'):
                    v.hint_label.setText("Double-click: maximize")
                if hasattr(v, 'btn_max'):
                    v.btn_max.setText("Maximize")
        else:
            self._maximized_view = view
            for v, _pos in self._view_positions.items():
                if v is view:
                    self._mpr_grid.removeWidget(v)
                    self._mpr_grid.addWidget(v, 0, 0, 2, 2)
                    v.setVisible(True)
                    if hasattr(v, 'hint_label'):
                        v.hint_label.setText("Double-click: restore")
                    if hasattr(v, 'btn_max'):
                        v.btn_max.setText("Restore")
                else:
                    v.setVisible(False)
        self._refresh_all()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._maximized_view is not None:
            self._toggle_maximize(self._maximized_view)
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event):
        # Double-click on 3D panel area toggles maximize (fallback)
        if self.volume_view.geometry().contains(self.volume_view.mapFrom(self, event.pos())):
            # don't conflict with VTK interactor; ignore
            pass
        super().mouseDoubleClickEvent(event)

    def _on_wl_changed(self) -> None:
        self._wc = float(self.wc_slider.value())
        self._ww = float(max(1, self.ww_slider.value()))
        self.wc_label.setText(str(int(self._wc)))
        self.ww_label.setText(str(int(self._ww)))
        self._refresh_all()

    def _view_point_to_volume(self, view, x: int, y: int, nx: int, ny: int) -> tuple[int, int]:
        """Convert a view click (display-image pixels) to volume voxel indices.

        The slice views display a spacing-stretched QImage (``_scale_image``),
        so display pixels are not voxels for anisotropic series.  Rescale by
        (volume dims / displayed image dims), matching the crosshair placement
        in ``_refresh_all``.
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
        # axial image coords: x=col(X), y=row(Y)
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        xi, yi = self._view_point_to_volume(self.axial, x, y, x_dim, y_dim)
        self.sagittal.slider.setValue(max(0, min(x_dim-1, xi)))
        self.coronal.slider.setValue(max(0, min(y_dim-1, yi)))

    def _on_coronal_pick(self, x: int, y: int) -> None:
        # coronal: x = X, y = Z_display (flipped)
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        xi, zi_display = self._view_point_to_volume(self.coronal, x, y, x_dim, z)
        zi = (z - 1 - zi_display)
        self.sagittal.slider.setValue(xi)
        self.axial.slider.setValue(zi)

    def _on_sagittal_pick(self, x: int, y: int) -> None:
        # sagittal: x = Y, y = Z_display (flipped)
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        yi, zi_display = self._view_point_to_volume(self.sagittal, x, y, y_dim, z)
        zi = (z - 1 - zi_display)
        self.coronal.slider.setValue(yi)
        self.axial.slider.setValue(zi)

    def _reset_crosshair(self) -> None:
        if self.volume is None: return
        z,y,x = self.volume.shape
        self.axial.slider.setValue(z//2)
        self.coronal.slider.setValue(y//2)
        self.sagittal.slider.setValue(x//2)

    def _refresh_all(self) -> None:
        if self.volume is None:
            return
        z, y, x = self.volume.shape
        zi = min(max(0, self.axial.slider.value()), z - 1)
        yi = min(max(0, self.coronal.slider.value()), y - 1)
        xi = min(max(0, self.sagittal.slider.value()), x - 1)
        try:
            self._update_coord_label()
        except Exception:
            pass
        # Update body localizer with current slice level
        try:
            if hasattr(self, 'body_localizer') and self.images:
                mid = self.images[min(len(self.images)-1, zi)]
                desc_text = " ".join([
                    getattr(mid, 'series_description', '') or '',
                    getattr(mid, 'study_description', '') or '',
                    str(getattr(getattr(mid, 'dataset', None), 'ProtocolName', '') or ''),
                ]).strip()
                body_part = getattr(mid, 'body_part_examined', '') or str(getattr(getattr(mid, 'dataset', None), 'BodyPartExamined', '') or '')
                z_positions = None
                if len(self.images) > 1:
                    z_positions = []
                    for im in self.images:
                        zv = None
                        if getattr(im, 'frame_index', 0):
                            # Multi-frame: the dataset IPP is shared, use the
                            # per-frame position instead.
                            zv = im.slice_location
                        else:
                            try:
                                ipp = getattr(im.dataset, 'ImagePositionPatient', None)
                                if ipp is not None and len(ipp) >= 3:
                                    zv = float(ipp[2])
                            except Exception:
                                zv = None
                            if zv is None and im.slice_location is not None:
                                zv = float(im.slice_location)
                        if zv is None:
                            zv = 0.0
                        z_positions.append(float(zv))
                self.body_localizer.set_scan(
                    body_part=body_part,
                    description=desc_text,
                    modality=getattr(mid, 'modality', '') or '',
                    slice_index=zi,
                    slice_count=z,
                    z_positions=z_positions,
                )
        except Exception:
            pass

        mode = self.mode_combo.currentText()
        slab = int(self.slab_spin.value())
        half = max(0, slab // 2)

        def project(arr2d_stack: np.ndarray) -> np.ndarray:
            if arr2d_stack.shape[0] == 1 or mode == "MPR":
                return arr2d_stack[arr2d_stack.shape[0] // 2]
            if mode == "MIP":
                return np.max(arr2d_stack, axis=0)
            if mode == "MinIP":
                return np.min(arr2d_stack, axis=0)
            return np.mean(arr2d_stack, axis=0)

        z0 = max(0, zi - half); z1 = min(z, zi + half + 1)
        axial = project(self.volume[z0:z1, :, :])
        y0 = max(0, yi - half); y1 = min(y, yi + half + 1)
        coronal = project(np.transpose(self.volume[::-1, y0:y1, :], (1, 0, 2)))
        x0 = max(0, xi - half); x1 = min(x, xi + half + 1)
        sagittal = project(np.transpose(self.volume[::-1, :, x0:x1], (2, 0, 1)))

        axial_img = self._scale_image(_np_to_qimage(_normalize_to_u8(axial, self._wc, self._ww)), self._spacing_col, self._spacing_row)
        axial_cx = int(round(xi * (axial_img.width() / max(1, axial.shape[1]))))
        axial_cy = int(round(yi * (axial_img.height() / max(1, axial.shape[0]))))
        self.axial.set_image(axial_img, axial_cx, axial_cy, f"Slice {zi + 1}/{z}  {mode} slab={slab}", f"Z={zi+1}")
        self.axial.index_label.setText(f"{zi+1} / {z}")

        coronal_img = self._scale_image(_np_to_qimage(_normalize_to_u8(coronal, self._wc, self._ww)), self._spacing_col, self._slice_spacing)
        cor_cx = int(round(xi * (coronal_img.width() / max(1, coronal.shape[1]))))
        zi_display = (z - 1 - zi)
        cor_cy = int(round(zi_display * (coronal_img.height() / max(1, coronal.shape[0]))))
        self.coronal.set_image(coronal_img, cor_cx, cor_cy, f"Row {yi + 1}/{y}  {mode} slab={slab}", f"Y={yi+1}")
        self.coronal.index_label.setText(f"{yi+1} / {y}")

        sagittal_img = self._scale_image(_np_to_qimage(_normalize_to_u8(sagittal, self._wc, self._ww)), self._spacing_row, self._slice_spacing)
        sag_cx = int(round(yi * (sagittal_img.width() / max(1, sagittal.shape[1]))))
        sag_cy = int(round(zi_display * (sagittal_img.height() / max(1, sagittal.shape[0]))))
        self.sagittal.set_image(sagittal_img, sag_cx, sag_cy, f"Col {xi + 1}/{x}  {mode} slab={slab}", f"X={xi+1}")
        self.sagittal.index_label.setText(f"{xi+1} / {x}")

    def _scale_image(self, img: QImage, scale_x: float, scale_y: float) -> QImage:
        if scale_x <= 0 or scale_y <= 0:
            return img
        base = min(scale_x, scale_y)
        sx = max(0.2, min(10.0, scale_x / base))
        sy = max(0.2, min(10.0, scale_y / base))
        new_w = max(1, int(round(img.width() * sx)))
        new_h = max(1, int(round(img.height() * sy)))
        if new_w == img.width() and new_h == img.height():
            return img
        return img.scaled(new_w, new_h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)

    def _init_3d(self) -> None:
        if self.volume is None:
            return
        spacing = (self._spacing_col, self._spacing_row, self._slice_spacing)
        self.volume_view.set_volume(self.volume, spacing_xyz=spacing)
        if self.mask_volume is not None:
            self.set_mask(self.mask_volume)

    def set_mask(self, mask_volume: np.ndarray) -> None:
        self.mask_volume = mask_volume
        spacing = (self._spacing_col, self._spacing_row, self._slice_spacing)
        if self.volume is not None:
            self.volume_view.set_mask_surface(mask_volume, spacing_xyz=spacing, color=(0.25, 0.55, 1.0), opacity=0.35)
            voxels = int(np.count_nonzero(mask_volume))
            # approximate volume
            vol_mm3 = voxels * self._spacing_col * self._spacing_row * self._slice_spacing
            self.seg_info.setText(f"Mask loaded.\nVoxels: {voxels}\nApprox volume: {vol_mm3/1000.0:.2f} cm³ ({vol_mm3:.0f} mm³)")

    def clear_mask(self) -> None:
        self.mask_volume = None
        self.volume_view.clear_mask_surface()
        self.seg_info.setText("No segmentation mask loaded.\nUse Segmentation window to create one.")

    def _apply_skull_recon(self) -> None:
        # Skull/head CT reconstruction: bone volume + isosurface
        try:
            self.volume_view.apply_skull_reconstruction()
            self.status.setText("Skull reconstruction applied (Head CT): bone preset + 250 HU surface. Use clip/camera controls to inspect.")
        except Exception as e:
            self.status.setText(f"Skull reconstruction failed: {e}")

    def _apply_trunk_bone(self) -> None:
        try:
            self.volume_view.apply_trunk_bone_view()
            self.status.setText("Trunk bone 3D view applied (thorax/abdomen/pelvis): bone preset + 250 HU surface.")
        except Exception as e:
            self.status.setText(f"Trunk bone view failed: {e}")

    def _apply_body_soft_tissue(self) -> None:
        try:
            idx = self.volume_view.preset_combo.findText("CT Abdomen Soft Tissue")
            if idx >= 0:
                self.volume_view.preset_combo.setCurrentIndex(idx)
            self.volume_view.clear_surface()
            self.volume_view.chk_surface.setChecked(False)
            self.volume_view.set_camera_view('anterior')
            self.status.setText("Body/soft tissue 3D view applied.")
        except Exception as e:
            self.status.setText(f"Body view failed: {e}")

    def _apply_lung_view(self) -> None:
        try:
            idx = self.volume_view.preset_combo.findText("CT Lung")
            if idx >= 0:
                self.volume_view.preset_combo.setCurrentIndex(idx)
            self.volume_view.clear_surface()
            self.volume_view.chk_surface.setChecked(False)
            self.volume_view.set_camera_view('anterior')
            self.status.setText("Lung 3D view applied.")
        except Exception as e:
            self.status.setText(f"Lung view failed: {e}")

    def _export_screenshot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export 3D Screenshot", "slicer3d.png", "PNG Image (*.png)")
        if not path:
            return
        ok = self.volume_view.capture_screenshot(path)
        if ok:
            self.status.setText(f"Saved 3D screenshot: {path}")
        else:
            # fallback: grab widget
            pm = self.grab()
            if pm.save(path):
                self.status.setText(f"Saved window screenshot: {path}")
            else:
                notifications.warning(self, "Export failed", "Could not save screenshot.")
