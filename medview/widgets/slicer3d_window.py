"""Advanced 3D slicer window: three MPR planes and a hybrid 3D volume view."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QScrollArea,
    QStyle,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import notifications
from ..dicom_loader import DicomImage
from ..localization import LocalizationStore
from ..segmentation.organ_reconstruction import (
    OrganDisplayOptions,
    OrganMaskData,
    format_organ_report,
    grid_from_volume_geometry,
    load_organ_nifti,
    prepare_organ_mask,
)
from ..volume_preparation import PreparedVolume, prepare_series_volume
from .body_localizer import BodyLocalizerWidget
from .mpr_dialog import _normalize_to_u8, _np_to_qimage
from .volume_view import VolumeViewWidget, _scrollable_controls

_ORGAN_DEFAULT_COLORS = (
    "#d48169", "#4f9a8d", "#ad80bd", "#d1a448", "#688bc5", "#79a65c",
)


def _compose_mask_overlay(
    gray: np.ndarray,
    mask: np.ndarray | None,
    color_rgb: tuple[int, int, int],
    opacity: float,
) -> QImage:
    """Blend one selected binary mask into a grayscale plane as an owned QImage."""
    base = np.asarray(gray, dtype=np.uint8)
    if base.ndim != 2:
        raise ValueError("Expected a 2D grayscale plane")
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if mask is None or alpha <= 0:
        return _np_to_qimage(base)
    selected = np.asarray(mask) > 0
    if selected.shape != base.shape:
        raise ValueError("Mask plane shape does not match the MPR image plane")
    rgb = np.repeat(base[..., None], 3, axis=2)
    if np.any(selected):
        color = np.asarray(color_rgb, dtype=np.float32).reshape(1, 3)
        blended = (
            rgb[selected].astype(np.float32) * (1.0 - alpha)
            + color * alpha
        )
        rgb[selected] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    rgba = np.empty((*base.shape, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    height, width = base.shape
    return QImage(
        rgba.data, width, height, int(rgba.strides[0]),
        QImage.Format.Format_RGBA8888,
    ).copy()


def _color_to_rgb(color, default=(50, 150, 255)) -> tuple[int, int, int]:
    """Normalize QColor, hex, or numeric RGB input to byte-range RGB."""
    if isinstance(color, QColor):
        parsed = color
    elif isinstance(color, str):
        parsed = QColor(color)
    else:
        parsed = QColor()
    if parsed.isValid():
        red, green, blue, _alpha = parsed.getRgb()
        return int(red), int(green), int(blue)
    try:
        values = np.asarray(color, dtype=np.float64).reshape(-1)[:3]
        if values.size != 3 or not np.all(np.isfinite(values)):
            raise ValueError
        if float(np.max(np.abs(values))) <= 1.0:
            values = values * 255.0
        return tuple(int(np.clip(round(float(v)), 0, 255)) for v in values)
    except Exception:
        return tuple(int(v) for v in default)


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
        self.image_label.setMinimumSize(100, 100)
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

    def showEvent(self, event):
        super().showEvent(event)
        if self._standalone_window and not self._screen_fit_done:
            self._screen_fit_done = True
            QTimer.singleShot(0, self._fit_initial_screen)

    def _fit_initial_screen(self):
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None or self._closing:
            return
        bounds = screen.availableGeometry()
        width = max(1, int(bounds.width() * 0.94))
        height = max(1, int(bounds.height() * 0.92))
        self.resize(width, height)
        self.move(bounds.x() + (bounds.width() - self.width()) // 2,
                  bounds.y() + (bounds.height() - self.height()) // 2)

    def __init__(
        self,
        images: list[DicomImage],
        mask_volume: Optional[np.ndarray] = None,
        parent=None,
        standalone: bool = True,
        *,
        prepared_volume: PreparedVolume | None = None,
        mask_name: str = "Selected segment",
        mask_color="#3296ff",
        mask_opacity: float = 0.35,
        mask_visible: bool = True,
        active_mask_visible: bool | None = None,
        segment_label_volume: np.ndarray | None = None,
        segment_styles: list[dict] | None = None,
    ):
        if standalone:
            super().__init__(parent, Qt.WindowType.Window)
        else:
            super().__init__(parent)
        self.setWindowTitle("Advanced 3D Slicer — MedView")
        self._standalone_window = standalone
        self._screen_fit_done = False
        self.images = images
        self.volume: Optional[np.ndarray] = None
        self.mask_volume = mask_volume
        self._mask_name = str(mask_name or "Selected segment")
        self._mask_color_rgb = _color_to_rgb(mask_color)
        self._mask_opacity = float(np.clip(mask_opacity, 0.0, 1.0))
        self._mask_visible = bool(mask_visible)
        self._active_mask_visible = bool(
            mask_visible if active_mask_visible is None else active_mask_visible
        )
        self.segment_label_volume = segment_label_volume
        self._segment_styles = [dict(style) for style in (segment_styles or ())]
        self._multi_segment_mode = segment_label_volume is not None
        self._wc = 40.0
        self._ww = 400.0
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0
        self._loading = False
        self.geometry = None
        self.localization = LocalizationStore()
        self._prepared_min_max = None
        self._volume_prepare_task = None
        self._volume_prepare_generation = 0
        self._mpr_refresh_task = None
        self._mpr_pending_request = None
        self._mpr_generation = 0
        self._mpr_debounce_timer = QTimer(self)
        self._mpr_debounce_timer.setSingleShot(True)
        self._mpr_debounce_timer.setInterval(25)
        self._mpr_debounce_timer.timeout.connect(self._start_pending_mpr_refresh)
        self._volume_images: list[DicomImage] = []
        self._localizer_z_positions: list[float] | None = None
        self._closing = False
        self._organ_data: dict[str, OrganMaskData] = {}
        self._organ_specs: dict[str, dict] = {}
        self._organ_load_task = None
        self._organ_load_generation = 0
        self._syncing_organ_list = False
        self._threejs_window = None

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
        self.wc_slider = QSlider(Qt.Orientation.Horizontal)
        self.wc_slider.setRange(-1024, 3000)
        self.wc_slider.setFixedWidth(160)
        self.ww_slider = QSlider(Qt.Orientation.Horizontal)
        self.ww_slider.setRange(1, 4000)
        self.ww_slider.setFixedWidth(160)
        header.addWidget(QLabel("C"))
        header.addWidget(self.wc_slider)
        self.wc_label = QLabel("40")
        self.wc_label.setFixedWidth(45)
        header.addWidget(self.wc_label)
        header.addWidget(QLabel("W"))
        header.addWidget(self.ww_slider)
        self.ww_label = QLabel("400")
        self.ww_label.setFixedWidth(45)
        header.addWidget(self.ww_label)
        header.addSpacing(10)
        header.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["MPR", "MIP", "MinIP", "AIP/Mean"])
        header.addWidget(self.mode_combo)
        header.addWidget(QLabel("Slab:"))
        self.slab_spin = QSpinBox()
        self.slab_spin.setRange(1, 200)
        self.slab_spin.setValue(1)
        header.addWidget(self.slab_spin)
        header.addSpacing(10)
        self.btn_reset = QPushButton("Reset Crosshair")
        self.btn_reset.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self.btn_reset.clicked.connect(self._reset_crosshair)
        header.addWidget(self.btn_reset)
        self.btn_export = QPushButton("Export Screenshot")
        self.btn_export.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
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
        root.addWidget(_scrollable_controls(header, self))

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
        self.btn_load_organs = QPushButton("Load Organ NIfTIs…")
        self.btn_load_organs.setToolTip(
            "Load individual binary organ NIfTIs, validate their LPS physical geometry, "
            "and display each as an independent 3D surface."
        )
        self.btn_load_organs.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self.btn_load_organs.clicked.connect(self._load_organ_niftis)
        actions.addWidget(self.btn_load_organs)
        actions.addSpacing(10)
        actions.addWidget(QLabel("Camera:"))
        for label, view in [("Ant","anterior"),("Post","posterior"),("L","left"),("R","right"),("Sup","superior"),("Inf","inferior")]:
            b = QPushButton(label)
            b.setFixedWidth(44)
            b.clicked.connect(lambda _=False, v=view: self.volume_view.set_camera_view(v))
            actions.addWidget(b)
        actions.addStretch(1)
        root.addWidget(_scrollable_controls(actions, self))

        # Main split: left MPR 2x2-ish, right 3D
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Establish the intended native parent chain before constructing the
        # QVTK child. QVTK binds VTK to winId() during construction, so avoiding
        # a later reparent removes one possible source of stale HWND binding.
        mpr_container = QWidget(splitter)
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
        self.volume_view = VolumeViewWidget(mpr_container)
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
        seg_title = QLabel("Selected Structure")
        seg_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8f3ff;")
        side_layout.addWidget(seg_title)
        self.segment_name_label = QLabel(
            self._mask_name if mask_volume is not None else "No segment selected"
        )
        self.segment_name_label.setWordWrap(True)
        self.segment_name_label.setStyleSheet("font-weight: 600; color: #9fd0ff;")
        side_layout.addWidget(self.segment_name_label)
        self.seg_info = QLabel("No segmentation mask loaded.\nUse Segmentation window to create one.")
        self.seg_info.setWordWrap(True)
        self.seg_info.setStyleSheet("color: #b8c8d8; font-size: 11px;")
        side_layout.addWidget(self.seg_info)
        btn_clear_mask = QPushButton("Clear Mask Overlay")
        btn_clear_mask.clicked.connect(self.clear_mask)
        side_layout.addWidget(btn_clear_mask)

        self.organ_group = QGroupBox("Independent Organ Surfaces")
        organ_layout = QVBoxLayout(self.organ_group)
        organ_layout.setContentsMargins(7, 9, 7, 7)
        organ_layout.setSpacing(5)
        self.organ_list = QListWidget()
        self.organ_list.setMinimumHeight(78)
        self.organ_list.setMaximumHeight(125)
        self.organ_list.setToolTip(
            "Each checked item is a separate actor. Uncheck to hide; select then Isolate to show one organ."
        )
        self.organ_list.itemChanged.connect(self._on_organ_item_changed)
        self.organ_list.currentItemChanged.connect(self._on_organ_selection_changed)
        organ_layout.addWidget(self.organ_list)

        organ_buttons = QHBoxLayout()
        self.btn_isolate_organ = QPushButton("Isolate")
        self.btn_isolate_organ.clicked.connect(self._isolate_selected_organ)
        self.btn_show_all_organs = QPushButton("Show all")
        self.btn_show_all_organs.clicked.connect(self._show_all_organs)
        self.btn_remove_organ = QPushButton("Remove")
        self.btn_remove_organ.clicked.connect(self._remove_selected_organ)
        organ_buttons.addWidget(self.btn_isolate_organ)
        organ_buttons.addWidget(self.btn_show_all_organs)
        organ_buttons.addWidget(self.btn_remove_organ)
        organ_layout.addLayout(organ_buttons)

        style_row = QHBoxLayout()
        self.btn_organ_color = QPushButton("Color…")
        self.btn_organ_color.clicked.connect(self._choose_organ_color)
        style_row.addWidget(self.btn_organ_color)
        style_row.addWidget(QLabel("Opacity"))
        self.organ_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.organ_opacity_slider.setRange(0, 100)
        self.organ_opacity_slider.setValue(95)
        self.organ_opacity_slider.valueChanged.connect(self._organ_opacity_changed)
        style_row.addWidget(self.organ_opacity_slider, 1)
        self.organ_opacity_label = QLabel("95%")
        self.organ_opacity_label.setFixedWidth(30)
        style_row.addWidget(self.organ_opacity_label)
        organ_layout.addLayout(style_row)

        mesh_row = QHBoxLayout()
        mesh_row.addWidget(QLabel("Smooth"))
        self.organ_smoothing_spin = QSpinBox()
        self.organ_smoothing_spin.setRange(0, 60)
        self.organ_smoothing_spin.setValue(28)
        self.organ_smoothing_spin.setToolTip("Windowed-sinc display-mesh smoothing iterations")
        mesh_row.addWidget(self.organ_smoothing_spin)
        mesh_row.addWidget(QLabel("Passband"))
        self.organ_passband_spin = QDoubleSpinBox()
        self.organ_passband_spin.setRange(0.01, 1.0)
        self.organ_passband_spin.setSingleStep(0.05)
        self.organ_passband_spin.setDecimals(2)
        self.organ_passband_spin.setValue(0.10)
        mesh_row.addWidget(self.organ_passband_spin)
        organ_layout.addLayout(mesh_row)

        decimation_row = QHBoxLayout()
        decimation_row.addWidget(QLabel("Decimation"))
        self.organ_decimation_spin = QDoubleSpinBox()
        self.organ_decimation_spin.setRange(0.0, 0.95)
        self.organ_decimation_spin.setSingleStep(0.05)
        self.organ_decimation_spin.setDecimals(2)
        self.organ_decimation_spin.setValue(0.0)
        self.organ_decimation_spin.setToolTip(
            "Optional vtkDecimatePro target reduction (0 keeps every triangle)."
        )
        decimation_row.addWidget(self.organ_decimation_spin, 1)
        self.btn_rebuild_organ_mesh = QPushButton("Rebuild mesh")
        self.btn_rebuild_organ_mesh.clicked.connect(self._rebuild_selected_organ_mesh)
        decimation_row.addWidget(self.btn_rebuild_organ_mesh)
        organ_layout.addLayout(decimation_row)

        prep_row = QHBoxLayout()
        self.chk_isotropic_display = QCheckBox("Isotropic display")
        self.chk_isotropic_display.setChecked(True)
        self.chk_isotropic_display.setToolTip(
            "Resample display-only masks to an isotropic LPS grid for smoother 3D surfaces; "
            "original masks and volumetry remain unchanged."
        )
        prep_row.addWidget(self.chk_isotropic_display)
        self.organ_isotropic_spacing = QDoubleSpinBox()
        self.organ_isotropic_spacing.setRange(0.2, 3.0)
        self.organ_isotropic_spacing.setSingleStep(0.1)
        self.organ_isotropic_spacing.setDecimals(1)
        self.organ_isotropic_spacing.setValue(0.8)
        self.organ_isotropic_spacing.setSuffix(" mm")
        self.organ_isotropic_spacing.setToolTip("Isotropic display voxel spacing")
        prep_row.addWidget(self.organ_isotropic_spacing)
        organ_layout.addLayout(prep_row)

        refine_row = QHBoxLayout()
        self.chk_keep_largest_organ = QCheckBox("Largest component")
        self.chk_keep_largest_organ.setChecked(True)
        self.chk_keep_largest_organ.setToolTip(
            "Keep only the main connected organ surface for display; source mask and volumetry are untouched."
        )
        refine_row.addWidget(self.chk_keep_largest_organ)
        self.chk_fill_organ_holes = QCheckBox("Fill holes")
        self.chk_fill_organ_holes.setChecked(True)
        self.chk_fill_organ_holes.setToolTip(
            "Fill enclosed mask holes for a solid organ surface; this is display-only and "
            "does not change source volumetry."
        )
        refine_row.addWidget(self.chk_fill_organ_holes)
        refine_row.addWidget(QLabel("Closing mm"))
        self.organ_closing_radius = QDoubleSpinBox()
        self.organ_closing_radius.setRange(0.0, 5.0)
        self.organ_closing_radius.setSingleStep(0.25)
        self.organ_closing_radius.setDecimals(2)
        self.organ_closing_radius.setValue(1.0)
        self.organ_closing_radius.setToolTip(
            "Close sub-millimeter gaps in the display-only mask using an LPS physical radius; "
            "source mask and volumetry remain unchanged."
        )
        try:
            from scipy import ndimage as _scipy_ndimage
        except (ImportError, OSError, RuntimeError, ValueError):
            _scipy_ndimage = None
        if _scipy_ndimage is None:
            for control in (
                self.chk_keep_largest_organ,
                self.chk_fill_organ_holes,
                self.organ_closing_radius,
            ):
                control.setChecked(False)
                control.setEnabled(False)
                control.setToolTip(
                    control.toolTip() + " Requires SciPy; isotropic resampling and mesh smoothing remain available."
                )
        refine_row.addWidget(self.organ_closing_radius)
        organ_layout.addLayout(refine_row)
        self.btn_reprocess_organ_display = QPushButton("Reprocess selected from original mask")
        self.btn_reprocess_organ_display.setToolTip(
            "Re-align/re-sample this organ from its untouched NIfTI mask using the display-only options above."
        )
        self.btn_reprocess_organ_display.clicked.connect(self._reprocess_selected_organ_display)
        organ_layout.addWidget(self.btn_reprocess_organ_display)

        self.btn_clear_organs = QPushButton("Clear all organ surfaces")
        self.btn_clear_organs.clicked.connect(self._clear_organ_surfaces)
        organ_layout.addWidget(self.btn_clear_organs)
        self.btn_open_threejs = QPushButton("Open Three.js preview · Experimental")
        self.btn_open_threejs.setToolTip(
            "Open the parallel WebGL/Three.js viewer. The VTK view remains available "
            "until a real TotalSegmentator NIfTI and hardware-backed WebGL path are validated."
        )
        self.btn_open_threejs.clicked.connect(self._open_threejs_preview)
        organ_layout.addWidget(self.btn_open_threejs)
        side_layout.addWidget(self.organ_group)

        side_layout.addSpacing(8)
        loc_title = QLabel("Body Localizer (CT/MRI)")
        loc_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #e8f3ff;")
        side_layout.addWidget(loc_title)
        self.body_localizer = BodyLocalizerWidget()
        self.body_localizer.setMinimumHeight(160)
        side_layout.addWidget(self.body_localizer, 1)
        side_layout.addStretch(1)
        side_scroll = QScrollArea(splitter)
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setWidget(side)
        side_scroll.setMinimumWidth(0)
        side_scroll.setMaximumWidth(300)
        side_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([900, 260])

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9fb3c8; padding: 4px;")
        root.addWidget(self.status)

        self.volume_view.volumeReady.connect(self._on_volume_ready)
        self.volume_view.maskSurfaceReady.connect(self._on_mask_surface_ready)
        if hasattr(self.volume_view, "segmentSurfacesReady"):
            self.volume_view.segmentSurfacesReady.connect(
                self._on_segment_surfaces_ready
            )
        if hasattr(self.volume_view, "organSurfacesReady"):
            self.volume_view.organSurfacesReady.connect(
                self._on_organ_surfaces_ready
            )
        self._fit_organs_after_ready = False
        self.volume_view.statusMessage.connect(self._on_3d_status)
        if hasattr(self.volume_view, "pointPicked"):
            self.volume_view.pointPicked.connect(self._on_3d_point_picked)
        if hasattr(self.volume_view, "chk_mask"):
            self.volume_view.chk_mask.toggled.connect(self._on_mask_visibility_changed)
            if self.volume_view.chk_mask.isChecked() != self._mask_visible:
                self.volume_view.chk_mask.setChecked(self._mask_visible)
        if prepared_volume is not None:
            self._install_prepared_volume(prepared_volume)
        elif self.images:
            self.status.setText("Preparing volume in the background...")
        else:
            self.status.setText("No input series is available.")
        self._wire()
        self._refresh_all()
        if prepared_volume is not None:
            self._init_3d()
        elif self.images:
            self.prepare_volume_async()

        self._theme = "light"
        self.apply_theme("light")
        self._update_organ_control_enabled()

    def shutdown_background(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._volume_prepare_generation += 1
        self._mpr_generation += 1
        self._organ_load_generation += 1
        self._mpr_pending_request = None
        try:
            self._mpr_debounce_timer.stop()
        except Exception:
            pass
        handles = (
            self._volume_prepare_task,
            self._mpr_refresh_task,
            self._organ_load_task,
        )
        self._volume_prepare_task = None
        self._mpr_refresh_task = None
        self._organ_load_task = None
        for handle in handles:
            if handle is None:
                continue
            try:
                handle.cancel()
                from ..background import stop_thread
                stop_thread(handle.thread, timeout_ms=0)
            except Exception:
                pass
        for handle in tuple(getattr(self, "_background_tasks", ()) or ()):
            try:
                handle.cancel()
                from ..background import stop_thread
                stop_thread(handle.thread, timeout_ms=0)
            except Exception:
                pass
        try:
            self.volume_view.shutdown_background()
        except Exception:
            pass
        if self._threejs_window is not None:
            try:
                self._threejs_window.shutdown_background()
                self._threejs_window.close()
            except Exception:
                pass

    def closeEvent(self, event):
        self.shutdown_background()
        super().closeEvent(event)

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
            muted = "#c5ced8"
            sub_c = "#e3e8ee"
            hint = "#b7c2cf"
            info_c = "#dbe2ea"
            pos_c = "#d2deea"
            coord_c = "#c5dbf5"
            panel_bg = "#2b2f37"
            panel_border = "#596373"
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
            muted = "#5f6f82"
            sub_c = "#243242"
            hint = "#6b7c90"
            info_c = "#44566b"
            pos_c = "#4f6b86"
            coord_c = "#2f5f8f"
            panel_bg = "#fbfcfe"
            panel_border = "#ccd7e3"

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
            if hasattr(self, 'segment_name_label'):
                name_color = coord_c if not dark else "#9fd0ff"
                self.segment_name_label.setStyleSheet(
                    f"color: {name_color}; font-size: 12px; font-weight: 600; background: transparent;"
                )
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
            from PySide6.QtWidgets import QFrame as _QFrame
            from PySide6.QtWidgets import QLabel as _QLabel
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

    def _mask_validation_error(self, mask: np.ndarray) -> str | None:
        """Return a user-facing validation error for a volume-aligned mask."""
        if mask.ndim != 3:
            return f"Mask must be 3D (z, y, x); got {mask.ndim} dimensions."
        if mask.dtype.kind not in "buif":
            return "Mask must contain boolean, integer, or floating-point labels."
        expected = (
            tuple(int(v) for v in self.volume.shape)
            if self.volume is not None
            else tuple(int(v) for v in getattr(self.geometry, "shape", ()))
        )
        if expected and tuple(mask.shape) != expected:
            return f"Mask shape mismatch: expected {expected} (z, y, x), got {tuple(mask.shape)}."
        return None

    def _label_volume_validation_error(self, labels: np.ndarray) -> str | None:
        """Validate an integer label map aligned with the prepared CT volume."""
        if labels.ndim != 3:
            return f"Segment label map must be 3D; got {labels.ndim} dimensions."
        if labels.dtype.kind not in "bui":
            return "Segment label map must contain non-negative integer labels."
        expected = (
            tuple(int(value) for value in self.volume.shape)
            if self.volume is not None
            else tuple(int(value) for value in getattr(self.geometry, "shape", ()))
        )
        if expected and tuple(labels.shape) != expected:
            return (
                f"Segment label map shape mismatch: expected {expected} (z, y, x), "
                f"got {tuple(labels.shape)}."
            )
        return None

    def _vtk_geometry(self) -> dict:
        """Return the patient-space affine used by both VTK volume and mask."""
        if self.geometry is None:
            return {"origin_xyz": (0.0, 0.0, 0.0), "direction_xyz": None}
        return {
            "origin_xyz": tuple(float(v) for v in np.asarray(self.geometry.origin).reshape(3)),
            "direction_xyz": self.geometry.direction_matrix_xyz,
        }

    def _organ_display_options(self) -> OrganDisplayOptions:
        isotropic = (
            float(self.organ_isotropic_spacing.value())
            if self.chk_isotropic_display.isChecked()
            else None
        )
        return OrganDisplayOptions(
            isotropic_spacing_mm=isotropic,
            keep_largest_component=self.chk_keep_largest_organ.isChecked(),
            fill_holes=self.chk_fill_organ_holes.isChecked(),
            closing_radius_mm=float(self.organ_closing_radius.value()),
        )

    @staticmethod
    def _default_organ_color(name: str, index: int) -> str:
        lowered = str(name).lower()
        if "liver" in lowered:
            return "#d48169"
        if "spleen" in lowered:
            return "#ad80bd"
        if "kidney" in lowered:
            if "left" in lowered or "_l" in lowered:
                return "#4f9a8d"
            if "right" in lowered or "_r" in lowered:
                return "#688bc5"
            return "#4f9a8d"
        if "pancreas" in lowered:
            return "#d1a448"
        return _ORGAN_DEFAULT_COLORS[int(index) % len(_ORGAN_DEFAULT_COLORS)]

    def _open_threejs_preview(self) -> None:
        """Open the parallel, WebGL-only prototype without removing the VTK view."""
        if self._closing:
            return
        if not self._organ_data:
            notifications.information(
                self,
                "Three.js organ preview",
                "Load at least one individual organ NIfTI before opening the preview.",
            )
            return
        try:
            from .threejs_view import ThreeJSOrganWindow
        except Exception as exc:
            notifications.warning(
                self,
                "Three.js preview unavailable",
                f"Could not import the experimental WebEngine viewer: {exc}",
            )
            return

        if self._threejs_window is None:
            window = ThreeJSOrganWindow(self)
            self._threejs_window = window
            window.destroyed.connect(self._on_threejs_window_destroyed)
            view = window.view
            view.pointPickedLPS.connect(self._on_3d_point_picked)
            view.organSelected.connect(self._on_threejs_organ_selected)
            view.visibilityChanged.connect(self._on_threejs_visibility_changed)
            view.styleChanged.connect(self._on_threejs_style_changed)
            view.removeRequested.connect(self._on_threejs_remove_requested)
            view.rendererStatus.connect(self._on_threejs_renderer_status)
            view.viewerError.connect(self._on_threejs_viewer_error)
            view.meshLoaded.connect(self._on_threejs_mesh_loaded)

        self._threejs_window.show()
        self._threejs_window.raise_()
        self._threejs_window.activateWindow()
        self._threejs_window.load_organ_records(self._organ_data, self._organ_specs)

    def _on_threejs_window_destroyed(self, *_args) -> None:
        self._threejs_window = None

    def _on_threejs_organ_selected(self, organ_id: str) -> None:
        for index in range(self.organ_list.count()):
            item = self.organ_list.item(index)
            if str(item.data(Qt.ItemDataRole.UserRole)) == str(organ_id):
                if self.organ_list.currentItem() is not item:
                    self.organ_list.setCurrentItem(item)
                return

    def _on_threejs_visibility_changed(self, organ_id: str, visible: bool) -> None:
        key = str(organ_id)
        spec = self._organ_specs.get(key)
        if spec is None:
            return
        spec["visible"] = bool(visible)
        self.volume_view.set_organ_visibility(key, bool(visible))
        self._sync_organ_list()
        self._refresh_all()

    def _on_threejs_style_changed(self, organ_id: str, color: str, opacity: float) -> None:
        key = str(organ_id)
        spec = self._organ_specs.get(key)
        if spec is None:
            return
        spec["color"] = str(color)
        spec["opacity"] = float(np.clip(opacity, 0.0, 1.0))
        self.volume_view.update_organ_style(key, color=spec["color"], opacity=spec["opacity"])
        if self._selected_organ_id() == key:
            self.organ_opacity_slider.blockSignals(True)
            self.organ_opacity_slider.setValue(int(round(spec["opacity"] * 100)))
            self.organ_opacity_slider.blockSignals(False)
            self.organ_opacity_label.setText(f"{int(round(spec['opacity'] * 100))}%")
        self._sync_organ_list()

    def _on_threejs_remove_requested(self, organ_id: str) -> None:
        self._remove_organ_by_id(str(organ_id))

    def _on_threejs_renderer_status(self, status_json: str) -> None:
        try:
            details = json.loads(status_json)
        except (TypeError, ValueError):
            self.status.setText(f"Three.js renderer status: {status_json}")
            return
        if not details.get("webgl"):
            self.status.setText(
                "Three.js WebGL is unavailable; no CPU renderer was substituted. "
                f"{details.get('error', 'Check Qt WebEngine and graphics-driver diagnostics.')}"
            )
        elif details.get("softwareLike"):
            self.status.setText(
                "Three.js reports a software WebGL renderer; hardware acceleration is not verified. "
                f"{details.get('renderer', '')}"
            )
        else:
            self.status.setText(
                "Three.js WebGL renderer: "
                f"{details.get('renderer', 'GPU identity unavailable')}"
            )

    def _on_threejs_viewer_error(self, message: str) -> None:
        self.status.setText(f"Three.js viewer error: {str(message)[:300]}")

    def _on_threejs_mesh_loaded(self, organ_id: str, faces: int, vertices: int) -> None:
        self.status.setText(
            f"Three.js mesh loaded · {organ_id} · {int(vertices):,} vertices / {int(faces):,} triangles"
        )

    def _load_organ_niftis(self) -> None:
        if self._closing:
            return
        if self.geometry is None or self.volume is None:
            notifications.information(
                self,
                "Organ NIfTI loader",
                "Wait for the source CT volume to finish preparing, then load organ masks.",
            )
            return
        paths, _selected = QFileDialog.getOpenFileNames(
            self,
            "Load Individual Organ NIfTI Masks",
            "",
            "NIfTI masks (*.nii.gz *.nii);;All files (*)",
        )
        if not paths:
            return
        from ..qt_tasks import run_background_task

        self._organ_load_generation += 1
        generation = self._organ_load_generation
        reference_grid = grid_from_volume_geometry(self.geometry)
        options = self._organ_display_options()
        existing = tuple(self._organ_data.values())
        file_paths = tuple(str(path) for path in paths)

        def work(progress=None):
            records = []
            errors = []
            total = max(1, len(file_paths) * 100)
            for index, path in enumerate(file_paths):
                if progress:
                    progress(index * 100, total, f"Loading organ {index + 1}/{len(file_paths)}...")

                def report(current, maximum, message, *, item_index=index):
                    if progress:
                        fraction = min(1.0, max(0.0, float(current) / max(1, int(maximum))))
                        progress(
                            item_index * 100 + int(fraction * 100),
                            total,
                            str(message),
                        )

                try:
                    record = load_organ_nifti(
                        path,
                        reference_grid,
                        organ_id=str(Path(path).resolve()),
                        existing_organs=(*existing, *records),
                        options=options,
                        progress=report,
                    )
                    records.append(record)
                except Exception as exc:
                    errors.append((Path(path).name, str(exc)))
            if progress:
                progress(total, total, "Organ NIfTI validation complete.")
            return records, errors

        def current() -> bool:
            return not self._closing and generation == self._organ_load_generation

        def ready(result):
            if not current():
                return
            self._organ_load_task = None
            records, errors = result
            if not records:
                details = "\n".join(f"{name}: {message}" for name, message in errors)
                self.status.setText("No organ mask was loaded.")
                if details:
                    notifications.warning(self, "Organ NIfTI validation failed", details)
                return
            has_new_organs = any(
                record.organ_id not in self._organ_data for record in records
            )
            surface_specs = []
            for index, record in enumerate(records):
                previous = self._organ_specs.get(record.organ_id, {})
                color = previous.get(
                    "color", self._default_organ_color(record.name, len(self._organ_data) + index)
                )
                spec = record.surface_spec(
                    color=color,
                    opacity=float(previous.get("opacity", 0.95)),
                    visible=bool(previous.get("visible", True)),
                    smoothing_iterations=int(previous.get("smoothing_iterations", 28)),
                    smoothing_passband=float(previous.get("smoothing_passband", 0.1)),
                    decimation=float(previous.get("decimation", 0.0)),
                )
                self._organ_data[record.organ_id] = record
                self._organ_specs[record.organ_id] = spec
                surface_specs.append(spec)
            self._sync_organ_list()
            self._refresh_all()
            # Refit after a new organ is added so the newly installed surface
            # cannot remain outside the camera framing of the previously loaded organ.
            self._fit_organs_after_ready = has_new_organs
            self.volume_view.set_organ_surfaces_async(surface_specs)
            if self._threejs_window is not None:
                self._threejs_window.load_organ_records(
                    self._organ_data,
                    self._organ_specs,
                    organ_ids=[record.organ_id for record in records],
                )
            report_lines = []
            for record in records:
                if record.warnings:
                    report_lines.append(f"{record.name}:")
                    report_lines.extend(f"  • {warning}" for warning in record.warnings)
            if errors:
                report_lines.append("\nFiles not loaded:")
                report_lines.extend(f"  • {name}: {message}" for name, message in errors)
            self.status.setText(
                f"Loaded {len(records)} organ mask(s); building independent surfaces..."
                if not report_lines else
                f"Loaded {len(records)} organ mask(s) with geometry review notes."
            )
            if report_lines:
                notifications.warning(
                    self,
                    "Review organ geometry and preprocessing",
                    "\n".join(report_lines),
                )

        def failed(message):
            if current():
                self._organ_load_task = None
                self.status.setText(f"Organ NIfTI load failed: {message}")
                notifications.warning(self, "Organ NIfTI load failed", str(message))

        def cancelled():
            if current():
                self._organ_load_task = None
                self.status.setText("Organ NIfTI load cancelled.")

        self._organ_load_task = run_background_task(
            self,
            title="Load Organ NIfTI Masks",
            label="Loading and validating organ masks in LPS physical space...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(file_paths) * 100),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )

    def _sync_organ_list(self) -> None:
        if not hasattr(self, "organ_list"):
            return
        selected = self._selected_organ_id()
        self._syncing_organ_list = True
        self.organ_list.blockSignals(True)
        try:
            self.organ_list.clear()
            selected_item = None
            ordered = sorted(
                self._organ_data.items(),
                key=lambda item: (item[1].name.lower(), item[0]),
            )
            for organ_id, record in ordered:
                spec = self._organ_specs.get(organ_id, {})
                volume_ml = float(record.original_volume_mm3) / 1000.0
                item = QListWidgetItem(f"{record.name} · {volume_ml:.1f} mL")
                item.setData(Qt.ItemDataRole.UserRole, organ_id)
                item.setFlags(
                    item.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEnabled
                )
                item.setCheckState(
                    Qt.CheckState.Checked
                    if bool(spec.get("visible", True))
                    else Qt.CheckState.Unchecked
                )
                item.setToolTip(format_organ_report(record))
                self.organ_list.addItem(item)
                if organ_id == selected:
                    selected_item = item
            if selected_item is None and self.organ_list.count():
                selected_item = self.organ_list.item(0)
            if selected_item is not None:
                self.organ_list.setCurrentItem(selected_item)
        finally:
            self.organ_list.blockSignals(False)
            self._syncing_organ_list = False
        self._update_organ_control_enabled()

    def _selected_organ_id(self) -> str | None:
        item = getattr(self, "organ_list", None)
        current = item.currentItem() if item is not None else None
        if current is None:
            return None
        value = current.data(Qt.ItemDataRole.UserRole)
        return None if value is None else str(value)

    def _update_organ_control_enabled(self) -> None:
        has_ct = self.geometry is not None and self.volume is not None and not self._closing
        if hasattr(self, "btn_load_organs"):
            self.btn_load_organs.setEnabled(has_ct)
        selected = self._selected_organ_id() if hasattr(self, "organ_list") else None
        has_selection = selected in self._organ_specs if selected is not None else False
        for widget_name in (
            "btn_isolate_organ",
            "btn_remove_organ",
            "btn_organ_color",
            "organ_opacity_slider",
            "organ_smoothing_spin",
            "organ_passband_spin",
            "organ_decimation_spin",
            "btn_rebuild_organ_mesh",
            "btn_reprocess_organ_display",
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(has_selection)
        for widget_name in ("btn_show_all_organs", "btn_clear_organs"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(bool(self._organ_specs))
        if hasattr(self, "btn_open_threejs"):
            self.btn_open_threejs.setEnabled(bool(self._organ_data) and not self._closing)

    def _on_organ_item_changed(self, item) -> None:
        if self._syncing_organ_list or item is None:
            return
        organ_id = item.data(Qt.ItemDataRole.UserRole)
        if organ_id is None:
            return
        key = str(organ_id)
        visible = item.checkState() == Qt.CheckState.Checked
        spec = self._organ_specs.get(key)
        if spec is None:
            return
        spec["visible"] = visible
        self.volume_view.set_organ_visibility(key, visible)
        if self._threejs_window is not None:
            self._threejs_window.view.set_organ_visibility(key, visible)
        self._refresh_all()

    def _on_organ_selection_changed(self, current, _previous=None) -> None:
        if current is None:
            self._update_organ_control_enabled()
            self._refresh_all()
            return
        organ_id = current.data(Qt.ItemDataRole.UserRole)
        spec = self._organ_specs.get(str(organ_id)) if organ_id is not None else None
        if spec is not None:
            self.organ_opacity_slider.blockSignals(True)
            self.organ_opacity_slider.setValue(int(round(float(spec["opacity"]) * 100)))
            self.organ_opacity_slider.blockSignals(False)
            self.organ_opacity_label.setText(f"{int(round(float(spec['opacity']) * 100))}%")
            self.organ_smoothing_spin.setValue(int(spec["smoothing_iterations"]))
            self.organ_passband_spin.setValue(float(spec["smoothing_passband"]))
            self.organ_decimation_spin.setValue(float(spec["decimation"]))
        self._update_organ_control_enabled()
        if spec is not None and self._threejs_window is not None:
            self._threejs_window.view.select_organ(str(organ_id))
        self._refresh_all()

    def _isolate_selected_organ(self) -> None:
        organ_id = self._selected_organ_id()
        if organ_id is None or not self.volume_view.isolate_organ(organ_id):
            return
        for key, spec in self._organ_specs.items():
            spec["visible"] = key == organ_id
            if self._threejs_window is not None:
                self._threejs_window.view.set_organ_visibility(key, spec["visible"])
        self._sync_organ_list()
        self._refresh_all()

    def _show_all_organs(self) -> None:
        if not self.volume_view.isolate_organ(None):
            return
        for key, spec in self._organ_specs.items():
            spec["visible"] = True
            if self._threejs_window is not None:
                self._threejs_window.view.set_organ_visibility(key, True)
        self._sync_organ_list()
        self._refresh_all()

    def _remove_selected_organ(self) -> None:
        organ_id = self._selected_organ_id()
        if organ_id is not None:
            self._remove_organ_by_id(organ_id)

    def _remove_organ_by_id(self, organ_id: str) -> None:
        key = str(organ_id)
        if key not in self._organ_specs and key not in self._organ_data:
            return
        self.volume_view.remove_organ_surface(key)
        if self._threejs_window is not None:
            self._threejs_window.view.remove_organ(key)
        self._organ_specs.pop(key, None)
        self._organ_data.pop(key, None)
        self._sync_organ_list()
        self._refresh_all()

    def _clear_organ_surfaces(self) -> None:
        if self._threejs_window is not None:
            for key in tuple(self._organ_specs):
                self._threejs_window.view.remove_organ(key)
        self.volume_view.clear_organ_surfaces()
        self._organ_specs.clear()
        self._organ_data.clear()
        self._sync_organ_list()
        self._refresh_all()
        self.status.setText("Independent organ surfaces cleared; original segmentation data is unchanged.")

    def _choose_organ_color(self) -> None:
        organ_id = self._selected_organ_id()
        spec = self._organ_specs.get(organ_id) if organ_id is not None else None
        if spec is None:
            return
        stored_color = spec.get("color", "#d47a61")
        if isinstance(stored_color, str):
            initial = QColor(stored_color)
        else:
            rgb = np.asarray(stored_color, dtype=np.float64).reshape(3)
            if float(np.max(np.abs(rgb))) > 1.0:
                rgb = rgb / 255.0
            initial = QColor.fromRgbF(*(float(value) for value in np.clip(rgb, 0.0, 1.0)))
        color = QColorDialog.getColor(initial, self, f"Color · {spec['name']}")
        if not color.isValid():
            return
        chosen = color.name(QColor.NameFormat.HexRgb)
        spec["color"] = chosen
        self.volume_view.update_organ_style(organ_id, color=chosen)
        if self._threejs_window is not None:
            self._threejs_window.view.set_organ_style(organ_id, color=chosen)

    def _organ_opacity_changed(self, value: int) -> None:
        self.organ_opacity_label.setText(f"{int(value)}%")
        organ_id = self._selected_organ_id()
        if organ_id is None:
            return
        spec = self._organ_specs.get(organ_id)
        if spec is None:
            return
        opacity = float(np.clip(int(value) / 100.0, 0.0, 1.0))
        spec["opacity"] = opacity
        self.volume_view.update_organ_style(organ_id, opacity=opacity)
        if self._threejs_window is not None:
            self._threejs_window.view.set_organ_style(organ_id, opacity=opacity)

    def _rebuild_selected_organ_mesh(self) -> None:
        organ_id = self._selected_organ_id()
        spec = self._organ_specs.get(organ_id) if organ_id is not None else None
        if spec is None:
            return
        spec["smoothing_iterations"] = int(self.organ_smoothing_spin.value())
        spec["smoothing_passband"] = float(self.organ_passband_spin.value())
        spec["decimation"] = float(self.organ_decimation_spin.value())
        self.volume_view.update_organ_surface_async(
            organ_id,
            smoothing_iterations=spec["smoothing_iterations"],
            smoothing_passband=spec["smoothing_passband"],
            decimation=spec["decimation"],
        )
        self.status.setText(f"Rebuilding display mesh for {spec['name']}…")

    def _reprocess_selected_organ_display(self) -> None:
        organ_id = self._selected_organ_id()
        record = self._organ_data.get(organ_id) if organ_id is not None else None
        spec = self._organ_specs.get(organ_id) if organ_id is not None else None
        if record is None or spec is None or self.geometry is None:
            return
        from ..qt_tasks import run_background_task

        self._organ_load_generation += 1
        generation = self._organ_load_generation
        reference_grid = grid_from_volume_geometry(self.geometry)
        options = self._organ_display_options()
        existing = tuple(
            other for key, other in self._organ_data.items() if key != organ_id
        )
        metadata = {
            "spacing_xyz": record.original_grid.spacing_xyz,
            "origin_xyz_mm": record.original_grid.origin_xyz,
            "direction_xyz": record.original_grid.direction_xyz.tolist(),
            "coordinate_system": "LPS",
            "physical_coordinate_system": "LPS",
        }

        def work(progress=None):
            return prepare_organ_mask(
                record.original_mask,
                metadata,
                reference_grid,
                organ_id=record.organ_id,
                name=record.name,
                source_path=record.source_path,
                existing_organs=existing,
                options=options,
                progress=progress,
            )

        def current() -> bool:
            return not self._closing and generation == self._organ_load_generation

        def ready(updated):
            if not current():
                return
            self._organ_load_task = None
            self._organ_data[organ_id] = updated
            new_spec = updated.surface_spec(
                color=spec["color"],
                opacity=spec["opacity"],
                visible=spec["visible"],
                smoothing_iterations=spec["smoothing_iterations"],
                smoothing_passband=spec["smoothing_passband"],
                decimation=spec["decimation"],
            )
            self._organ_specs[organ_id] = new_spec
            self._sync_organ_list()
            self.volume_view.set_organ_surface_async(new_spec)
            details = "\n".join(updated.warnings)
            self.status.setText(
                f"Reprocessed display-only mask for {updated.name}; original mask and volumetry are unchanged."
            )
            if details:
                notifications.warning(self, "Organ display geometry review", details)

        def failed(message):
            if current():
                self._organ_load_task = None
                self.status.setText(f"Could not reprocess organ display: {message}")
                notifications.warning(self, "Organ display reprocessing failed", str(message))

        def cancelled():
            if current():
                self._organ_load_task = None
                self.status.setText("Organ display reprocessing cancelled.")

        self._organ_load_task = run_background_task(
            self,
            title="Reprocess Organ Display",
            label=f"Rebuilding {record.name} from its original mask...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )

    def _on_organ_surfaces_ready(self, count: int, voxel_count: int) -> None:
        if self._closing:
            return
        if self._fit_organs_after_ready:
            self._fit_organs_after_ready = False
            self.volume_view.reset_camera_to_organs()
        self.status.setText(
            f"3D organs ready · {int(count)} independent actor(s); "
            f"{int(voxel_count):,} original mask voxels."
        )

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
        """Compatibility synchronous build for already-decoded inputs."""
        try:
            prepared = prepare_series_volume(
                self.images, decode_missing=False, min_slices=2
            )
        except Exception as exc:
            self.status.setText(f"Volume preparation failed: {exc}")
            return
        self._install_prepared_volume(prepared)

    def prepare_volume_async(self):
        """Decode/stack DICOM slices in a worker when no prepared volume exists."""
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
            self._init_3d()
            if prepared.decode_errors:
                self.status.setText(
                    f"Volume loaded with {len(prepared.decode_errors)} unreadable slice(s)."
                )

        def failed(message):
            if current():
                self._volume_prepare_task = None
                self.status.setText(f"Volume preparation failed: {message}")

        def cancelled():
            if current():
                self._volume_prepare_task = None
                self.status.setText("Volume preparation cancelled.")

        self._volume_prepare_task = run_background_task(
            self,
            title="Prepare 3D Slicer Volume",
            label="Decoding and preparing the series volume...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(self.images)),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        return self._volume_prepare_task

    def _install_prepared_volume(self, prepared: PreparedVolume) -> None:
        """Install precomputed data and geometry on the GUI thread."""
        # Keep display/localizer metadata aligned with the exact sorted and
        # dimension-compatible slice stack used to build the volume.
        self._volume_images = list(prepared.images)
        self._localizer_z_positions = None
        if self._volume_images:
            def slice_z(image: DicomImage) -> float | None:
                if getattr(image, "frame_index", 0):
                    value = getattr(image, "slice_location", None)
                    return float(value) if value is not None else None
                try:
                    ipp = getattr(image.dataset, "ImagePositionPatient", None)
                    if ipp is not None and len(ipp) >= 3:
                        return float(ipp[2])
                except Exception:
                    pass
                value = getattr(image, "slice_location", None)
                return float(value) if value is not None else None

            first_z = slice_z(self._volume_images[0])
            last_z = slice_z(self._volume_images[-1])
            if first_z is not None and last_z is not None:
                self._localizer_z_positions = [first_z, last_z]

        self._prepared_min_max = (float(prepared.min_value), float(prepared.max_value))
        self.volume = prepared.volume
        self.geometry = prepared.geometry
        self._spacing_row = prepared.spacing_row
        self._spacing_col = prepared.spacing_col
        self._slice_spacing = prepared.spacing_slice
        mask_error = None
        if self.mask_volume is not None:
            try:
                candidate_mask = np.asarray(self.mask_volume)
                mask_error = self._mask_validation_error(candidate_mask)
            except (TypeError, ValueError, MemoryError) as exc:
                candidate_mask = None
                mask_error = f"Mask could not be read: {exc}"
            if mask_error:
                self.mask_volume = None
                self.segment_name_label.setText("No segment selected")
                self.seg_info.setText(mask_error)
            else:
                self.mask_volume = candidate_mask
        if self.segment_label_volume is not None:
            try:
                candidate_labels = np.asarray(self.segment_label_volume)
                label_error = self._label_volume_validation_error(candidate_labels)
            except (TypeError, ValueError, MemoryError) as exc:
                candidate_labels = None
                label_error = f"Segment label map could not be read: {exc}"
            if label_error:
                self.segment_label_volume = None
                self._multi_segment_mode = False
                self.seg_info.setText(label_error)
            else:
                self.segment_label_volume = candidate_labels
        mid = prepared.images[len(prepared.images) // 2]
        self._wc = float(getattr(mid, "window_center", 40.0))
        self._ww = float(getattr(mid, "window_width", 400.0))
        self.wc_slider.blockSignals(True)
        self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(self._wc)))
        self.ww_slider.setValue(int(round(max(1, self._ww))))
        self.wc_slider.blockSignals(False)
        self.ww_slider.blockSignals(False)
        self.wc_label.setText(str(int(round(self._wc))))
        self.ww_label.setText(str(int(round(self._ww))))

        z, y, x = self.volume.shape
        for slider, count, value in (
            (self.axial.slider, z, z // 2),
            (self.coronal.slider, y, y // 2),
            (self.sagittal.slider, x, x // 2),
        ):
            slider.blockSignals(True)
            slider.setRange(0, max(0, count - 1))
            slider.setValue(value)
            slider.blockSignals(False)

        extra = (
            f"\nOrigin (LPS): {self.geometry.origin[0]:.1f}, "
            f"{self.geometry.origin[1]:.1f}, {self.geometry.origin[2]:.1f} mm"
            if self.geometry is not None else ""
        )
        self.info_text.setText(
            f"Modality: {getattr(prepared.images[0], 'modality', '')}\n"
            f"Slices (Z): {z}\nRows (Y): {y}\nCols (X): {x}\n"
            f"Pixel spacing: {self._spacing_row:.3f} x {self._spacing_col:.3f} mm\n"
            f"Slice spacing: {self._slice_spacing:.3f} mm\n"
            f"Volume size: {x*self._spacing_col:.1f} x {y*self._spacing_row:.1f} x "
            f"{z*self._slice_spacing:.1f} mm\n"
            f"Scalar range: {prepared.min_value:.1f} .. {prepared.max_value:.1f}" + extra
        )
        self.status.setText(
            f"Volume loaded: {z}x{y}x{x}. Spacing-aware MPR active. "
            "Drag crosshairs in any MPR view."
        )
        if mask_error:
            self.status.setText(mask_error)
        self._update_organ_control_enabled()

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
        # Axial image coordinates: x=column, y=row.
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        xi, yi = self._view_point_to_volume(self.axial, x, y, x_dim, y_dim)
        self.sagittal.slider.setValue(max(0, min(x_dim-1, xi)))
        self.coronal.slider.setValue(max(0, min(y_dim-1, yi)))

    def _on_coronal_pick(self, x: int, y: int) -> None:
        # Coronal: x = X, y = Z_display (flipped).
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        xi, zi_display = self._view_point_to_volume(self.coronal, x, y, x_dim, z)
        zi = (z - 1 - zi_display)
        self.sagittal.slider.setValue(xi)
        self.axial.slider.setValue(zi)

    def _on_sagittal_pick(self, x: int, y: int) -> None:
        # Sagittal: x = Y, y = Z_display (flipped).
        if self.volume is None:
            return
        z, y_dim, x_dim = self.volume.shape
        yi, zi_display = self._view_point_to_volume(self.sagittal, x, y, y_dim, z)
        zi = (z - 1 - zi_display)
        self.coronal.slider.setValue(yi)
        self.axial.slider.setValue(zi)

    def _reset_crosshair(self) -> None:
        if self.volume is None:
            return
        z, y, x = self.volume.shape
        self.axial.slider.setValue(z // 2)
        self.coronal.slider.setValue(y//2)
        self.sagittal.slider.setValue(x//2)

    def _mpr_overlay_state(self):
        """Choose the displayed segmentation overlay without changing source masks."""
        if (
            self.mask_volume is not None
            and self._mask_visible
            and self._active_mask_visible
        ):
            candidate = np.asarray(self.mask_volume)
            if candidate.ndim == 3 and tuple(candidate.shape) == tuple(self.volume.shape):
                return candidate, tuple(self._mask_color_rgb), float(self._mask_opacity)

        organ_id = self._selected_organ_id()
        record = self._organ_data.get(organ_id) if organ_id is not None else None
        spec = self._organ_specs.get(organ_id) if organ_id is not None else None
        if record is not None and spec is not None and bool(spec.get("visible", True)):
            candidate = np.asarray(record.aligned_mask_zyx)
            if candidate.ndim == 3 and tuple(candidate.shape) == tuple(self.volume.shape):
                return candidate, _color_to_rgb(spec.get("color")), 0.42
        return None, tuple(self._mask_color_rgb), 0.0

    def _refresh_all(self) -> None:
        """Queue a debounced MPR refresh; array projection runs off the GUI thread."""
        if self.volume is None or self._closing:
            return
        volume = self.volume
        z, y, x = volume.shape
        if min(z, y, x) <= 0:
            return
        zi = min(max(0, self.axial.slider.value()), z - 1)
        yi = min(max(0, self.coronal.slider.value()), y - 1)
        xi = min(max(0, self.sagittal.slider.value()), x - 1)
        mode = self.mode_combo.currentText()
        slab = int(self.slab_spin.value())
        mask_overlay, mask_overlay_color, mask_overlay_opacity = self._mpr_overlay_state()
        self._mpr_generation += 1
        self._mpr_pending_request = {
            "generation": self._mpr_generation,
            "volume": volume,
            "indices": (zi, yi, xi),
            "mode": mode,
            "slab": slab,
            "wc": float(self._wc),
            "ww": float(self._ww),
            "mask": mask_overlay,
            "mask_color": mask_overlay_color,
            "mask_opacity": mask_overlay_opacity,
            "spacing": (
                float(self._spacing_col), float(self._spacing_row),
                float(self._slice_spacing),
            ),
        }

        try:
            self._update_coord_label()
        except Exception:
            pass
        try:
            if self._volume_images:
                mid = self._volume_images[min(len(self._volume_images) - 1, zi)]
                desc_text = " ".join([
                    getattr(mid, "series_description", "") or "",
                    getattr(mid, "study_description", "") or "",
                    str(getattr(getattr(mid, "dataset", None), "ProtocolName", "") or ""),
                ]).strip()
                body_part = getattr(mid, "body_part_examined", "") or str(
                    getattr(getattr(mid, "dataset", None), "BodyPartExamined", "") or ""
                )
                self.body_localizer.set_scan(
                    body_part=body_part,
                    description=desc_text,
                    modality=getattr(mid, "modality", "") or "",
                    slice_index=zi,
                    slice_count=z,
                    z_positions=self._localizer_z_positions,
                )
        except Exception:
            pass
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
        mask_volume = request["mask"]
        mask_color = request["mask_color"]
        mask_opacity = request["mask_opacity"]
        spacing_col, spacing_row, slice_spacing = request["spacing"]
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

            def project_mask(stack: np.ndarray) -> np.ndarray:
                if stack.shape[0] == 1 or mode == "MPR":
                    return stack[stack.shape[0] // 2] > 0
                return np.any(stack > 0, axis=0)

            mask_array = None
            if mask_volume is not None:
                candidate = np.asarray(mask_volume)
                if candidate.ndim == 3 and candidate.shape == volume.shape:
                    mask_array = candidate

            def make_image(plane: np.ndarray, mask_plane: np.ndarray | None, sx: float, sy: float):
                gray = _normalize_to_u8(plane, wc, ww)
                if mask_plane is None:
                    image = _np_to_qimage(gray)
                else:
                    image = _compose_mask_overlay(
                        gray, mask_plane, mask_color, mask_opacity
                    )
                return scale_image(image, sx, sy)

            z0, z1 = max(0, zi - half), min(z, zi + half + 1)
            axial_stack = volume[z0:z1, :, :]
            axial = project(axial_stack)
            axial_mask = (
                project_mask(mask_array[z0:z1, :, :])
                if mask_array is not None and mask_opacity > 0 else None
            )
            y0, y1 = max(0, yi - half), min(y, yi + half + 1)
            coronal_stack = np.transpose(volume[::-1, y0:y1, :], (1, 0, 2))
            coronal = project(coronal_stack)
            coronal_mask = (
                project_mask(np.transpose(mask_array[::-1, y0:y1, :], (1, 0, 2)))
                if mask_array is not None and mask_opacity > 0 else None
            )
            x0, x1 = max(0, xi - half), min(x, xi + half + 1)
            sagittal_stack = np.transpose(volume[::-1, :, x0:x1], (2, 0, 1))
            sagittal = project(sagittal_stack)
            sagittal_mask = (
                project_mask(np.transpose(mask_array[::-1, :, x0:x1], (2, 0, 1)))
                if mask_array is not None and mask_opacity > 0 else None
            )

            if progress:
                progress(1, 3, "Preparing axial MPR...")
            axial_img = make_image(axial, axial_mask, spacing_col, spacing_row)
            if progress:
                progress(2, 3, "Preparing coronal MPR...")
            coronal_img = make_image(coronal, coronal_mask, spacing_col, slice_spacing)
            if progress:
                progress(3, 3, "Preparing sagittal MPR...")
            sagittal_img = make_image(sagittal, sagittal_mask, spacing_row, slice_spacing)
            return {
                "axial": axial_img,
                "coronal": coronal_img,
                "sagittal": sagittal_img,
                "shapes": (axial.shape, coronal.shape, sagittal.shape),
                "indices": (zi, yi, xi),
                "volume_shape": (z, y, x),
                "mode": mode,
                "slab": slab,
            }

        def ready(result) -> None:
            clear_handle()
            if current():
                try:
                    zi_result, yi_result, xi_result = result["indices"]
                    z_result, y_result, x_result = result["volume_shape"]
                    axial_shape, coronal_shape, sagittal_shape = result["shapes"]
                    axial_img = result["axial"]
                    coronal_img = result["coronal"]
                    sagittal_img = result["sagittal"]
                    self.axial.set_image(
                        axial_img,
                        int(round(xi_result * axial_img.width() / max(1, axial_shape[1]))),
                        int(round(yi_result * axial_img.height() / max(1, axial_shape[0]))),
                        f"Slice {zi_result + 1}/{z_result}  {result['mode']} slab={result['slab']}",
                        f"Z={zi_result + 1}",
                    )
                    zi_display = z_result - 1 - zi_result
                    self.coronal.set_image(
                        coronal_img,
                        int(round(xi_result * coronal_img.width() / max(1, coronal_shape[1]))),
                        int(round(zi_display * coronal_img.height() / max(1, coronal_shape[0]))),
                        f"Row {yi_result + 1}/{y_result}  {result['mode']} slab={result['slab']}",
                        f"Y={yi_result + 1}",
                    )
                    self.sagittal.set_image(
                        sagittal_img,
                        int(round(yi_result * sagittal_img.width() / max(1, sagittal_shape[1]))),
                        int(round(zi_display * sagittal_img.height() / max(1, sagittal_shape[0]))),
                        f"Col {xi_result + 1}/{x_result}  {result['mode']} slab={result['slab']}",
                        f"X={xi_result + 1}",
                    )
                    self.axial.index_label.setText(f"{zi_result + 1} / {z_result}")
                    self.coronal.index_label.setText(f"{yi_result + 1} / {y_result}")
                    self.sagittal.index_label.setText(f"{xi_result + 1} / {x_result}")
                except Exception as exc:
                    self.status.setText(f"MPR display update failed: {exc}")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        def failed(message: str) -> None:
            clear_handle()
            if current():
                self.status.setText(f"MPR refresh failed: {message}")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        def cancelled() -> None:
            clear_handle()
            if current() and self._mpr_pending_request is None:
                self.status.setText("MPR refresh cancelled; showing the previous view.")
            if self._mpr_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr_refresh)

        self._mpr_refresh_task = run_background_task(
            self,
            title="Refresh 3D Slicer MPR",
            label="Preparing multiplanar views...",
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
        self.volume_view.set_volume_async(
            self.volume,
            spacing_xyz=spacing,
            scalar_range=self._prepared_min_max,
            **self._vtk_geometry(),
        )
        if not getattr(
            self.volume_view,
            "supports_3d",
            getattr(self.volume_view, "_vtk_ok", False),
        ):
            self.status.setText("MPR ready; no 3D rendering backend is available.")
            if self.mask_volume is not None or self.segment_label_volume is not None:
                self.seg_info.setText("Segmentation loaded; no 3D rendering backend is available.")
        elif not self.volume_view._vtk_ok:
            self.status.setText("MPR ready; the 3D view is using the CPU software renderer.")

    def _on_volume_ready(self) -> None:
        if self._closing:
            return
        if self.segment_label_volume is not None:
            self._queue_segment_surface_update()
        if self.mask_volume is not None:
            self.set_mask(self.mask_volume)

    def _on_3d_status(self, text: str) -> None:
        if not self._closing and text:
            self.status.setText(str(text))

    def _on_mask_surface_ready(self, voxels: int) -> None:
        if self._closing:
            return
        voxel_volume = float(
            getattr(self.geometry, "voxel_volume_mm3", None)
            or self._spacing_col * self._spacing_row * self._slice_spacing
        )
        volume_mm3 = int(voxels) * voxel_volume
        self.seg_info.setText(
            f"Voxels: {int(voxels)}\n"
            f"Volume: {volume_mm3 / 1000.0:.2f} cm³ ({volume_mm3:.0f} mm³)"
        )

    def _on_segment_surfaces_ready(self, segment_count: int, voxels: int) -> None:
        if self._closing:
            return
        voxel_volume = float(
            getattr(self.geometry, "voxel_volume_mm3", None)
            or self._spacing_col * self._spacing_row * self._slice_spacing
        )
        volume_mm3 = int(voxels) * voxel_volume
        self.seg_info.setText(
            f"Visible structures: {int(segment_count)}\n"
            f"Total voxels: {int(voxels)}\n"
            f"Combined volume: {volume_mm3 / 1000.0:.2f} cm³ "
            f"({volume_mm3:.0f} mm³)"
        )

    def set_segments(
        self,
        label_volume: np.ndarray,
        segment_styles: list[dict],
    ) -> None:
        """Set the full label map and render all visible segments in 3D."""
        if self._closing:
            return
        try:
            candidate = np.asarray(label_volume)
            error = self._label_volume_validation_error(candidate)
            styles = [dict(style) for style in segment_styles]
        except (TypeError, ValueError, MemoryError) as exc:
            candidate = None
            styles = []
            error = f"Segment labels could not be read: {exc}"
        if error:
            self.segment_label_volume = None
            self._segment_styles = []
            self._multi_segment_mode = False
            self.volume_view.clear_mask_surface()
            if self.mask_volume is not None and self.volume is not None:
                self.set_mask(self.mask_volume)
            self.seg_info.setText(error)
            self.status.setText(error)
            return
        self.segment_label_volume = candidate
        self._segment_styles = styles
        self._multi_segment_mode = True
        if self.volume is None:
            self.seg_info.setText("Segment labels received; waiting for 3D volume preparation.")
            return
        self._queue_segment_surface_update()

    def _queue_segment_surface_update(self) -> None:
        if self._closing or self.volume is None or self.segment_label_volume is None:
            return
        if not getattr(
            self.volume_view,
            "supports_3d",
            getattr(self.volume_view, "_vtk_ok", False),
        ):
            self.seg_info.setText("3D segment surfaces need an available 3D renderer.")
            return
        spacing = (self._spacing_col, self._spacing_row, self._slice_spacing)
        self.volume_view.set_segment_surfaces_async(
            self.segment_label_volume,
            self._segment_styles,
            spacing_xyz=spacing,
            snapshot_in_worker=True,
            **self._vtk_geometry(),
        )

    def clear_active_mask_overlay(self) -> None:
        """Clear the selected MPR overlay without removing other 3D segments."""
        self.mask_volume = None
        self._active_mask_visible = False
        self.segment_name_label.setText("No segment selected")
        if not self._multi_segment_mode:
            self.volume_view.clear_mask_surface()
        self._refresh_all()

    def set_mask(
        self,
        mask_volume: np.ndarray,
        *,
        name: str | None = None,
        color=None,
        opacity: float | None = None,
        visible: bool | None = None,
    ) -> None:
        """Install the currently selected binary segment in MPR and 3D."""
        try:
            candidate_mask = np.asarray(mask_volume)
            mask_error = self._mask_validation_error(candidate_mask)
        except (TypeError, ValueError, MemoryError) as exc:
            candidate_mask = None
            mask_error = f"Mask could not be read: {exc}"
        if mask_error:
            if mask_volume is self.mask_volume:
                self.mask_volume = None
                self._active_mask_visible = False
                if not self._multi_segment_mode:
                    clear_surface = getattr(self.volume_view, "clear_mask_surface", None)
                    if callable(clear_surface):
                        clear_surface()
                self.segment_name_label.setText("No segment selected")
                self._refresh_all()
            self.seg_info.setText(mask_error)
            self.status.setText(mask_error)
            return
        self.mask_volume = candidate_mask
        if name is not None:
            self._mask_name = str(name or "Selected segment")
        if color is not None:
            self._mask_color_rgb = _color_to_rgb(color)
        if opacity is not None:
            self._mask_opacity = float(np.clip(opacity, 0.0, 1.0))
        if visible is not None:
            self._active_mask_visible = bool(visible)
            if not self._multi_segment_mode:
                self._mask_visible = self._active_mask_visible
        if not self._multi_segment_mode:
            self._active_mask_visible = self._mask_visible
        if hasattr(self, "segment_name_label"):
            self.segment_name_label.setText(self._mask_name)
        if (
            not self._multi_segment_mode
            and hasattr(self.volume_view, "chk_mask")
            and self.volume_view.chk_mask.isChecked() != self._mask_visible
        ):
            self.volume_view.chk_mask.setChecked(self._mask_visible)
        self._refresh_all()
        if self.volume is None:
            self.seg_info.setText("Mask received; waiting for 3D volume preparation.")
            return
        if not getattr(
            self.volume_view,
            "supports_3d",
            getattr(self.volume_view, "_vtk_ok", False),
        ):
            self.seg_info.setText("Mask loaded; no 3D rendering backend is available.")
            return
        if self._multi_segment_mode:
            return
        spacing = (self._spacing_col, self._spacing_row, self._slice_spacing)
        color_float = tuple(float(channel) / 255.0 for channel in self._mask_color_rgb)
        self.seg_info.setText("Updating 3D segmentation surface...")
        self.volume_view.set_mask_surface_async(
            candidate_mask,
            spacing_xyz=spacing,
            color=color_float,
            opacity=self._mask_opacity,
            snapshot_in_worker=True,
            **self._vtk_geometry(),
        )

    def _on_mask_visibility_changed(self, visible: bool) -> None:
        self._mask_visible = bool(visible)
        if not self._multi_segment_mode:
            self._active_mask_visible = self._mask_visible
        self._refresh_all()

    def _on_3d_point_picked(self, patient_x: float, patient_y: float, patient_z: float) -> None:
        """Move linked MPR crosshairs to a picked 3D surface point."""
        if self.volume is None:
            return
        patient = np.asarray([patient_x, patient_y, patient_z], dtype=np.float64)
        try:
            if self.geometry is not None:
                voxel = self.geometry.patient_to_voxel(patient)
                zf, yf, xf = self.geometry.clip_voxel(*voxel)
            else:
                zf = patient_z / max(self._slice_spacing, 1e-8)
                yf = patient_y / max(self._spacing_row, 1e-8)
                xf = patient_x / max(self._spacing_col, 1e-8)
            z, y, x = (int(round(value)) for value in (zf, yf, xf))
            z = max(0, min(self.volume.shape[0] - 1, z))
            y = max(0, min(self.volume.shape[1] - 1, y))
            x = max(0, min(self.volume.shape[2] - 1, x))
        except Exception as exc:
            self.status.setText(f"Could not map 3D point into the MPR volume: {exc}")
            return
        sliders = (self.axial.slider, self.coronal.slider, self.sagittal.slider)
        for slider, value in zip(sliders, (z, y, x), strict=True):
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self._refresh_all()
        structure = "3D segment surface" if self._multi_segment_mode else self._mask_name
        self.status.setText(
            f"{structure} point: voxel z={z}, y={y}, x={x} | "
            f"patient LPS {patient_x:.1f}, {patient_y:.1f}, {patient_z:.1f} mm"
        )

    def clear_mask(self) -> None:
        self.mask_volume = None
        self.segment_label_volume = None
        self._segment_styles = []
        self._multi_segment_mode = False
        self._mask_visible = False
        self._active_mask_visible = False
        self.volume_view.clear_mask_surface()
        if hasattr(self.volume_view, "chk_mask") and self.volume_view.chk_mask.isChecked():
            self.volume_view.chk_mask.setChecked(False)
        self.seg_info.setText("No segmentation mask loaded.\nUse Segmentation window to create one.")
        self.segment_name_label.setText("No segment selected")
        self._refresh_all()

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
