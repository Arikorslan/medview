"""Segmentation window: threshold/region-grow segmentation with 3D preview."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QGridLayout,
    QSizePolicy, QComboBox, QSpinBox, QPushButton, QGroupBox, QFormLayout,
    QFileDialog, QMessageBox, QDoubleSpinBox, QCheckBox, QSplitter, QFrame, QTabWidget, QLineEdit,
)

from ..dicom_loader import DicomImage
from .mpr_dialog import _normalize_to_u8, _np_to_qimage, _estimate_slice_spacing
from ..localization import LocalizationStore
from ..segmentation_model import SegmentationModel, export_surface_mesh_stl, export_surface_mesh_obj, export_labelmap_nifti_like_npz
from ..mpr.volume_geometry import geometry_from_images

try:
    from scipy import ndimage as ndi
    from skimage import measure, morphology
    _SKIMAGE_OK = True
except Exception:
    ndi = None
    measure = None
    morphology = None
    _SKIMAGE_OK = False


class _MaskSliceView(QWidget):
    """Slice view that can display an image + mask overlay and accept seed clicks."""

    seedPicked = Signal(int, int)  # x, y in source coords
    doubleClicked = Signal()
    mousePressed = Signal(int, int)
    mouseReleased = Signal()

    def __init__(self, title: str, color: QColor, parent=None):
        super().__init__(parent)
        self._color = color
        self._pixmap = None
        self._image_size = (0, 0)
        self._display_rect = None
        self._dragging = False
        self._mode = "seed"  # seed | paint | erase

        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        header = QHBoxLayout()
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-weight: 700; color: #d7ecff;")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.hint_label = QLabel("Click to place seed / Double-click maximize")
        self.hint_label.setStyleSheet("color: #7f8a96; font-size: 10px;")
        header.addWidget(self.hint_label)
        layout.addLayout(header)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 220)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setStyleSheet("background: #000; border: 1px solid #243445;")
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        layout.addWidget(self.image_label, 1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        layout.addWidget(self.slider)
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        layout.addWidget(self.info_label)

    def set_mode(self, mode: str) -> None:
        self._mode = mode

    def set_image(self, qimg: QImage, crosshair_x=None, crosshair_y=None, info="") -> None:
        self._image_size = (qimg.width(), qimg.height())
        self._pixmap = QPixmap.fromImage(qimg)
        self.info_label.setText(info)
        self._crosshair_x = crosshair_x
        self._crosshair_y = crosshair_y
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self):
        if not self._pixmap or self._pixmap.isNull():
            self.image_label.clear()
            self._display_rect = None
            return
        target = self.image_label.size()
        scaled = self._pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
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
            p.end()
            scaled = pm

        self.image_label.setPixmap(scaled)

    def eventFilter(self, obj, event):
        if obj is self.image_label:
            et = event.type()
            if et == event.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.doubleClicked.emit()
                return True
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                pt = self._image_point(event)
                if pt is not None:
                    self.mousePressed.emit(pt[0], pt[1])
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseMove and self._dragging:
                pt = self._image_point(event)
                if pt is not None:
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                was_dragging = self._dragging
                self._dragging = False
                if was_dragging:
                    self.mouseReleased.emit()
                return True
        return super().eventFilter(obj, event)

    def _image_point(self, event):
        if not self._display_rect or self._image_size[0] <= 0:
            return None
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        xoff, yoff, dw, dh = self._display_rect
        x = pos.x() - xoff
        y = pos.y() - yoff
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return None
        ix = int(x * self._image_size[0] / max(1, dw))
        iy = int(y * self._image_size[1] / max(1, dh))
        ix = max(0, min(self._image_size[0] - 1, ix))
        iy = max(0, min(self._image_size[1] - 1, iy))
        return (ix, iy)

    def _emit_pick(self, event):
        pt = self._image_point(event)
        if pt is not None:
            self.seedPicked.emit(pt[0], pt[1])


class SegmentationDialog(QWidget):
    """Segmentation workspace for the current series."""

    maskChanged = Signal(object)  # emits mask np.ndarray or None

    def __init__(self, images: list[DicomImage], parent=None, standalone: bool = True):
        if standalone:
            super().__init__(parent, Qt.WindowType.Window)
        else:
            super().__init__(parent)
        self.setWindowTitle("Segmentation — MedView")
        if standalone:
            self.resize(1500, 920)
        self.images = images
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None  # uint8 (z,y,x) active segment (legacy compat)
        self._wc = 40.0
        self._ww = 400.0
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0
        self._maximized_view = None
        self.geometry = None
        self.localization = LocalizationStore()
        self.seg_model: Optional[SegmentationModel] = None
        self._history: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self._history_limit = 30
        self._polygon_points: list[tuple[int,int]] = []  # (x,y) in current slice coords
        self._freehand_points: list[tuple[int,int]] = []  # (col,row) in displayed slice coords
        self._freehand_plane: Optional[str] = None
        self._freehand_slice_index: Optional[int] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # ---- Top toolbar (compact) ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        title = QLabel("Segmentation Workspace")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #e8f3ff;")
        toolbar.addWidget(title)
        toolbar.addSpacing(10)

        toolbar.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Threshold", "Seed Region Growing", "Brush Paint (slice)", "Brush Erase (slice)",
            "3D Brush Paint", "3D Brush Erase", "Freehand Draw (fill)", "Polygon Fill (slice)", "Rectangle Fill (slice)", "Ellipse Fill (slice)"
        ])
        self.mode_combo.setMaximumWidth(170)
        toolbar.addWidget(self.mode_combo)

        toolbar.addWidget(QLabel("Brush:"))
        self.brush_size_spin = QSpinBox(); self.brush_size_spin.setRange(1, 100); self.brush_size_spin.setValue(5)
        self.brush_size_spin.setMaximumWidth(70)
        toolbar.addWidget(self.brush_size_spin)
        self.chk_3d_brush = QCheckBox("3D")
        self.chk_3d_brush.setChecked(False)
        toolbar.addWidget(self.chk_3d_brush)

        toolbar.addSpacing(8)
        toolbar.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "Custom",
            "Skull / Head Bone (CT)",
            "Bone (CT)",
            "Trunk Bone (Thorax/Abd/Pelvis)",
            "Soft Tissue (CT)",
            "Body Contour (CT)",
            "Lung Air (CT)",
            "Angio / Contrast (CT)",
        ])
        self.preset_combo.setMaximumWidth(180)
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        toolbar.addWidget(self.preset_combo)

        toolbar.addSpacing(8)
        self.btn_undo = QPushButton("Undo")
        self.btn_undo.clicked.connect(self._undo_mask)
        toolbar.addWidget(self.btn_undo)
        self.btn_redo = QPushButton("Redo")
        self.btn_redo.clicked.connect(self._redo_mask)
        toolbar.addWidget(self.btn_redo)

        # VTK 3D preview removed for now

        toolbar.addStretch(1)
        self.btn_toggle_left = QPushButton("Tools")
        self.btn_toggle_left.setCheckable(True); self.btn_toggle_left.setChecked(True)
        toolbar.addWidget(self.btn_toggle_left)
        self.btn_toggle_right = QPushButton("Panel")
        self.btn_toggle_right.setCheckable(True); self.btn_toggle_right.setChecked(True)
        toolbar.addWidget(self.btn_toggle_right)
        root.addLayout(toolbar)

        # ---- Main splitter ----
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Left tool panel (tabbed to reduce congestion)
        left_panel = QFrame()
        left_panel.setMinimumWidth(220)
        left_panel.setMaximumWidth(320)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        tool_tabs = QTabWidget()

        # -- Tab: Segment (threshold / region grow) --
        tab_segment = QWidget()
        fseg = QFormLayout(tab_segment)
        fseg.setContentsMargins(8, 8, 8, 8)
        fseg.setSpacing(6)
        self.thr_min = QSpinBox(); self.thr_min.setRange(-5000, 5000); self.thr_min.setValue(200)
        self.thr_max = QSpinBox(); self.thr_max.setRange(-5000, 5000); self.thr_max.setValue(3000)
        fseg.addRow("Threshold min:", self.thr_min)
        fseg.addRow("Threshold max:", self.thr_max)
        self.btn_threshold = QPushButton("Apply Threshold")
        self.btn_threshold.clicked.connect(self._apply_threshold)
        fseg.addRow(self.btn_threshold)

        self.seed_label = QLabel("No seed selected")
        self.seed_label.setWordWrap(True)
        fseg.addRow("Seed:", self.seed_label)
        self.tolerance_spin = QSpinBox(); self.tolerance_spin.setRange(1, 5000); self.tolerance_spin.setValue(150)
        fseg.addRow("Tolerance:", self.tolerance_spin)
        self.btn_region_grow = QPushButton("Grow from Seed")
        self.btn_region_grow.clicked.connect(self._apply_region_grow)
        fseg.addRow(self.btn_region_grow)
        self.btn_watershed = QPushButton("Watershed (seed)")
        self.btn_watershed.clicked.connect(self._apply_watershed)
        fseg.addRow(self.btn_watershed)
        self.btn_active_contour = QPushButton("Active Contour (slice)")
        self.btn_active_contour.clicked.connect(self._apply_active_contour)
        fseg.addRow(self.btn_active_contour)
        self.btn_connected = QPushButton("Connected Components")
        self.btn_connected.clicked.connect(self._apply_connected_components)
        fseg.addRow(self.btn_connected)
        tool_tabs.addTab(tab_segment, "Segment")

        # -- Tab: Refine --
        tab_refine = QWidget()
        fref = QFormLayout(tab_refine)
        fref.setContentsMargins(8, 8, 8, 8)
        fref.setSpacing(6)
        self.btn_fill_holes = QPushButton("Fill Holes")
        self.btn_fill_holes.clicked.connect(self._fill_holes)
        fref.addRow(self.btn_fill_holes)
        row = QHBoxLayout(); self.btn_open = QPushButton("Open"); self.btn_close = QPushButton("Close")
        self.btn_open.clicked.connect(lambda: self._morph("open"))
        self.btn_close.clicked.connect(lambda: self._morph("close"))
        row.addWidget(self.btn_open); row.addWidget(self.btn_close)
        rw = QWidget(); rw.setLayout(row); fref.addRow(rw)
        row2 = QHBoxLayout(); self.btn_dilate = QPushButton("Dilate"); self.btn_erode = QPushButton("Erode")
        self.btn_dilate.clicked.connect(lambda: self._morph("dilate"))
        self.btn_erode.clicked.connect(lambda: self._morph("erode"))
        row2.addWidget(self.btn_dilate); row2.addWidget(self.btn_erode)
        rw2 = QWidget(); rw2.setLayout(row2); fref.addRow(rw2)
        row2b = QHBoxLayout(); self.btn_smooth = QPushButton("Smooth"); self.btn_interp = QPushButton("Interpolate")
        self.btn_smooth.clicked.connect(self._smooth_mask)
        self.btn_interp.clicked.connect(self._interpolate_slices)
        row2b.addWidget(self.btn_smooth); row2b.addWidget(self.btn_interp)
        rw2b = QWidget(); rw2b.setLayout(row2b); fref.addRow(rw2b)
        self.btn_keep_largest = QPushButton("Keep Largest Component")
        self.btn_keep_largest.clicked.connect(self._keep_largest)
        fref.addRow(self.btn_keep_largest)
        self.btn_remove_small = QPushButton("Remove Small Islands")
        self.btn_remove_small.clicked.connect(self._remove_small_islands)
        fref.addRow(self.btn_remove_small)
        self.btn_clear = QPushButton("Clear Mask")
        self.btn_clear.clicked.connect(self._clear_mask)
        fref.addRow(self.btn_clear)
        tool_tabs.addTab(tab_refine, "Refine")

        # -- Tab: Draw help --
        tab_draw = QWidget()
        fdraw = QVBoxLayout(tab_draw)
        fdraw.setContentsMargins(8, 8, 8, 8)
        fdraw.setSpacing(8)
        draw_help = QLabel(
            "Draw tools use the Mode selector in the toolbar.\n\n"
            "• Brush Paint/Erase: click/drag on any slice view.\n"
            "• 3D Brush: spherical brush across slices.\n"
            "• Freehand Draw (fill): drag to draw around a lesion, release to fill it.\n"
            "• Rectangle/Ellipse: click 2 points on a slice.\n"
            "• Polygon: click points; click near first point to close/fill.\n\n"
            "Use crosshair by clicking views. Mouse wheel/slider changes slices."
        )
        draw_help.setWordWrap(True)
        draw_help.setStyleSheet("color:#c8d7e6; font-size:11px;")
        fdraw.addWidget(draw_help)
        fdraw.addStretch(1)
        tool_tabs.addTab(tab_draw, "Draw")

        left_layout.addWidget(tool_tabs, 1)
        splitter.addWidget(left_panel)

        # Center: views
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.axial = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
        self.coronal = _MaskSliceView("Coronal (Y)", QColor(255, 210, 80))
        self.sagittal = _MaskSliceView("Sagittal (X)", QColor(120, 255, 140))
        grid.addWidget(self.axial, 0, 0)
        grid.addWidget(self.coronal, 0, 1)
        grid.addWidget(self.sagittal, 1, 0, 1, 2)
        center_layout.addLayout(grid, 1)
        self._grid = grid
        self._view_positions = {
            self.axial: (0, 0, 1, 1),
            self.coronal: (0, 1, 1, 1),
            self.sagittal: (1, 0, 1, 2),
        }

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9fb3c8; padding: 4px;")
        center_layout.addWidget(self.status)
        splitter.addWidget(center)

        # Right panel (tabbed)
        right_panel = QFrame()
        right_panel.setMinimumWidth(240)
        right_panel.setMaximumWidth(340)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_tabs = QTabWidget()

        tab_segments = QWidget()
        fsegs = QFormLayout(tab_segments)
        fsegs.setContentsMargins(8, 8, 8, 8)
        fsegs.setSpacing(6)

        # Quick mark buttons
        quick_row = QHBoxLayout()
        self.btn_mark_tumor = QPushButton("Mark Tumor")
        self.btn_mark_tumor.clicked.connect(lambda: self._quick_new_segment("Tumor", "#FF4D4D"))
        self.btn_mark_lesion = QPushButton("Mark Lesion")
        self.btn_mark_lesion.clicked.connect(lambda: self._quick_new_segment("Lesion", "#FFA500"))
        quick_row.addWidget(self.btn_mark_tumor); quick_row.addWidget(self.btn_mark_lesion)
        qw = QWidget(); qw.setLayout(quick_row); fsegs.addRow(qw)

        self.segment_combo = QComboBox()
        self.segment_combo.currentIndexChanged.connect(self._on_segment_changed)
        fsegs.addRow("Active segment:", self.segment_combo)

        seg_btn_row = QHBoxLayout()
        self.btn_add_segment = QPushButton("Add")
        self.btn_add_segment.clicked.connect(self._add_segment)
        self.btn_remove_segment = QPushButton("Remove")
        self.btn_remove_segment.clicked.connect(self._remove_segment)
        seg_btn_row.addWidget(self.btn_add_segment); seg_btn_row.addWidget(self.btn_remove_segment)
        sw = QWidget(); sw.setLayout(seg_btn_row); fsegs.addRow(sw)

        self.segment_name_edit = QLineEdit()
        self.segment_name_edit.setPlaceholderText("Segment name (e.g. Tumor)")
        fsegs.addRow("Name:", self.segment_name_edit)
        self.segment_color_combo = QComboBox()
        self.segment_color_combo.addItems(["Red (#FF4D4D)", "Orange (#FFA500)", "Yellow (#FFD166)", "Green (#3DDC97)", "Cyan (#35D0D6)", "Blue (#4EA1FF)", "Purple (#B388FF)", "Pink (#FF7EB6)"])
        fsegs.addRow("Color:", self.segment_color_combo)
        self.btn_apply_segment_style = QPushButton("Apply Name/Color")
        self.btn_apply_segment_style.clicked.connect(self._apply_segment_style)
        fsegs.addRow(self.btn_apply_segment_style)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal); self.opacity_slider.setRange(0,100); self.opacity_slider.setValue(40)
        self.opacity_slider.valueChanged.connect(self._refresh_all)
        fsegs.addRow("Overlay opacity:", self.opacity_slider)

        self.stats_label = QLabel("Mask: empty")
        self.stats_label.setWordWrap(True)
        fsegs.addRow(self.stats_label)
        self.btn_segment_stats = QPushButton("Compute Segment Stats")
        self.btn_segment_stats.clicked.connect(self._show_segment_stats)
        fsegs.addRow(self.btn_segment_stats)
        right_tabs.addTab(tab_segments, "Segments")

        tab_loc = QWidget()
        floc = QFormLayout(tab_loc)
        floc.setContentsMargins(8, 8, 8, 8)
        floc.setSpacing(6)
        self.coord_label = QLabel("Cursor: -")
        self.coord_label.setWordWrap(True)
        floc.addRow(self.coord_label)
        self.landmark_list = QComboBox()
        floc.addRow("Landmarks:", self.landmark_list)
        lm_row = QHBoxLayout()
        self.btn_add_landmark = QPushButton("Add Landmark")
        self.btn_add_landmark.clicked.connect(self._add_landmark_at_crosshair)
        self.btn_export_landmarks = QPushButton("Export")
        self.btn_export_landmarks.clicked.connect(self._export_landmarks)
        lm_row.addWidget(self.btn_add_landmark); lm_row.addWidget(self.btn_export_landmarks)
        lw = QWidget(); lw.setLayout(lm_row); floc.addRow(lw)
        right_tabs.addTab(tab_loc, "Localise")

        tab_export = QWidget()
        fexp = QFormLayout(tab_export)
        fexp.setContentsMargins(8, 8, 8, 8)
        fexp.setSpacing(6)
        self.btn_export_mask = QPushButton("Export Mask (.npy)")
        self.btn_export_mask.clicked.connect(self._export_mask)
        fexp.addRow(self.btn_export_mask)
        self.btn_export_labels = QPushButton("Export Labels+Meta")
        self.btn_export_labels.clicked.connect(self._export_labels_bundle)
        fexp.addRow(self.btn_export_labels)
        self.btn_export_stl = QPushButton("Export Surface (STL/OBJ/PLY/VTK)")
        self.btn_export_stl.clicked.connect(self._export_surface)
        fexp.addRow(self.btn_export_stl)
        right_tabs.addTab(tab_export, "Export")

        right_layout.addWidget(right_tabs, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([260, 900, 280])

        # toggle handlers
        self.btn_toggle_left.toggled.connect(left_panel.setVisible)
        self.btn_toggle_right.toggled.connect(right_panel.setVisible)

        self._left_panel = left_panel
        self._right_panel = right_panel
        self._seed = None  # (z,y,x)
        self._build_volume()
        self._wire()
        self._refresh_all()
        self._apply_style()

    def _apply_style(self):
        self.setStyleSheet("""
            QWidget { background-color: #11161c; color: #dce7f2; font-size: 12px; }
            QLabel { background: transparent; }
            QSlider::groove:horizontal { height: 5px; background: #344454; border-radius: 2px; }
            QSlider::handle:horizontal { background: #d7ecff; border: 2px solid #4ea1ff; width: 12px; margin: -5px 0; border-radius: 7px; }
            QComboBox, QSpinBox, QDoubleSpinBox { background: #0f141a; color: #dce7f2; border: 1px solid #344454; border-radius: 4px; padding: 4px 6px; }
            QPushButton { background: #1f2b38; color: #e4eef8; border: 1px solid #3a4f66; border-radius: 4px; padding: 6px 10px; }
            QPushButton:hover { background: #2a3a4d; border-color: #5ea8f0; }
        """)

    # ------------------------------------------------------------------ segment model helpers
    def _sync_segment_combo(self):
        if not hasattr(self, 'segment_combo'):
            return
        self.segment_combo.blockSignals(True)
        self.segment_combo.clear()
        if self.seg_model is None:
            self.segment_combo.addItem("(no segment)", 0)
        else:
            for label, seg in sorted(self.seg_model.segments.items()):
                self.segment_combo.addItem(f"{label}: {seg.name}", label)
            # select active
            idx = self.segment_combo.findData(self.seg_model.active_label)
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
        self.segment_combo.blockSignals(False)
        self._sync_segment_style_fields()

    def _sync_segment_style_fields(self):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        if hasattr(self, 'segment_name_edit'):
            self.segment_name_edit.blockSignals(True)
            self.segment_name_edit.setText(seg.name)
            self.segment_name_edit.blockSignals(False)
        if hasattr(self, 'segment_color_combo'):
            # try to select matching color
            target = (seg.color or '').upper()
            for i in range(self.segment_color_combo.count()):
                if target and target in self.segment_color_combo.itemText(i).upper():
                    self.segment_color_combo.setCurrentIndex(i)
                    break

    def _on_segment_changed(self, _index: int):
        if self.seg_model is None:
            return
        label = self.segment_combo.currentData()
        if label is None:
            return
        # save current active mask into model before switching
        self._sync_mask_to_model()
        self.seg_model.set_active(int(label))
        self._sync_mask_from_model()
        self._sync_segment_style_fields()
        self._refresh_all()

    def _add_segment(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        seg = self.seg_model.add_segment()
        self._sync_segment_combo()
        idx = self.segment_combo.findData(seg.label)
        if idx >= 0:
            self.segment_combo.setCurrentIndex(idx)
        self._sync_mask_from_model()
        self._refresh_all()

    def _quick_new_segment(self, base_name: str, color: str):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        # find unique name
        existing = {s.name.lower() for s in self.seg_model.segments.values()}
        name = base_name
        n = 1
        while name.lower() in existing:
            n += 1
            name = f"{base_name} {n}"
        seg = self.seg_model.add_segment(name=name, color=color)
        self._sync_segment_combo()
        idx = self.segment_combo.findData(seg.label)
        if idx >= 0:
            self.segment_combo.setCurrentIndex(idx)
        self._sync_mask_from_model()
        # set mode to brush paint for convenience
        try:
            self.mode_combo.setCurrentText("Brush Paint (slice)")
        except Exception:
            pass
        self.status.setText(f"Active segment: {seg.name}. Draw on the scan to mark it (brush/shape tools).")
        self._refresh_all()

    def _apply_segment_style(self):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        name = self.segment_name_edit.text().strip() if hasattr(self, 'segment_name_edit') else ''
        if name:
            seg.name = name
        if hasattr(self, 'segment_color_combo'):
            text = self.segment_color_combo.currentText()
            # extract #RRGGBB
            if '#' in text:
                color = text.split('#')[-1].split(')')[0].strip()
                if len(color) == 6:
                    seg.color = '#' + color
        self._sync_segment_combo()
        self._refresh_all()
        self.status.setText(f"Updated segment: {seg.name} ({seg.color})")

    def _remove_segment(self):
        if self.seg_model is None:
            return
        label = self.seg_model.active_label
        self.seg_model.remove_segment(label)
        self._sync_segment_combo()
        self._sync_mask_from_model()
        self._refresh_all()
        self.maskChanged.emit(self.mask)

    def _sync_mask_to_model(self):
        if self.seg_model is None or self.mask is None:
            return
        try:
            lbl = self.seg_model.ensure_active()
            m = np.asarray(self.mask) > 0
            if m.shape == self.seg_model.labels.shape:
                self.seg_model.labels[self.seg_model.labels == lbl] = 0
                self.seg_model.labels[m] = lbl
        except Exception:
            pass

    def _sync_mask_from_model(self):
        if self.seg_model is None:
            return
        try:
            self.mask = self.seg_model.active_mask().astype(np.uint8)
        except Exception:
            pass

    def _active_label_value(self) -> int:
        if self.seg_model is None:
            return 1
        return int(self.seg_model.ensure_active())

    def _show_segment_stats(self):
        if self.seg_model is None or self.volume is None:
            return
        self._sync_mask_to_model()
        lines = []
        for st in self.seg_model.all_stats(volume_zyx=self.volume, geometry=self.geometry):
            lines.append(f"[{st.label}] {st.name}")
            lines.append(f"  Voxels: {st.voxel_count}")
            lines.append(f"  Volume: {st.volume_mm3:.2f} mm³ ({st.volume_cm3:.3f} cm³)")
            if st.surface_area_mm2 is not None:
                lines.append(f"  Surface area: {st.surface_area_mm2:.2f} mm²")
            if st.bbox_size_mm_zyx:
                z,y,x = st.bbox_size_mm_zyx
                lines.append(f"  BBox size (z,y,x mm): {z:.2f}, {y:.2f}, {x:.2f}")
            if st.centroid_patient_xyz:
                px,py,pz = st.centroid_patient_xyz
                lines.append(f"  Centroid patient (LPS mm): {px:.2f}, {py:.2f}, {pz:.2f}")
            if st.intensity_mean is not None:
                lines.append(f"  Intensity: mean {st.intensity_mean:.2f}, min {st.intensity_min:.2f}, max {st.intensity_max:.2f}, std {st.intensity_std:.2f}")
            lines.append("")
        if not lines:
            lines = ["No segments."]
        QMessageBox.information(self, "Segment Statistics", "\n".join(lines))

    def _export_surface(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        label = self._active_label_value()
        mask = self.seg_model.mask_for_label(label)
        if not np.any(mask):
            QMessageBox.information(self, "Export surface", "Active segment is empty.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export surface mesh", f"segment_{label}.stl", "STL (*.stl);;OBJ (*.obj);;PLY (*.ply);;VTK (*.vtk)")
        if not path:
            return
        try:
            from ..segmentation_model import export_surface_mesh_ply, export_surface_mesh_vtk
            lp = path.lower()
            if lp.endswith('.obj') or 'OBJ' in selected:
                info = export_surface_mesh_obj(path, mask, geometry=self.geometry)
            elif lp.endswith('.ply') or 'PLY' in selected:
                info = export_surface_mesh_ply(path, mask, geometry=self.geometry)
            elif lp.endswith('.vtk') or 'VTK' in selected:
                info = export_surface_mesh_vtk(path, mask, geometry=self.geometry)
            else:
                info = export_surface_mesh_stl(path, mask, geometry=self.geometry)
            QMessageBox.information(self, "Surface exported", f"Saved: {path}\nTriangles: {info.get('triangles')}\nVertices: {info.get('vertices')}")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def _export_labels_bundle(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        path, _ = QFileDialog.getSaveFileName(self, "Export labels (.npy)", "segmentation_labels.npy", "NumPy mask (*.npy)")
        if not path:
            return
        try:
            self.seg_model.save_mask_npy(path)
            meta_path = str(path) + ".json"
            self.seg_model.save_metadata_json(meta_path)
            stats_path = str(path) + ".stats.json"
            self.seg_model.save_stats_json(stats_path, volume_zyx=self.volume, geometry=self.geometry)
            # also export npz bundle
            npz_path = str(path) + ".npz"
            export_labelmap_nifti_like_npz(npz_path, self.seg_model.labels, geometry=self.geometry, metadata=self.seg_model.to_metadata())
            QMessageBox.information(self, "Labels exported", f"Saved:\n{path}\n{meta_path}\n{stats_path}\n{npz_path}")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def _add_landmark_at_crosshair(self):
        if self.volume is None:
            return
        z = int(self.axial.slider.value())
        y = int(self.coronal.slider.value())
        x = int(self.sagittal.slider.value())
        patient = [0.0, 0.0, 0.0]
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                patient = [float(p[0]), float(p[1]), float(p[2])]
            except Exception:
                pass
        name = f"Landmark {len(self.localization.landmarks) + 1}"
        lm = self.localization.add_landmark(name=name, patient_xyz=patient, voxel_zyx=[z, y, x], category="User")
        if hasattr(self, 'landmark_list'):
            self.landmark_list.addItem(f"{lm.landmark_id}: {lm.name} ({patient[0]:.1f},{patient[1]:.1f},{patient[2]:.1f})", lm.landmark_id)
        self.status.setText(f"Added {lm.landmark_id} at patient LPS ({patient[0]:.1f},{patient[1]:.1f},{patient[2]:.1f}) mm, voxel (z={z},y={y},x={x})")

    def _export_landmarks(self):
        if not self.localization.landmarks and not self.localization.lesions:
            QMessageBox.information(self, "Export landmarks", "No landmarks to export.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export landmarks", "landmarks.json", "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        try:
            if path.lower().endswith('.csv') or 'CSV' in selected:
                self.localization.export_csv(path)
            else:
                self.localization.save_json(path)
            QMessageBox.information(self, "Landmarks exported", f"Saved: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def _update_coord_label(self, z: int, y: int, x: int):
        if not hasattr(self, 'coord_label'):
            return
        text = f"Voxel: z={z}, y={y}, x={x}"
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                text += f"\nPatient LPS mm: {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}"
            except Exception:
                pass
        if self.volume is not None and 0 <= z < self.volume.shape[0] and 0 <= y < self.volume.shape[1] and 0 <= x < self.volume.shape[2]:
            try:
                text += f"\nValue: {float(self.volume[z,y,x]):.2f}"
            except Exception:
                pass
        self.coord_label.setText(text)

    def _build_volume(self):
        imgs = [im for im in self.images if im.modality_pixels is not None and im.modality_pixels.ndim == 2]
        if not imgs:
            self.status.setText("No suitable images to build a volume.")
            return
        rows, cols = imgs[0].rows, imgs[0].cols
        filtered = [im for im in imgs if im.rows == rows and im.cols == cols]
        if len(filtered) < 2:
            self.status.setText("Need at least 2 slices.")
            if filtered:
                self.volume = filtered[0].modality_pixels[np.newaxis, :, :]
            return
        def key(im: DicomImage):
            loc = im.slice_location if im.slice_location is not None else float("inf")
            inst = im.instance_number if im.instance_number is not None else 10**9
            return (loc, inst)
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

        z, y, x = self.volume.shape
        self.axial.slider.setRange(0, z - 1); self.axial.slider.setValue(z // 2)
        self.coronal.slider.setRange(0, y - 1); self.coronal.slider.setValue(y // 2)
        self.sagittal.slider.setRange(0, x - 1); self.sagittal.slider.setValue(x // 2)
        self.status.setText(f"Volume {z}x{y}x{x} loaded. Click on a view to set seed. Double-click to maximize.")

        # Geometry + segmentation model
        try:
            self.geometry = geometry_from_images(filtered)
        except Exception:
            self.geometry = None
        try:
            self.seg_model = SegmentationModel((z, y, x))
            self._sync_segment_combo()
        except Exception:
            self.seg_model = None

    def _wire(self):
        self.axial.slider.valueChanged.connect(self._refresh_all)
        self.coronal.slider.valueChanged.connect(self._refresh_all)
        self.sagittal.slider.valueChanged.connect(self._refresh_all)
        self.axial.seedPicked.connect(self._on_axial_pick)
        self.coronal.seedPicked.connect(self._on_coronal_pick)
        self.sagittal.seedPicked.connect(self._on_sagittal_pick)
        self.axial.doubleClicked.connect(lambda: self._toggle_maximize(self.axial))
        self.coronal.doubleClicked.connect(lambda: self._toggle_maximize(self.coronal))
        self.sagittal.doubleClicked.connect(lambda: self._toggle_maximize(self.sagittal))
        self.axial.mousePressed.connect(lambda _x, _y: self._start_freehand('axial'))
        self.coronal.mousePressed.connect(lambda _x, _y: self._start_freehand('coronal'))
        self.sagittal.mousePressed.connect(lambda _x, _y: self._start_freehand('sagittal'))
        self.axial.mouseReleased.connect(lambda: self._finalize_freehand('axial'))
        self.coronal.mouseReleased.connect(lambda: self._finalize_freehand('coronal'))
        self.sagittal.mouseReleased.connect(lambda: self._finalize_freehand('sagittal'))
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)

    def _on_mode_changed(self, _mode: str):
        self._polygon_points = []
        self._freehand_points = []
        self._freehand_plane = None
        self._freehand_slice_index = None
        mode = self.mode_combo.currentText()
        if "Freehand" in mode:
            self.status.setText("Freehand draw: press and drag on any slice view to draw around a lesion, then release to fill the contour with the active segment color.")
        elif "Polygon" in mode:
            self.status.setText("Polygon mode: click points on axial slice; click near the first point (or place 20 points) to close/fill.")
        elif "Rectangle" in mode or "Ellipse" in mode:
            self.status.setText(f"{mode}: click 2 corners on the axial slice.")
        elif "Brush" in mode:
            self.status.setText(f"{mode}: drag/click to paint. Radius = Brush radius. 3D brush uses a sphere.")

    def _toggle_maximize(self, view):
        if self._maximized_view is view:
            self._maximized_view = None
            for v, (r, c, rs, cs) in self._view_positions.items():
                self._grid.removeWidget(v)
                self._grid.addWidget(v, r, c, rs, cs)
                v.setVisible(True)
                v.hint_label.setText("Click to place seed / Double-click maximize")
        else:
            self._maximized_view = view
            for v, (r, c, rs, cs) in self._view_positions.items():
                if v is view:
                    self._grid.removeWidget(v)
                    self._grid.addWidget(v, 0, 0, 2, 2)
                    v.setVisible(True)
                    v.hint_label.setText("Double-click to restore")
                else:
                    v.setVisible(False)
        self._refresh_all()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._maximized_view is not None:
            self._toggle_maximize(self._maximized_view)
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_axial_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        zi = self.axial.slider.value()
        self._seed = (zi, max(0,min(y_dim-1,y)), max(0,min(x_dim-1,x)))
        if self._record_freehand_point('axial', x, y):
            return
        self.sagittal.slider.setValue(self._seed[2])
        self.coronal.slider.setValue(self._seed[1])
        self._update_seed_label()
        self._maybe_brush(self._seed)

    def _on_coronal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        zi_display = max(0, min(z-1, y))
        zi = (z - 1 - zi_display)
        xi = max(0, min(x_dim-1, x))
        yi = self.coronal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('coronal', x, y):
            return
        self.axial.slider.setValue(zi)
        self.sagittal.slider.setValue(xi)
        self._update_seed_label()
        self._maybe_brush(self._seed)

    def _on_sagittal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        zi_display = max(0, min(z-1, y))
        zi = (z - 1 - zi_display)
        yi = max(0, min(y_dim-1, x))
        xi = self.sagittal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('sagittal', x, y):
            return
        self.axial.slider.setValue(zi)
        self.coronal.slider.setValue(yi)
        self._update_seed_label()
        self._maybe_brush(self._seed)

    def _update_seed_label(self):
        if self._seed is None:
            self.seed_label.setText("No seed selected")
            return
        z,y,x = self._seed
        val = float(self.volume[z,y,x]) if self.volume is not None else 0
        self.seed_label.setText(f"Seed (z,y,x)=({z},{y},{x})  value={val:.0f}")

    def _maybe_brush(self, seed):
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            # shape tools handled on click
            self._maybe_shape_tool(seed)
            return
        if self.volume is None:
            return
        if self.mask is None:
            self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        z, y, x = seed
        r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
        use_3d = ("3D" in mode) or (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked() and 'Brush' in mode)
        if use_3d:
            z0, z1 = max(0, z - r), min(self.volume.shape[0], z + r + 1)
        else:
            z0, z1 = z, z + 1
        y0, y1 = max(0, y - r), min(self.volume.shape[1], y + r + 1)
        x0, x1 = max(0, x - r), min(self.volume.shape[2], x + r + 1)
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        if use_3d:
            d2 = ((zz - z) ** 2) + ((yy - y) ** 2) + ((xx - x) ** 2)
            region = d2 <= r * r
        else:
            d2 = ((yy - y) ** 2) + ((xx - x) ** 2)
            region = d2 <= r * r
            if region.shape[0] != (z1 - z0):
                region = np.broadcast_to(region, (z1 - z0, y1 - y0, x1 - x0))
        # Avoid pushing full-mask history on every mouse-move during brush drag.
        import time as _time
        now = _time.time()
        last = getattr(self, '_last_brush_history_t', 0.0)
        if now - last > 0.75:
            self._push_history()
            self._last_brush_history_t = now
        if "Paint" in mode:
            self.mask[z0:z1, y0:y1, x0:x1][region] = 1
        else:
            self.mask[z0:z1, y0:y1, x0:x1][region] = 0
        self._update_stats()
        self._refresh_all()
        self.maskChanged.emit(self.mask)

    def _start_freehand(self, plane: str):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            self._freehand_points = []
            self._freehand_plane = None
            self._freehand_slice_index = None
            return
        if self.volume is None:
            return
        self._freehand_points = []
        self._freehand_plane = plane
        if plane == 'axial':
            self._freehand_slice_index = int(self.axial.slider.value())
        elif plane == 'coronal':
            self._freehand_slice_index = int(self.coronal.slider.value())
        else:
            self._freehand_slice_index = int(self.sagittal.slider.value())

    def _record_freehand_point(self, plane: str, col: int, row: int):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            return False
        if self._freehand_plane != plane:
            return False
        pt = (int(col), int(row))
        if not self._freehand_points:
            self._freehand_points.append(pt)
            return True
        last = self._freehand_points[-1]
        dx = pt[0] - last[0]
        dy = pt[1] - last[1]
        dist = max(abs(dx), abs(dy))
        if dist <= 1:
            if pt != last:
                self._freehand_points.append(pt)
            return True
        # Interpolate dense points for a smooth contour
        steps = int(dist)
        for i in range(1, steps + 1):
            tt = i / float(steps)
            ip = (int(round(last[0] + dx * tt)), int(round(last[1] + dy * tt)))
            if not self._freehand_points or self._freehand_points[-1] != ip:
                self._freehand_points.append(ip)
        # lightweight status feedback (throttled)
        n = len(self._freehand_points)
        if n % 25 == 0:
            try:
                self.status.setText(f"Freehand drawing... {n} points (release mouse to fill)")
            except Exception:
                pass
        return True

    def _finalize_freehand(self, plane: str):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            return
        if self._freehand_plane != plane:
            return
        pts = self._freehand_points
        self._freehand_points = []
        if self.volume is None or len(pts) < 3:
            self.status.setText("Freehand: draw a larger closed shape (need at least 3 points).")
            return
        if self.mask is None:
            self.mask = np.zeros_like(self.volume, dtype=np.uint8)

        zdim, ydim, xdim = self.volume.shape
        plane_name = self._freehand_plane
        idx = int(self._freehand_slice_index) if self._freehand_slice_index is not None else 0

        # Determine 2D slice shape and map points to mask coordinates
        if plane_name == 'axial':
            idx = max(0, min(zdim - 1, idx))
            slice_shape = (ydim, xdim)
            # displayed == mask[idx,:,:], point (col=x,row=y)
            rr_in = [max(0, min(ydim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(xdim - 1, p[0])) for p in pts]
        elif plane_name == 'coronal':
            idx = max(0, min(ydim - 1, idx))
            slice_shape = (zdim, xdim)
            # displayed == mask[::-1, idx, :] shape (z, x); row=y_display => z = zdim-1-y_display
            rr_in = [max(0, min(zdim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(xdim - 1, p[0])) for p in pts]
        else:  # sagittal
            idx = max(0, min(xdim - 1, idx))
            slice_shape = (zdim, ydim)
            # displayed == mask[::-1, :, idx] shape (z, y); row=y_display => z = zdim-1-y_display, col=>y
            rr_in = [max(0, min(zdim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(ydim - 1, p[0])) for p in pts]

        try:
            from skimage.draw import polygon as sk_polygon
            # Smooth contour slightly for a cleaner fill (dense points are already interpolated).
            rr_arr = np.array(rr_in, dtype=np.float32)
            cc_arr = np.array(cc_in, dtype=np.float32)
            if len(rr_arr) >= 7:
                # simple circular moving average
                k = 3  # window radius
                kernel = np.ones(2 * k + 1, dtype=np.float32)
                kernel /= kernel.sum()
                rr_pad = np.concatenate([rr_arr[-k:], rr_arr, rr_arr[:k]])
                cc_pad = np.concatenate([cc_arr[-k:], cc_arr, cc_arr[:k]])
                rr_s = np.convolve(rr_pad, kernel, mode='same')[k:-k]
                cc_s = np.convolve(cc_pad, kernel, mode='same')[k:-k]
                rr_arr, cc_arr = rr_s, cc_s
            rr, cc = sk_polygon(rr_arr, cc_arr, shape=slice_shape)
            self._push_history()
            if plane_name == 'axial':
                self.mask[idx, rr, cc] = 1
            elif plane_name == 'coronal':
                # displayed row r corresponds to z = zdim-1-r
                zz = (zdim - 1 - rr).astype(np.intp)
                valid = (zz >= 0) & (zz < zdim)
                self.mask[zz[valid], idx, cc[valid]] = 1
            else:
                zz = (zdim - 1 - rr).astype(np.intp)
                valid = (zz >= 0) & (zz < zdim)
                self.mask[zz[valid], cc[valid], idx] = 1
            self._update_stats()
            self._refresh_all()
            self.maskChanged.emit(self.mask)
            self.status.setText(f"Freehand contour filled on {plane_name} slice ({len(pts)} points).")
        except Exception as e:
            self.status.setText(f"Freehand fill failed: {e}")
        finally:
            self._freehand_plane = None
            self._freehand_slice_index = None

    def _maybe_shape_tool(self, seed):
        mode = self.mode_combo.currentText()
        if mode not in ("Polygon Fill (slice)", "Rectangle Fill (slice)", "Ellipse Fill (slice)"):
            return
        if self.volume is None:
            return
        if self.mask is None:
            self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        z, y, x = seed
        # axial-slice shape workflow (uses x,y image coords and current axial z)
        self._polygon_points.append((int(x), int(y)))
        self.status.setText(f"{mode}: point {len(self._polygon_points)} added (x={x}, y={y}, z={z}). Rectangle/Ellipse need 2 points; Polygon closes when you click near first point.")
        if mode == "Rectangle Fill (slice)" and len(self._polygon_points) == 2:
            (x0, y0), (x1, y1) = self._polygon_points
            x0, x1 = sorted([max(0, x0), min(self.volume.shape[2] - 1, x1)])
            y0, y1 = sorted([max(0, y0), min(self.volume.shape[1] - 1, y1)])
            self._push_history()
            self.mask[z, y0:y1 + 1, x0:x1 + 1] = 1
            self._polygon_points.clear()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText("Rectangle filled on current axial slice.")
        elif mode == "Ellipse Fill (slice)" and len(self._polygon_points) == 2:
            (x0, y0), (x1, y1) = self._polygon_points
            x0, x1 = sorted([x0, x1]); y0, y1 = sorted([y0, y1])
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx = max(1.0, (x1 - x0) / 2.0); ry = max(1.0, (y1 - y0) / 2.0)
            yy, xx = np.ogrid[0:self.volume.shape[1], 0:self.volume.shape[2]]
            region = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            self._push_history()
            self.mask[z][region] = 1
            self._polygon_points.clear()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText("Ellipse filled on current axial slice.")
        elif mode == "Polygon Fill (slice)" and len(self._polygon_points) >= 3:
            pts = self._polygon_points
            x_first, y_first = pts[0]
            x_last, y_last = pts[-1]
            dist = ((x_first - x_last) ** 2 + (y_first - y_last) ** 2) ** 0.5
            if dist < 8 or len(pts) >= 20:
                try:
                    from skimage.draw import polygon as sk_polygon
                    rr, cc = sk_polygon([p[1] for p in pts], [p[0] for p in pts], shape=self.volume[z].shape)
                    self._push_history()
                    self.mask[z, rr, cc] = 1
                    self.status.setText(f"Polygon filled on current axial slice ({len(pts)} points).")
                except Exception as e:
                    self.status.setText(f"Polygon fill failed: {e}")
                self._polygon_points.clear()
                self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_preset(self, name: str):
        name = (name or "").lower()
        if "skull" in name or "head bone" in name:
            self.thr_min.setValue(250); self.thr_max.setValue(3071)
        elif "trunk bone" in name:
            self.thr_min.setValue(200); self.thr_max.setValue(3071)
        elif "bone" in name:
            self.thr_min.setValue(200); self.thr_max.setValue(3071)
        elif "body contour" in name:
            self.thr_min.setValue(-500); self.thr_max.setValue(3071)
        elif "soft" in name:
            self.thr_min.setValue(-150); self.thr_max.setValue(250)
        elif "lung" in name:
            self.thr_min.setValue(-1000); self.thr_max.setValue(-400)
        elif "angio" in name or "contrast" in name:
            self.thr_min.setValue(150); self.thr_max.setValue(900)

    def _ensure_mask(self):
        if self.volume is None:
            return False
        if self.mask is None:
            self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        return True

    def _push_history(self):
        if self.mask is None:
            if self.volume is None:
                return
            # save empty baseline
            self._history.append(np.zeros_like(self.volume, dtype=np.uint8))
        else:
            self._history.append(self.mask.copy())
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]
        self._redo.clear()

    def _undo_mask(self):
        if not self._history or self.mask is None:
            return
        self._redo.append(self.mask.copy())
        self.mask = self._history.pop()
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _redo_mask(self):
        if not self._redo or self.mask is None:
            return
        self._history.append(self.mask.copy())
        self.mask = self._redo.pop()
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_threshold(self):
        if self.volume is None:
            return
        self._push_history()
        lo = int(self.thr_min.value())
        hi = int(self.thr_max.value())
        self.mask = ((self.volume >= lo) & (self.volume <= hi)).astype(np.uint8)
        self._update_stats()
        self._refresh_all()
        self.maskChanged.emit(self.mask)
        self.status.setText(f"Threshold mask applied: [{lo}, {hi}]")

    def _apply_region_grow(self):
        if self.volume is None or self._seed is None:
            QMessageBox.information(self, "Seed required", "Click on a slice to select a seed point first.")
            return
        if not _SKIMAGE_OK:
            QMessageBox.warning(self, "Missing dependency", "scikit-image/scipy is required for region growing.")
            return
        z,y,x = self._seed
        seed_val = float(self.volume[z,y,x])
        tol = float(self.tolerance_spin.value())
        lo = seed_val - tol
        hi = seed_val + tol
        # constrain by threshold range too? use tolerance around seed
        condition = (self.volume >= lo) & (self.volume <= hi)
        self._push_history()
        # connected component from seed
        labeled, n = ndi.label(condition)
        label_at_seed = labeled[z,y,x]
        if label_at_seed == 0:
            # seed not in condition, fallback to simple threshold around seed
            self.mask = condition.astype(np.uint8)
        else:
            self.mask = (labeled == label_at_seed).astype(np.uint8)
        self._update_stats()
        self._refresh_all()
        self.maskChanged.emit(self.mask)
        self.status.setText(f"Region growing done (seed={seed_val:.0f}, tol=±{tol:.0f}).")

    def _fill_holes(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        # fill holes slice by slice for stability/memory
        out = np.zeros_like(self.mask)
        for i in range(self.mask.shape[0]):
            out[i] = ndi.binary_fill_holes(self.mask[i]).astype(np.uint8)
        # also 3D fill
        out = ndi.binary_fill_holes(out).astype(np.uint8)
        self.mask = out
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _morph(self, kind: str):
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        from skimage.morphology import ball, binary_opening, binary_closing, binary_dilation, binary_erosion
        selem = ball(1)
        m = self.mask.astype(bool)
        if kind == "open":
            self.mask = binary_opening(m, selem).astype(np.uint8)
        elif kind == "close":
            self.mask = binary_closing(m, selem).astype(np.uint8)
        elif kind == "dilate":
            self.mask = binary_dilation(m, selem).astype(np.uint8)
        elif kind == "erode":
            self.mask = binary_erosion(m, selem).astype(np.uint8)
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _remove_small_islands(self, min_size: int = 500) -> None:
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        try:
            from skimage.morphology import remove_small_objects
            cleaned = remove_small_objects(self.mask.astype(bool), min_size=min_size)
            self.mask = cleaned.astype(np.uint8)
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText(f"Removed small islands (< {min_size} voxels).")
        except Exception as e:
            self.status.setText(f"Remove small islands failed: {e}")

    def _keep_largest(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        labeled, n = ndi.label(self.mask)
        if n == 0:
            return
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest = int(np.argmax(counts))
        self.mask = (labeled == largest).astype(np.uint8)
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _clear_mask(self):
        if self.volume is None:
            return
        self._push_history()
        self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _update_stats(self):
        if self.mask is None or self.volume is None:
            self.stats_label.setText("Mask: empty")
            return
        vox = int(np.count_nonzero(self.mask))
        total = int(self.mask.size)
        vol_mm3 = vox * self._spacing_col * self._spacing_row * self._slice_spacing
        pct = (vox / total * 100.0) if total else 0
        self.stats_label.setText(f"Mask voxels: {vox} ({pct:.2f}%)\nVolume: {vol_mm3:.0f} mm³ ({vol_mm3/1000.0:.2f} cm³)")

    def _export_mask(self):
        if self.mask is None:
            QMessageBox.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Mask", "mask.npy", "NumPy Array (*.npy)")
        if not path:
            return
        try:
            np.save(path, self.mask)
            self.status.setText(f"Mask saved: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def _smooth_mask(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        try:
            from scipy import ndimage as _ndi
            m = self.mask.astype(np.float32)
            m = _ndi.gaussian_filter(m, sigma=1.0)
            self.mask = (m > 0.5).astype(np.uint8)
            self.status.setText("Mask smoothed.")
        except Exception as e:
            self.status.setText(f"Smooth failed: {e}")
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _interpolate_slices(self):
        # Simple slice interpolation: fill empty slices between segmented slices.
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        try:
            m = self.mask.astype(bool)
            z_indices = [i for i in range(m.shape[0]) if m[i].any()]
            if len(z_indices) < 2:
                self.status.setText("Interpolation needs at least 2 segmented slices.")
                return
            out = m.copy()
            for a, b in zip(z_indices[:-1], z_indices[1:]):
                if b <= a + 1:
                    continue
                for z in range(a + 1, b):
                    t = (z - a) / float(b - a)
                    da = m[a].astype(np.float32)
                    db = m[b].astype(np.float32)
                    blend = (1 - t) * da + t * db
                    out[z] = out[z] | (blend > 0.5)
            self.mask = out.astype(np.uint8)
            self.status.setText("Slice interpolation applied.")
        except Exception as e:
            self.status.setText(f"Interpolation failed: {e}")
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_watershed(self):
        if self.volume is None or self._seed is None:
            QMessageBox.information(self, "Seed required", "Click a seed point inside the target region first.")
            return
        if not _SKIMAGE_OK:
            QMessageBox.warning(self, "Missing dependency", "scikit-image/scipy is required for watershed.")
            return
        try:
            from skimage.segmentation import watershed
            from skimage.filters import sobel
            self._push_history()
            z, y, x = self._seed
            r = 60
            z0, z1 = max(0, z - r), min(self.volume.shape[0], z + r + 1)
            y0, y1 = max(0, y - r), min(self.volume.shape[1], y + r + 1)
            x0, x1 = max(0, x - r), min(self.volume.shape[2], x + r + 1)
            sub = self.volume[z0:z1, y0:y1, x0:x1].astype(np.float32)
            grad = sobel(sub)
            markers = np.zeros(sub.shape, dtype=np.int32)
            sz, sy, sx = z - z0, y - y0, x - x0
            markers[max(0, sz - 2):sz + 3, max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = 1
            markers[0, :, :] = 2; markers[-1, :, :] = 2
            markers[:, 0, :] = 2; markers[:, -1, :] = 2
            markers[:, :, 0] = 2; markers[:, :, -1] = 2
            ws = watershed(grad, markers=markers)
            region = (ws == 1)
            if self.mask is None:
                self.mask = np.zeros_like(self.volume, dtype=np.uint8)
            local = self.mask[z0:z1, y0:y1, x0:x1]
            local[region] = 1
            self.mask[z0:z1, y0:y1, x0:x1] = local
            self.status.setText("Watershed segmentation applied (local ROI).")
        except Exception as e:
            QMessageBox.warning(self, "Watershed failed", str(e))
            return
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_connected_components(self):
        if self.volume is None:
            return
        if self.mask is None:
            self._apply_threshold()
            if self.mask is None:
                return
        if not _SKIMAGE_OK:
            QMessageBox.warning(self, "Missing dependency", "scipy is required for connected components.")
            return
        try:
            from scipy import ndimage as _ndi
            labeled, n = _ndi.label(self.mask)
            if n == 0:
                self.status.setText("No components found.")
                return
            if self._seed is not None:
                z, y, x = self._seed
                lbl = int(labeled[z, y, x])
                if lbl > 0:
                    self._push_history()
                    self.mask = (labeled == lbl).astype(np.uint8)
                    self.status.setText(f"Kept connected component {lbl}/{n} at seed.")
                    self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
                    return
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            self._push_history()
            self.mask = (labeled == largest).astype(np.uint8)
            self.status.setText(f"Kept largest connected component ({largest}/{n}).")
        except Exception as e:
            QMessageBox.warning(self, "Connected components failed", str(e))
            return
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_active_contour(self):
        # Slice-wise active contour (morphological_chan_vese) around seed/ROI.
        if self.volume is None:
            QMessageBox.information(self, "No volume", "Load a volume first.")
            return
        if not _SKIMAGE_OK:
            QMessageBox.warning(self, "Missing dependency", "scikit-image is required for active contour.")
            return
        try:
            from skimage.segmentation import morphological_chan_vese
            z = int(self.axial.slider.value())
            img = self.volume[z].astype(np.float32)
            vmin, vmax = float(np.min(img)), float(np.max(img))
            if vmax - vmin < 1e-6:
                return
            img_n = (img - vmin) / (vmax - vmin)
            init_ls = np.zeros(img.shape, dtype=np.uint8)
            if self._seed is not None and int(self._seed[0]) == z:
                _, sy, sx = self._seed
                yy, xx = np.ogrid[0:img.shape[0], 0:img.shape[1]]
                r = max(10, int(self.brush_size_spin.value()) * 3)
                init_ls[((yy - sy) ** 2 + (xx - sx) ** 2) <= r * r] = 1
            elif self.mask is not None and np.any(self.mask[z]):
                init_ls = (self.mask[z] > 0).astype(np.uint8)
            else:
                cy, cx = img.shape[0] // 2, img.shape[1] // 2
                yy, xx = np.ogrid[0:img.shape[0], 0:img.shape[1]]
                r = min(img.shape) // 6
                init_ls[((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r] = 1
            self._push_history()
            ls = morphological_chan_vese(img_n, num_iter=40, init_level_set=init_ls, smoothing=2)
            if self.mask is None:
                self.mask = np.zeros_like(self.volume, dtype=np.uint8)
            self.mask[z] = (ls > 0).astype(np.uint8)
            self.status.setText(f"Active contour applied on axial slice {z + 1}.")
        except Exception as e:
            QMessageBox.warning(self, "Active contour failed", str(e))
            return
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _preview_3d(self):
        if self.mask is None or self.volume is None:
            QMessageBox.information(self, "No mask", "Create a segmentation mask first.")
            return
        # Open a 3D slicer window with the mask overlay
        from .slicer3d_window import Slicer3DWindow
        w = Slicer3DWindow(self.images, mask_volume=self.mask, parent=self)
        w.show()
        w.raise_()
        w.activateWindow()
        self._preview_window = w

    def _skull_reconstruction_3d(self):
        """Segment skull bone (head CT) and open 3D reconstruction."""
        if self.volume is None:
            return
        # Apply skull threshold
        self.preset_combo.setCurrentText("Skull / Head Bone (CT)")
        self._apply_preset("Skull / Head Bone (CT)")
        self._apply_threshold()
        # Clean up a bit
        try:
            self._keep_largest()
        except Exception:
            pass
        try:
            self._fill_holes()
        except Exception:
            pass
        self.status.setText("Skull bone mask created (Head CT). Opening 3D reconstruction...")
        self._preview_3d()
        # Also apply skull preset in the 3D window
        try:
            if hasattr(self, '_preview_window') and self._preview_window is not None:
                self._preview_window._apply_skull_recon()
        except Exception:
            pass

    def _trunk_bone_3d(self):
        """Segment trunk bone (thorax/abdomen/pelvis) and open 3D view."""
        if self.volume is None:
            return
        self.preset_combo.setCurrentText("Trunk Bone (Thorax/Abd/Pelvis)")
        self._apply_preset("Trunk Bone (Thorax/Abd/Pelvis)")
        self._apply_threshold()
        try:
            self._remove_small_islands(min_size=1000)
        except Exception:
            pass
        self.status.setText("Trunk bone mask created (thorax/abdomen/pelvis). Opening 3D view...")
        self._preview_3d()
        try:
            if hasattr(self, '_preview_window') and self._preview_window is not None:
                self._preview_window._apply_trunk_bone()
        except Exception:
            pass

    def _refresh_all(self):
        if self.volume is None:
            return
        # keep model in sync with active mask
        try:
            self._sync_mask_to_model()
        except Exception:
            pass
        z,y,x = self.volume.shape
        zi = min(max(0, self.axial.slider.value()), z-1)
        yi = min(max(0, self.coronal.slider.value()), y-1)
        xi = min(max(0, self.sagittal.slider.value()), x-1)
        try:
            self._update_coord_label(zi, yi, xi)
        except Exception:
            pass

        # Slices
        axial = self.volume[zi, :, :]
        coronal = self.volume[::-1, yi, :]
        sagittal = self.volume[::-1, :, xi]
        # Masks
        alpha = self.opacity_slider.value() / 100.0
        axial_img = self._compose_multi(axial, zi, 'axial', alpha)
        coronal_img = self._compose_multi(coronal, yi, 'coronal', alpha)
        sagittal_img = self._compose_multi(sagittal, xi, 'sagittal', alpha)

        axial_img = self._scale_image(axial_img, self._spacing_col, self._spacing_row)
        coronal_img = self._scale_image(coronal_img, self._spacing_col, self._slice_spacing)
        sagittal_img = self._scale_image(sagittal_img, self._spacing_row, self._slice_spacing)

        axial_cx = int(round(xi * (axial_img.width() / max(1, axial.shape[1]))))
        axial_cy = int(round(yi * (axial_img.height() / max(1, axial.shape[0]))))
        zi_display = (z - 1 - zi)
        cor_cx = int(round(xi * (coronal_img.width() / max(1, coronal.shape[1]))))
        cor_cy = int(round(zi_display * (coronal_img.height() / max(1, coronal.shape[0]))))
        sag_cx = int(round(yi * (sagittal_img.width() / max(1, sagittal.shape[1]))))
        sag_cy = int(round(zi_display * (sagittal_img.height() / max(1, sagittal.shape[0]))))

        self.axial.set_image(axial_img, axial_cx, axial_cy, f"Axial slice {zi+1}/{z}")
        self.coronal.set_image(coronal_img, cor_cx, cor_cy, f"Coronal row {yi+1}/{y}")
        self.sagittal.set_image(sagittal_img, sag_cx, sag_cy, f"Sagittal col {xi+1}/{x}")

    def _compose_multi(self, base_slice: np.ndarray, index: int, axis: str, alpha: float) -> QImage:
        # Compose base image and all visible segment masks for the given slice.
        gray = _normalize_to_u8(base_slice, self._wc, self._ww)
        h, w = gray.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = gray; rgba[..., 1] = gray; rgba[..., 2] = gray; rgba[..., 3] = 255
        if alpha <= 0:
            qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
            return qimg.copy()

        def _slice_for_label(label_mask: np.ndarray):
            if axis == 'axial':
                sl = label_mask[index, :, :]
            elif axis == 'coronal':
                sl = label_mask[::-1, index, :]
            else:
                sl = label_mask[::-1, :, index]
            return sl

        # Prefer model (multi-label). Fallback to active mask.
        if self.seg_model is not None:
            labels = self.seg_model.labels
            for label, seg in sorted(self.seg_model.segments.items()):
                if not getattr(seg, 'visible', True):
                    continue
                try:
                    sl = _slice_for_label(labels)
                    m = (sl == int(label))
                except Exception:
                    continue
                if not m.any():
                    continue
                c = getattr(seg, 'color', '#3DDC97') or '#3DDC97'
                c = c.lstrip('#')
                if len(c) != 6:
                    c = '3DDC97'
                or_, og, ob = int(c[0:2],16), int(c[2:4],16), int(c[4:6],16)
                rgba[..., 0][m] = (rgba[..., 0][m] * (1 - alpha) + or_ * alpha).astype(np.uint8)
                rgba[..., 1][m] = (rgba[..., 1][m] * (1 - alpha) + og * alpha).astype(np.uint8)
                rgba[..., 2][m] = (rgba[..., 2][m] * (1 - alpha) + ob * alpha).astype(np.uint8)
        elif self.mask is not None:
            sl = _slice_for_label(self.mask)
            m = sl > 0
            if m.any():
                or_, og, ob = self._active_overlay_rgb()
                rgba[..., 0][m] = (rgba[..., 0][m] * (1 - alpha) + or_ * alpha).astype(np.uint8)
                rgba[..., 1][m] = (rgba[..., 1][m] * (1 - alpha) + og * alpha).astype(np.uint8)
                rgba[..., 2][m] = (rgba[..., 2][m] * (1 - alpha) + ob * alpha).astype(np.uint8)

        qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
        return qimg.copy()

    def _active_overlay_rgb(self) -> tuple[int, int, int]:
        # Default cyan
        r, g, b = 40, 140, 255
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg and seg.color:
                    c = seg.color.lstrip('#')
                    if len(c) == 6:
                        r = int(c[0:2], 16)
                        g = int(c[2:4], 16)
                        b = int(c[4:6], 16)
        except Exception:
            pass
        return r, g, b

    def _compose(self, base_slice: np.ndarray, mask_slice: Optional[np.ndarray], alpha: float) -> QImage:
        gray = _normalize_to_u8(base_slice, self._wc, self._ww)
        h, w = gray.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = gray
        rgba[..., 1] = gray
        rgba[..., 2] = gray
        rgba[..., 3] = 255
        if mask_slice is not None and alpha > 0:
            m = mask_slice > 0
            if m.any():
                or_, og, ob = self._active_overlay_rgb()
                rgba[..., 0][m] = (rgba[..., 0][m] * (1 - alpha) + or_ * alpha).astype(np.uint8)
                rgba[..., 1][m] = (rgba[..., 1][m] * (1 - alpha) + og * alpha).astype(np.uint8)
                rgba[..., 2][m] = (rgba[..., 2][m] * (1 - alpha) + ob * alpha).astype(np.uint8)
        qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
        return qimg.copy()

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
