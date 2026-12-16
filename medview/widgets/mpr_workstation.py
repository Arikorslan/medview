"""Advanced MPR Workstation (PySide6).

Dedicated workspace for multiplanar reconstruction:
- Standard orthogonal MPR (axial/coronal/sagittal) with linked crosshairs
- Oblique MPR with rotation controls
- Slab/MIP/MinIP/AIP
- Basic curved planar reconstruction (CPR) centreline workflow
- Patient-space coordinates and spacing-aware measurements
- 4-viewport layout (Axial/Coronal/Sagittal/Oblique-or-3D/CPR)

This module intentionally keeps the core MPR math in medview.mpr.* and uses
numpy for reconstruction so it can run without VTK/SimpleITK.
"""
from __future__ import annotations

from .resizable_views import ResizableViews
from .view_overlay import ImageOverlay, style_image_labels
from .. import notifications


from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QPoint, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSizePolicy, QComboBox, QSpinBox, QPushButton, QSplitter, QFrame,
    QFileDialog, QCheckBox,
    QDoubleSpinBox, QTabWidget, QTextEdit, QFormLayout,
    QListWidget, QMenu,
)

from ..dicom_loader import DicomImage
from ..mpr.volume_geometry import VolumeGeometry, geometry_from_images
from ..mpr.mpr_engine import MPREngine, PlaneState
from ..mpr.resampling import available_interpolations
from ..localization import LocalizationStore


def _normalize_to_u8(arr: np.ndarray, wc: float, ww: float) -> np.ndarray:
    ww = max(1.0, float(ww))
    wc = float(wc)
    lo = wc - ww / 2.0
    hi = wc + ww / 2.0
    out = np.clip(arr, lo, hi)
    out = (out - lo) / max(hi - lo, 1e-6) * 255.0
    return np.ascontiguousarray(out.astype(np.uint8))


def _np_to_qimage(arr_u8: np.ndarray) -> QImage:
    arr_u8 = np.ascontiguousarray(arr_u8)
    h, w = arr_u8.shape
    return QImage(arr_u8.data, w, h, w, QImage.Format.Format_Grayscale8).copy()


@dataclass
class MPRMeasurement:
    kind: str  # distance|angle|area|polyline
    plane: str
    points_patient: list[np.ndarray]
    label: str = ""


class MPRViewport(QWidget):
    """Interactive MPR viewport with crosshair, mouse picking and simple measurements."""

    pointPicked = Signal(object, object)  # (plane_name, patient_point np.ndarray)
    mouseMoved = Signal(object, object)   # (plane_name, patient_point)
    doubleClicked = Signal()

    def __init__(self, title: str, color: QColor, plane_name: str, parent=None):
        super().__init__(parent)
        self.plane_name = plane_name
        self._color = color
        self._plane: Optional[PlaneState] = None
        self._pixmap: Optional[QPixmap] = None
        self._image_shape = (0, 0)  # (h,w)
        self._display_rect = None
        self._crosshair_uv: Optional[tuple[float, float]] = None
        self._dragging = False
        self._measure_mode: str = "none"  # none|distance|angle|area|polyline|cpr
        self._draft_points: list[np.ndarray] = []
        self._measurements: list[MPRMeasurement] = []
        self._cpr_points: list[np.ndarray] = []
        self._show_crosshair = True
        # pan/zoom
        self._zoom_factor = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._panning = False
        self._pan_last = None
        self._external_tool = "select"
        # Manual width/height size factors (1.0 = fitted size). Used to correct
        # the displayed aspect ratio of derived (non-original) views.
        self._size_w = 1.0
        self._size_h = 1.0
        self._context_menu_open = False
        self._context_menu_last_close = 0.0
        self._context_menu = None
        self._ctx_global_pos = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 220)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        layout.addWidget(self.image_label, 1)
        self.title_label = QLabel(title)
        self.pos_label = QLabel("")
        self.hint_label = QLabel("Double-click: maximize")
        self.info_label = QLabel("")
        self._overlay = ImageOverlay(self)

    def set_external_tool(self, tool: str) -> None:
        self._external_tool = str(tool or 'select')

    def set_plane(self, plane: PlaneState) -> None:
        self._plane = plane

    def set_image(self, qimg: QImage, crosshair_uv: Optional[tuple[float, float]], info: str = "", pos_text: str = "") -> None:
        self._image_shape = (qimg.height(), qimg.width())
        self._crosshair_uv = crosshair_uv
        self._pixmap = QPixmap.fromImage(qimg)
        self.info_label.setText(info)
        self.pos_label.setText(pos_text)
        self._update_scaled()

    def set_measure_mode(self, mode: str) -> None:
        self._measure_mode = mode
        self._draft_points.clear()
        self._update_scaled()

    def clear_measurements(self) -> None:
        self._measurements.clear()
        self._draft_points.clear()
        self._update_scaled()

    def set_cpr_points(self, pts: list[np.ndarray]) -> None:
        self._cpr_points = list(pts)
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _uv_to_screen(self, u: float, v: float) -> Optional[QPoint]:
        if not self._display_rect or self._image_shape[1] <= 0 or self._image_shape[0] <= 0:
            return None
        xoff, yoff, dw, dh = self._display_rect
        sx = dw / self._image_shape[1]
        sy = dh / self._image_shape[0]
        return QPoint(int(xoff + u * sx), int(yoff + v * sy))

    def _screen_to_uv(self, pos: QPoint) -> Optional[tuple[float, float]]:
        if not self._display_rect or self._image_shape[1] <= 0 or self._image_shape[0] <= 0:
            return None
        xoff, yoff, dw, dh = self._display_rect
        x = pos.x() - xoff
        y = pos.y() - yoff
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return None
        u = x * self._image_shape[1] / max(1, dw)
        v = y * self._image_shape[0] / max(1, dh)
        return float(u), float(v)

    def _update_scaled(self) -> None:
        if not self._pixmap or self._pixmap.isNull():
            self.image_label.clear()
            self._display_rect = None
            return
        target = self.image_label.size()
        if target.width() <= 1 or target.height() <= 1:
            return
        # Respect physical spacing so views are not stretched (e.g. anisotropic slice spacing).
        spacing_u = 1.0
        spacing_v = 1.0
        try:
            if self._plane is not None:
                spacing_u = float(getattr(self._plane, 'spacing_u', 1.0) or 1.0)
                spacing_v = float(getattr(self._plane, 'spacing_v', 1.0) or 1.0)
        except Exception:
            spacing_u, spacing_v = 1.0, 1.0
        if spacing_u <= 0: spacing_u = 1.0
        if spacing_v <= 0: spacing_v = 1.0

        phys_w = max(1.0, float(self._pixmap.width()) * spacing_u)
        phys_h = max(1.0, float(self._pixmap.height()) * spacing_v)
        base_scale = min(target.width() / phys_w, target.height() / phys_h)
        zf = max(0.2, min(10.0, float(getattr(self, '_zoom_factor', 1.0))))
        size_w = max(0.25, min(4.0, float(getattr(self, '_size_w', 1.0) or 1.0)))
        size_h = max(0.25, min(4.0, float(getattr(self, '_size_h', 1.0) or 1.0)))
        disp_w = max(1, int(round(phys_w * base_scale * zf * size_w)))
        disp_h = max(1, int(round(phys_h * base_scale * zf * size_h)))
        scaled = self._pixmap.scaled(disp_w, disp_h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)

        max_pan_x = max(0, (scaled.width() - target.width()) // 2 + 80)
        max_pan_y = max(0, (scaled.height() - target.height()) // 2 + 80)
        self._pan_x = max(-max_pan_x, min(max_pan_x, int(getattr(self, '_pan_x', 0))))
        self._pan_y = max(-max_pan_y, min(max_pan_y, int(getattr(self, '_pan_y', 0))))

        xoff = (self.image_label.width() - scaled.width()) // 2 + self._pan_x
        yoff = (self.image_label.height() - scaled.height()) // 2 + self._pan_y
        self._display_rect = (xoff, yoff, scaled.width(), scaled.height())

        pm = QPixmap(scaled)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # crosshair
        if self._show_crosshair and self._crosshair_uv is not None:
            cx = int(self._crosshair_uv[0] * scaled.width() / max(1, self._image_shape[1]))
            cy = int(self._crosshair_uv[1] * scaled.height() / max(1, self._image_shape[0]))
            pen = QPen(self._color)
            pen.setWidth(1)
            p.setPen(pen)
            p.drawLine(0, cy, pm.width(), cy)
            p.drawLine(cx, 0, cx, pm.height())
            p.setBrush(self._color)
            p.drawEllipse(QPoint(cx, cy), 2, 2)

        # measurements / CPR points
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        def draw_point(pt_patient, color=None):
            if color is None:
                color = QColor(255, 200, 60)
            if self._plane is None:
                return
            u, v = self._plane.project_patient_to_uv(pt_patient)
            sp = self._uv_to_screen_on_pixmap(u, v, scaled)
            if sp is None:
                return
            p.setPen(QPen(color, 1))
            p.setBrush(color)
            p.drawEllipse(sp, 3, 3)

        # CPR centreline overlay
        if self._cpr_points and self._plane is not None:
            pen = QPen(QColor(255, 120, 80), 2)
            p.setPen(pen)
            pts = []
            for pt in self._cpr_points:
                u, v = self._plane.project_patient_to_uv(pt)
                sp = self._uv_to_screen_on_pixmap(u, v, scaled)
                if sp is not None:
                    pts.append(sp)
            for i in range(1, len(pts)):
                p.drawLine(pts[i-1], pts[i])
            for sp in pts:
                p.setBrush(QColor(255, 120, 80))
                p.drawEllipse(sp, 3, 3)

        # finished measurements
        for m in self._measurements:
            self._draw_measurement(p, scaled, m, QColor(80, 255, 140))
        # draft
        if self._draft_points:
            draft = MPRMeasurement(kind=self._measure_mode, plane=self.plane_name, points_patient=list(self._draft_points))
            self._draw_measurement(p, scaled, draft, QColor(255, 220, 80))

        p.end()

        # Composite to label-sized canvas when zoomed/panned.
        if (abs(zf - 1.0) > 1e-3 or abs(size_w - 1.0) > 1e-3 or abs(size_h - 1.0) > 1e-3
                or self._pan_x != 0 or self._pan_y != 0 or pm.size() != target):
            canvas = QPixmap(target)
            canvas.fill(QColor(0, 0, 0))
            qp = QPainter(canvas)
            qp.drawPixmap(xoff, yoff, pm)
            qp.end()
            self.image_label.setPixmap(canvas)
        else:
            self.image_label.setPixmap(pm)

    def _uv_to_screen_on_pixmap(self, u: float, v: float, pm: QPixmap) -> Optional[QPoint]:
        if self._image_shape[1] <= 0 or self._image_shape[0] <= 0:
            return None
        x = int(u * pm.width() / self._image_shape[1])
        y = int(v * pm.height() / self._image_shape[0])
        return QPoint(x, y)

    def _draw_measurement(self, p: QPainter, pm: QPixmap, m: MPRMeasurement, color: QColor) -> None:
        if self._plane is None or not m.points_patient:
            return
        pts = []
        for pt in m.points_patient:
            u, v = self._plane.project_patient_to_uv(pt)
            sp = self._uv_to_screen_on_pixmap(u, v, pm)
            if sp is not None:
                pts.append(sp)
        if not pts:
            return
        pen = QPen(color, 2)
        p.setPen(pen)
        if m.kind in ("distance", "polyline"):
            for i in range(1, len(pts)):
                p.drawLine(pts[i-1], pts[i])
        elif m.kind == "angle" and len(pts) >= 2:
            for i in range(1, len(pts)):
                p.drawLine(pts[i-1], pts[i])
        elif m.kind == "area" and len(pts) >= 2:
            for i in range(1, len(pts)):
                p.drawLine(pts[i-1], pts[i])
            if len(pts) >= 3:
                p.drawLine(pts[-1], pts[0])
        for sp in pts:
            p.setBrush(color)
            p.drawEllipse(sp, 3, 3)
        # label
        if m.label:
            p.setPen(QPen(QColor(255, 255, 255)))
            p.drawText(pts[-1].x() + 6, pts[-1].y() - 6, m.label)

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
        """Right-click menu (non-blocking popup)."""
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
            try:
                gp = event.globalPosition().toPoint()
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

            # Wheel zoom (Ctrl+wheel) / keep wheel for future scroll; for now Ctrl+wheel zoom.
            if et == event.Type.Wheel:
                try:
                    delta = event.angleDelta().y()
                except Exception:
                    delta = 0
                if delta != 0:
                    try:
                        mods = event.modifiers()
                    except Exception:
                        mods = Qt.KeyboardModifier.NoModifier
                    if mods & Qt.KeyboardModifier.ControlModifier:
                        factor = 1.15 if delta > 0 else (1.0 / 1.15)
                        self._zoom_factor = max(0.2, min(10.0, float(getattr(self, '_zoom_factor', 1.0)) * factor))
                        self._update_scaled()
                        return True
                # Let parent handle normal wheel (scrolling is handled by sliders in MPR UI).
                return False

            # Middle-mouse pan.
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.MiddleButton:
                self._panning = True
                try:
                    self._pan_last = event.position().toPoint()
                except Exception:
                    self._pan_last = event.pos()
                return True
            if et == event.Type.MouseMove and getattr(self, '_panning', False):
                try:
                    pos = event.position().toPoint()
                except Exception:
                    pos = event.pos()
                last = getattr(self, '_pan_last', None)
                if last is not None:
                    d = pos - last
                    self._pan_x = int(getattr(self, '_pan_x', 0)) + int(d.x())
                    self._pan_y = int(getattr(self, '_pan_y', 0)) + int(d.y())
                    self._pan_last = pos
                    self._update_scaled()
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.MiddleButton:
                self._panning = False
                self._pan_last = None
                return True

            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                # Pan tool (from main toolbar)
                if str(getattr(self, '_external_tool', 'select')) == 'pan':
                    self._panning = True
                    try:
                        self._pan_last = event.position().toPoint()
                    except Exception:
                        self._pan_last = event.pos()
                    return True
                self._dragging = True
                self._handle_click(event)
                return True
            if et == event.Type.MouseMove:
                pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
                uv = self._screen_to_uv(pos)
                if uv and self._plane is not None:
                    pt = self._plane.patient_at(uv[0], uv[1])
                    self.mouseMoved.emit(self.plane_name, pt)
                if self._dragging and self._measure_mode in ("none",):
                    # If pan tool is active, pan instead of crosshair drag.
                    if str(getattr(self, '_external_tool', 'select')) == 'pan':
                        # (handled by panning state)
                        pass
                    else:
                        self._handle_drag(event)
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                if getattr(self, '_panning', False):
                    self._panning = False
                    self._pan_last = None
                self._dragging = False
                return True
        return super().eventFilter(obj, event)

    def _handle_click(self, event) -> None:
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        uv = self._screen_to_uv(pos)
        if uv is None or self._plane is None:
            return
        pt = self._plane.patient_at(uv[0], uv[1])
        if self._measure_mode == "none":
            self.pointPicked.emit(self.plane_name, pt)
            return
        if self._measure_mode in ("distance", "cpr"):
            self._draft_points.append(pt)
            if self._measure_mode == "distance" and len(self._draft_points) == 2:
                d = float(np.linalg.norm(self._draft_points[1] - self._draft_points[0]))
                m = MPRMeasurement("distance", self.plane_name, list(self._draft_points), f"{d:.2f} mm")
                self._measurements.append(m)
                self._draft_points.clear()
            elif self._measure_mode == "cpr":
                # keep points, user finishes via button
                pass
            self._update_scaled()
            return
        if self._measure_mode == "angle":
            self._draft_points.append(pt)
            if len(self._draft_points) == 3:
                a, b, c = self._draft_points
                v1 = a - b
                v2 = c - b
                n1 = float(np.linalg.norm(v1)); n2 = float(np.linalg.norm(v2))
                ang = 0.0
                if n1 > 1e-8 and n2 > 1e-8:
                    cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    ang = float(np.degrees(np.arccos(cosang)))
                m = MPRMeasurement("angle", self.plane_name, list(self._draft_points), f"{ang:.1f}°")
                self._measurements.append(m)
                self._draft_points.clear()
            self._update_scaled()
            return
        if self._measure_mode in ("area", "polyline"):
            self._draft_points.append(pt)
            self._update_scaled()
            return

    def finish_draft(self) -> Optional[MPRMeasurement]:
        if not self._draft_points:
            return None
        if self._measure_mode == "area" and len(self._draft_points) >= 3:
            pts = self._draft_points
            # area via planar projection onto plane uv
            if self._plane is not None:
                uv = [self._plane.project_patient_to_uv(p) for p in pts]
                area_px = 0.0
                for i in range(len(uv)):
                    x1, y1 = uv[i]
                    x2, y2 = uv[(i + 1) % len(uv)]
                    area_px += x1 * y2 - x2 * y1
                area_px = abs(area_px) / 2.0
                area_mm2 = area_px * self._plane.spacing_u * self._plane.spacing_v
            else:
                area_mm2 = 0.0
            m = MPRMeasurement("area", self.plane_name, list(pts), f"{area_mm2:.1f} mm²")
            self._measurements.append(m)
            self._draft_points.clear()
            self._update_scaled()
            return m
        if self._measure_mode == "polyline" and len(self._draft_points) >= 2:
            pts = self._draft_points
            length = sum(float(np.linalg.norm(pts[i] - pts[i-1])) for i in range(1, len(pts)))
            m = MPRMeasurement("polyline", self.plane_name, list(pts), f"{length:.2f} mm")
            self._measurements.append(m)
            self._draft_points.clear()
            self._update_scaled()
            return m
        if self._measure_mode == "cpr" and len(self._draft_points) >= 2:
            pts = list(self._draft_points)
            self._draft_points.clear()
            self._update_scaled()
            return MPRMeasurement("cpr", self.plane_name, pts, f"CPR ({len(pts)} pts)")
        self._draft_points.clear()
        self._update_scaled()
        return None

    def _handle_drag(self, event) -> None:
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        uv = self._screen_to_uv(pos)
        if uv is None or self._plane is None:
            return
        pt = self._plane.patient_at(uv[0], uv[1])
        self.pointPicked.emit(self.plane_name, pt)


class MPRWorkstation(QWidget):
    """Dedicated Advanced MPR workspace."""

    def __init__(self, images: list[DicomImage], parent=None, standalone: bool = False):
        if standalone:
            super().__init__(parent, Qt.WindowType.Window)
        else:
            super().__init__(parent)
        self.setWindowTitle("Advanced MPR Workstation — MedView")
        if standalone:
            self.resize(1700, 980)

        self.images = images
        self.engine: Optional[MPREngine] = None
        self._volume: Optional[np.ndarray] = None
        self._geometry: Optional[VolumeGeometry] = None
        self._loading = False
        self._maximized_view: Optional[MPRViewport] = None
        self._cpr_points: list[np.ndarray] = []
        self._cpr_active_index: int = 0
        self._cpr_mode: bool = False
        self.localization = LocalizationStore()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(30)
        self._refresh_timer.timeout.connect(self._refresh_all)

        self._build_ui()
        self._build_volume()
        self._wire()
        self._refresh_all()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Toolbar (compact)
        tb = QHBoxLayout()
        tb.setSpacing(4)
        title = QLabel("MPR")
        title.setStyleSheet("font-size: 14px; font-weight: 700; color: #e8f3ff;")
        tb.addWidget(title)

        tb.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["MPR", "MIP", "MinIP", "AIP/Mean"])
        self.mode_combo.setToolTip("Slab projection mode")
        self.mode_combo.setMaximumWidth(95)
        tb.addWidget(self.mode_combo)

        tb.addWidget(QLabel("Slab:")) 
        self.slab_spin = QDoubleSpinBox()
        self.slab_spin.setRange(0.0, 200.0)
        self.slab_spin.setDecimals(1)
        self.slab_spin.setSingleStep(0.5)
        self.slab_spin.setValue(0.0)
        self.slab_spin.setToolTip("Slab thickness in mm (0 = single-slice MPR)")
        self.slab_spin.setMaximumWidth(80)
        tb.addWidget(self.slab_spin)

        tb.addWidget(QLabel("Interp:"))
        self.interp_combo = QComboBox()
        self.interp_combo.addItems(available_interpolations())
        self.interp_combo.setCurrentText("linear")
        self.interp_combo.setMaximumWidth(80)
        tb.addWidget(self.interp_combo)

        tb.addWidget(QLabel("W/L C"))
        self.wc_slider = QSlider(Qt.Orientation.Horizontal); self.wc_slider.setRange(-1024, 3071); self.wc_slider.setValue(40); self.wc_slider.setFixedWidth(90)
        self.ww_slider = QSlider(Qt.Orientation.Horizontal); self.ww_slider.setRange(1, 4000); self.ww_slider.setValue(400); self.ww_slider.setFixedWidth(90)
        tb.addWidget(self.wc_slider)
        self.wc_label = QLabel("40"); self.wc_label.setFixedWidth(34); tb.addWidget(self.wc_label)
        tb.addWidget(QLabel("W")); tb.addWidget(self.ww_slider)
        self.ww_label = QLabel("400"); self.ww_label.setFixedWidth(34); tb.addWidget(self.ww_label)

        self.chk_crosshair = QCheckBox("Xhair")
        self.chk_crosshair.setChecked(True)
        tb.addWidget(self.chk_crosshair)
        self.chk_link_wl = QCheckBox("Link W/L")
        self.chk_link_wl.setChecked(True)
        self.chk_link_wl.setToolTip("Synchronize window/level across viewports (global)")
        tb.addWidget(self.chk_link_wl)
        self.chk_lock_crosshair = QCheckBox("Lock")
        self.chk_lock_crosshair.setChecked(False)
        self.chk_lock_crosshair.setToolTip("Lock crosshair (prevent click/drag moves)")
        tb.addWidget(self.chk_lock_crosshair)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setToolTip("Reset crosshair and oblique orientation")
        tb.addWidget(self.btn_reset)
        self.btn_export = QPushButton("Export")
        tb.addWidget(self.btn_export)
        self.btn_add_landmark = QPushButton("+Landmark")
        self.btn_add_landmark.setToolTip("Add a localisation landmark at the current crosshair (patient-space)")
        self.btn_add_landmark.clicked.connect(self._add_landmark)
        tb.addWidget(self.btn_add_landmark)
        self.btn_export_landmarks = QPushButton("Export LMs")
        self.btn_export_landmarks.clicked.connect(self._export_landmarks)
        tb.addWidget(self.btn_export_landmarks)
        self.btn_toggle_panel = QPushButton("Panel")
        self.btn_toggle_panel.setCheckable(True)
        self.btn_toggle_panel.setChecked(True)
        self.btn_toggle_panel.setToolTip("Show/hide right panel")
        tb.addWidget(self.btn_toggle_panel)
        tb.addStretch(1)
        root.addLayout(tb)

        # Second toolbar: reconstruction / plane / measurement controls (compact)
        tb2 = QHBoxLayout()
        tb2.setSpacing(4)
        tb2.addWidget(QLabel("Recon:"))
        self.recon_combo = QComboBox()
        self.recon_combo.addItems(["Standard MPR", "Oblique MPR", "Double-Oblique", "Curved Planar (CPR)", "Thick Slab"])
        self.recon_combo.setMaximumWidth(150)
        tb2.addWidget(self.recon_combo)

        tb2.addWidget(QLabel("4th:"))
        self.fourth_combo = QComboBox()
        self.fourth_combo.addItems(["Oblique", "CPR Straightened"])
        self.fourth_combo.setMaximumWidth(120)
        tb2.addWidget(self.fourth_combo)

        tb2.addWidget(QLabel("Measure:"))
        self.measure_combo = QComboBox()
        self.measure_combo.addItems(["None (Navigate)", "Distance", "Angle", "Area (Polygon)", "Polyline / Length", "CPR Centreline Points"])
        self.measure_combo.setMaximumWidth(150)
        tb2.addWidget(self.measure_combo)
        self.btn_finish_measure = QPushButton("Finish")
        self.btn_finish_measure.setToolTip("Finish area/polyline/CPR point collection")
        tb2.addWidget(self.btn_finish_measure)
        self.btn_clear_measure = QPushButton("Clear")
        tb2.addWidget(self.btn_clear_measure)

        tb2.addSpacing(8)
        tb2.addWidget(QLabel("Preset:"))
        self.btn_preset_brain = QPushButton("Brain")
        self.btn_preset_spine = QPushButton("Spine")
        self.btn_preset_chest = QPushButton("Chest")
        self.btn_preset_abd = QPushButton("Abd")
        for b in (self.btn_preset_brain, self.btn_preset_spine, self.btn_preset_chest, self.btn_preset_abd):
            b.setToolTip("Apply anatomical view/WL preset")
            tb2.addWidget(b)
        tb2.addStretch(1)
        root.addLayout(tb2)

        # Main split: viewports + right properties panel
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Draggable rows and columns of viewports.
        self.axial = MPRViewport("Axial", QColor(0, 220, 255), "axial")
        self.coronal = MPRViewport("Coronal", QColor(255, 210, 80), "coronal")
        self.sagittal = MPRViewport("Sagittal", QColor(120, 255, 140), "sagittal")
        self.oblique = MPRViewport("Oblique / CPR", QColor(255, 140, 200), "oblique")
        self._view_layout = ResizableViews([[self.axial, self.coronal], [self.sagittal, self.oblique]])
        self._vp_container = self._view_layout
        splitter.addWidget(self._view_layout)

        # VTK 3D view removed in this build
        self.volume_view = None

        # Right properties panel
        right = QFrame()
        right.setMinimumWidth(240)
        right.setMaximumWidth(360)
        rlayout = QVBoxLayout(right)
        rlayout.setContentsMargins(2, 2, 2, 2)
        rlayout.setSpacing(4)
        self._right_panel = right

        tabs = QTabWidget()

        # --- Reconstruction properties tab
        recon_tab = QWidget()
        form = QFormLayout(recon_tab)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(6)

        self.slice_axial = QSlider(Qt.Orientation.Horizontal); self.slice_axial.setRange(0, 0)
        self.slice_coronal = QSlider(Qt.Orientation.Horizontal); self.slice_coronal.setRange(0, 0)
        self.slice_sagittal = QSlider(Qt.Orientation.Horizontal); self.slice_sagittal.setRange(0, 0)
        self.lbl_axial = QLabel("0 / 0")
        self.lbl_coronal = QLabel("0 / 0")
        self.lbl_sagittal = QLabel("0 / 0")
        form.addRow("Axial slice", self._wrap_slider(self.slice_axial, self.lbl_axial))
        form.addRow("Coronal slice", self._wrap_slider(self.slice_coronal, self.lbl_coronal))
        form.addRow("Sagittal slice", self._wrap_slider(self.slice_sagittal, self.lbl_sagittal))

        self.rot_axial = QDoubleSpinBox(); self.rot_axial.setRange(-180, 180); self.rot_axial.setSuffix("°"); self.rot_axial.setDecimals(1)
        self.rot_coronal = QDoubleSpinBox(); self.rot_coronal.setRange(-180, 180); self.rot_coronal.setSuffix("°"); self.rot_coronal.setDecimals(1)
        self.rot_sagittal = QDoubleSpinBox(); self.rot_sagittal.setRange(-180, 180); self.rot_sagittal.setSuffix("°"); self.rot_sagittal.setDecimals(1)
        form.addRow("Oblique yaw (axial)", self.rot_axial)
        form.addRow("Oblique pitch (coronal)", self.rot_coronal)
        form.addRow("Oblique roll (sagittal)", self.rot_sagittal)

        self.slice_thickness_label = QLabel("1.0 mm")
        form.addRow("Slice thickness", self.slice_thickness_label)

        self.slice_interval_spin = QSpinBox()
        self.slice_interval_spin.setRange(1, 20)
        self.slice_interval_spin.setValue(1)
        self.slice_interval_spin.setSuffix(" slice(s)")
        self.slice_interval_spin.setToolTip("Step size when moving slice sliders")
        self.slice_interval_spin.valueChanged.connect(self._on_interval_changed)
        form.addRow("Slice interval", self.slice_interval_spin)

        self.spacing_info = QLabel("-")
        self.spacing_info.setWordWrap(True)
        form.addRow("Volume geometry", self.spacing_info)
        self.orientation_info = QLabel("-")
        self.orientation_info.setWordWrap(True)
        form.addRow("Orientation", self.orientation_info)
        tabs.addTab(recon_tab, "Reconstruction")

        # --- Measurements tab
        meas_tab = QWidget()
        mv = QVBoxLayout(meas_tab)
        mv.setContentsMargins(8, 8, 8, 8)
        self.measure_list = QListWidget()
        mv.addWidget(QLabel("Measurements (patient-space mm):"))
        mv.addWidget(self.measure_list, 1)
        self.measure_hint = QLabel("Select a measurement mode, click on a viewport. Distance=2 clicks, Angle=3 clicks, Area/Polyline=click points then Finish.")
        self.measure_hint.setWordWrap(True)
        self.measure_hint.setStyleSheet("color:#9aa3af; font-size:11px;")
        mv.addWidget(self.measure_hint)
        tabs.addTab(meas_tab, "Measurements")

        # --- CPR tab
        cpr_tab = QWidget()
        cv = QVBoxLayout(cpr_tab)
        cv.setContentsMargins(8, 8, 8, 8)
        cv.addWidget(QLabel("Curved Planar Reconstruction (CPR)"))
        self.cpr_status = QLabel("No centreline. Choose 'CPR Centreline Points' mode and click points on Axial/Coronal/Sagittal, then press Finish.")
        self.cpr_status.setWordWrap(True)
        cv.addWidget(self.cpr_status)
        btnrow = QHBoxLayout()
        self.btn_cpr_clear = QPushButton("Clear Centreline")
        self.btn_cpr_clear.clicked.connect(self._clear_cpr)
        btnrow.addWidget(self.btn_cpr_clear)
        self.btn_cpr_build = QPushButton("Build CPR")
        self.btn_cpr_build.clicked.connect(self._build_cpr)
        btnrow.addWidget(self.btn_cpr_build)
        cv.addLayout(btnrow)
        self.cpr_info = QLabel("")
        self.cpr_info.setWordWrap(True)
        self.cpr_info.setStyleSheet("color:#9aa3af;")
        cv.addWidget(self.cpr_info)
        cv.addStretch(1)
        tabs.addTab(cpr_tab, "CPR")

        # --- Geometry / info tab
        info_tab = QWidget()
        iv = QVBoxLayout(info_tab)
        iv.setContentsMargins(8, 8, 8, 8)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setStyleSheet("font-family: monospace; font-size: 11px;")
        iv.addWidget(self.info_text, 1)
        tabs.addTab(info_tab, "Volume / Geometry")

        rlayout.addWidget(tabs, 1)
        splitter.addWidget(right)
        splitter.setSizes([1200, 340])

        # Bottom navigation panel
        bottom = QFrame()
        bottom.setObjectName("mprBottom")
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(8, 4, 8, 4)
        bl.setSpacing(14)
        self.bottom_slice = QLabel("Slice: -")
        self.bottom_thickness = QLabel("Thickness: -")
        self.bottom_interval = QLabel("Interval: -")
        self.bottom_interp = QLabel("Interp: linear")
        self.bottom_wl = QLabel("WL/WW: 40/400")
        self.bottom_crosshair = QLabel("Crosshair: on")
        self.bottom_orient = QLabel("Orient: -")
        self.bottom_coord = QLabel("Patient: -")
        for w in (self.bottom_slice, self.bottom_thickness, self.bottom_interval, self.bottom_interp, self.bottom_wl, self.bottom_crosshair, self.bottom_orient, self.bottom_coord):
            w.setStyleSheet("color:#c8d8e8; font-size:11px;")
            bl.addWidget(w)
        bl.addStretch(1)
        root.addWidget(bottom)

        self._right_tabs = tabs
        self._theme = "light"
        self.apply_theme("light")

    def apply_theme(self, theme: str) -> None:
        """Apply dark/light theme. DICOM image viewports remain dark."""
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        dark = self._theme == "dark"
        if dark:
            self.setStyleSheet("""
                QWidget { background-color: #2f333b; color: #e4e8ee; font-size: 12px; }
                QLabel { background: transparent; color: #e4e8ee; }
                QFrame#mprBottom { background: #2a2e36; border: 1px solid #596373; border-radius: 4px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #272b32; color: #e6eaef; border: 1px solid #5f6978; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #3d4450; color: #e6eaef; border: 1px solid #6a7585; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #4a5260; border-color: #8ab7e6; }
                QSlider::groove:horizontal { height: 5px; background: #5e6875; border-radius: 2px; }
                QSlider::handle:horizontal { background: #f3f7fb; border: 2px solid #7fb2e8; width: 12px; margin: -5px 0; border-radius: 7px; }
                QTextEdit, QPlainTextEdit { background: #272b32; color: #e4e8ee; border: 1px solid #5f6978; }
                QCheckBox { color: #e4e8ee; }
                QGroupBox { border: 1px solid #5d6776; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #2b2f37; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #e9edf2; }
                QScrollArea { background: #2f333b; border: none; }
            """)
            sub_c = "#e3e8ee"; muted = "#c5ced8"; hint = "#b7c2cf"; pos_c = "#d2deea"
        else:
            # Light "old skool" style: only DICOM image areas stay dark.
            self.setStyleSheet("""
                QWidget { background-color: #f5f7fa; color: #1f2a33; font-size: 12px; }
                QLabel { background: transparent; color: #1f2a33; }
                QFrame#mprBottom { background: #eef2f6; border: 1px solid #ccd7e3; border-radius: 4px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #f2f5f8; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #e6eef8; border-color: #4a90e2; }
                QSlider::groove:horizontal { height: 5px; background: #c8d5e3; border-radius: 2px; }
                QSlider::handle:horizontal { background: #ffffff; border: 2px solid #4a90e2; width: 12px; margin: -5px 0; border-radius: 7px; }
                QTextEdit, QPlainTextEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; }
                QCheckBox { color: #1f2a33; }
                QGroupBox { border: 1px solid #ccd7e3; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #fbfcfe; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #243242; }
                QScrollArea { background: #f5f7fa; border: none; }
            """)
            sub_c = "#243242"; muted = "#5f6f82"; hint = "#6b7c90"; pos_c = "#4f6b86"

        # DICOM image viewports remain dark.
        for view in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None), getattr(self, 'oblique', None)):
            if view is None:
                continue
            try:
                style_image_labels(view)
            except Exception:
                pass

        # Best-effort fix for other hardcoded dark label colors.
        dark_to_light = {
            '#e8f3ff': '#1f2a33',
            '#d7ecff': sub_c,
            '#9aa3af': muted,
            '#89a0b5': muted,
            '#6f8498': hint,
            '#8fb6d8': pos_c,
            '#c8d8e8': '#334455',
            '#dce7f2': '#1f2a33',
        }
        if not dark:
            try:
                from PySide6.QtWidgets import QLabel as _QLabel
                for lbl in self.findChildren(_QLabel):
                    ss = lbl.styleSheet()
                    if not ss or 'background: #000' in ss or 'background:#000' in ss:
                        continue
                    new_ss = ss
                    for old_c, new_c in dark_to_light.items():
                        new_ss = new_ss.replace(old_c, new_c)
                    if new_ss != ss:
                        lbl.setStyleSheet(new_ss)
            except Exception:
                pass
        else:
            try:
                from PySide6.QtWidgets import QLabel as _QLabel
                light_to_dark = {v: k for k, v in dark_to_light.items() if k != v}
                for lbl in self.findChildren(_QLabel):
                    ss = lbl.styleSheet()
                    if not ss or 'background: #000' in ss or 'background:#000' in ss:
                        continue
                    new_ss = ss
                    for old_c, new_c in light_to_dark.items():
                        new_ss = new_ss.replace(old_c, new_c)
                    if new_ss != ss:
                        lbl.setStyleSheet(new_ss)
            except Exception:
                pass

        self._refresh_tab_scroll_arrows()

    def _refresh_tab_scroll_arrows(self) -> None:
        # Tab-bar scroll arrows are QToolButtons; keep them visible in both themes.
        try:
            from .tab_scroll import style_tab_scroll_buttons
            style_tab_scroll_buttons(self, self._theme)
        except Exception:
            pass

    def _wrap_slider(self, slider: QSlider, label: QLabel) -> QWidget:
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(6)
        l.addWidget(slider, 1)
        label.setMinimumWidth(62)
        l.addWidget(label)
        return w

    def _plane_name_from_normal(self, normal) -> str:
        try:
            a = np.abs(np.asarray(normal, dtype=float)).reshape(3)
            idx = int(np.argmax(a))
            return ['Sagittal', 'Coronal', 'Axial'][idx]
        except Exception:
            return ''

    def _update_view_orientation_labels(self):
        g = getattr(self, '_geometry', None)
        if g is None:
            return
        try:
            axial_name = self._plane_name_from_normal(g.slice_dir)
            coronal_name = self._plane_name_from_normal(g.col_dir)
            sagittal_name = self._plane_name_from_normal(g.row_dir)
            # Update display labels only (internal keys remain axial/coronal/sagittal)
            if axial_name and hasattr(self.axial, 'title_label'):
                self.axial.title_label.setText(axial_name)
            if coronal_name and hasattr(self.coronal, 'title_label'):
                self.coronal.title_label.setText(coronal_name)
            if sagittal_name and hasattr(self.sagittal, 'title_label'):
                self.sagittal.title_label.setText(sagittal_name)
        except Exception:
            pass

    # ------------------------------------------------------------------ volume/engine
    def _build_volume(self) -> None:
        imgs = [im for im in self.images if getattr(im, "modality_pixels", None) is not None and im.modality_pixels.ndim == 2]
        if not imgs:
            self.info_text.setPlainText("No suitable images to build a volume.")
            return

        rows, cols = imgs[0].rows, imgs[0].cols
        filtered = [im for im in imgs if im.rows == rows and im.cols == cols]
        if len(filtered) < 2:
            self.info_text.setPlainText("Need at least 2 slices with same dimensions for MPR.")
            return

        def key(im: DicomImage):
            loc = im.slice_location if im.slice_location is not None else float("inf")
            inst = im.instance_number if im.instance_number is not None else 10**9
            # Multi-frame files share InstanceNumber across frames; the frame
            # index keeps the native frame order as the tiebreaker.
            return (loc, inst, int(getattr(im, "frame_index", 0) or 0))

        filtered.sort(key=key)
        volume = np.stack([im.modality_pixels for im in filtered], axis=0).astype(np.float32)
        geometry = geometry_from_images(filtered)
        self._volume = volume
        self._geometry = geometry
        self.engine = MPREngine(volume, geometry)
        self._update_view_orientation_labels()

        # Initial W/L from middle slice
        mid = filtered[len(filtered) // 2]
        wc = float(getattr(mid, "window_center", 40.0))
        ww = float(getattr(mid, "window_width", 400.0))
        self.wc_slider.blockSignals(True); self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(wc))); self.ww_slider.setValue(int(round(max(1, ww))))
        self.wc_slider.blockSignals(False); self.ww_slider.blockSignals(False)
        self._wc = wc
        self._ww = ww
        self.wc_label.setText(str(int(round(wc))))
        self.ww_label.setText(str(int(round(ww))))

        z, y, x = volume.shape
        self.slice_axial.setRange(0, z - 1)
        self.slice_coronal.setRange(0, y - 1)
        self.slice_sagittal.setRange(0, x - 1)
        self.engine.set_crosshair_voxel(z // 2, y // 2, x // 2)
        self._sync_slice_sliders()

        # geometry info
        info_lines = [
            "MPR Volume Geometry",
            "====================",
            geometry.describe(),
            f"Volume shape (z,y,x): {volume.shape}",
            f"Value range: {float(np.min(volume)):.1f} .. {float(np.max(volume)):.1f}",
            f"Modality: {getattr(filtered[0], 'modality', '')}",
            f"Series: {getattr(filtered[0], 'series_description', '')}",
            f"Orientation: {geometry.orientation_label}",
            "",
            "Warnings:",
        ]
        if geometry.warnings:
            info_lines.extend([f"- {w}" for w in geometry.warnings])
        else:
            info_lines.append("- none")
        info_lines += [
            "",
            "Interpolation available: " + ", ".join(available_interpolations()),
            "Reconstruction: numpy resampling (patient-space plane sampling)",
            "Note: Advanced modes (CPR, double-oblique controls) are provided as practical tools; validate before clinical use.",
        ]
        self.info_text.setPlainText("\n".join(info_lines))
        self.spacing_info.setText(f"{geometry.spacing_row:.3f}/{geometry.spacing_col:.3f}/{geometry.spacing_slice:.3f} mm")
        self.orientation_info.setText(geometry.orientation_label)
        self.bottom_orient.setText(f"Orient: {geometry.orientation_label}")
        self.bottom_interval.setText(f"Interval: {geometry.spacing_slice:.2f} mm")

    def _wire(self) -> None:
        self.wc_slider.valueChanged.connect(self._on_wl_changed)
        self.ww_slider.valueChanged.connect(self._on_wl_changed)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.slab_spin.valueChanged.connect(self._on_mode_changed)
        self.interp_combo.currentTextChanged.connect(self._on_interp_changed)
        self.chk_crosshair.toggled.connect(self._on_crosshair_toggled)
        self.btn_reset.clicked.connect(self._reset)
        self.btn_export.clicked.connect(self._export_view)

        self.recon_combo.currentTextChanged.connect(self._on_recon_changed)
        self.fourth_combo.currentTextChanged.connect(self._on_fourth_changed)
        self.measure_combo.currentTextChanged.connect(self._on_measure_changed)
        self.btn_finish_measure.clicked.connect(self._finish_measure)
        self.btn_clear_measure.clicked.connect(self._clear_measures)

        self.slice_axial.valueChanged.connect(lambda v: self._on_slice_changed('axial', v))
        self.slice_coronal.valueChanged.connect(lambda v: self._on_slice_changed('coronal', v))
        self.slice_sagittal.valueChanged.connect(lambda v: self._on_slice_changed('sagittal', v))

        self.rot_axial.valueChanged.connect(self._on_rotation_changed)
        self.rot_coronal.valueChanged.connect(self._on_rotation_changed)
        self.rot_sagittal.valueChanged.connect(self._on_rotation_changed)

        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp.pointPicked.connect(self._on_point_picked)
            vp.mouseMoved.connect(self._on_mouse_moved)
            vp.doubleClicked.connect(lambda v=vp: self._toggle_maximize(v))

        self.btn_preset_brain.clicked.connect(lambda: self._apply_preset('brain'))
        self.btn_preset_spine.clicked.connect(lambda: self._apply_preset('spine'))
        self.btn_preset_chest.clicked.connect(lambda: self._apply_preset('chest'))
        self.btn_preset_abd.clicked.connect(lambda: self._apply_preset('abdomen'))
        self.btn_toggle_panel.toggled.connect(self._toggle_right_panel)

    # ------------------------------------------------------------------ events
    def _on_wl_changed(self, _=None):
        self._wc = float(self.wc_slider.value())
        self._ww = float(max(1, self.ww_slider.value()))
        self.wc_label.setText(str(int(self._wc)))
        self.ww_label.setText(str(int(self._ww)))
        self.bottom_wl.setText(f"WL/WW: {int(self._wc)}/{int(self._ww)}")
        self._refresh_all()

    def _on_mode_changed(self, _=None):
        if not self.engine:
            return
        mode = self.mode_combo.currentText()
        mapping = {"MPR": "mpr", "MIP": "mip", "MinIP": "minip", "AIP/Mean": "aip"}
        self.engine.slab_mode = mapping.get(mode, "mpr")
        self.engine.slab_thickness_mm = float(self.slab_spin.value())
        if self.engine.slab_mode != "mpr" and self.engine.slab_thickness_mm < 0.5:
            self.engine.slab_thickness_mm = 5.0
            self.slab_spin.blockSignals(True)
            self.slab_spin.setValue(5.0)
            self.slab_spin.blockSignals(False)
        self.bottom_thickness.setText(f"Thickness: {self.engine.slab_thickness_mm:.1f} mm ({mode})")
        self._refresh_all()

    def _on_interp_changed(self, _=None):
        if not self.engine:
            return
        self.engine.interpolation = self.interp_combo.currentText()
        self.bottom_interp.setText(f"Interp: {self.engine.interpolation}")
        self._refresh_all()

    def _on_crosshair_toggled(self, checked: bool):
        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp._show_crosshair = checked
        self.bottom_crosshair.setText(f"Crosshair: {'on' if checked else 'off'}")
        self._refresh_all()

    def _on_recon_changed(self, mode: str):
        if mode == "Oblique MPR":
            self.fourth_combo.setCurrentText("Oblique")
        elif mode == "Curved Planar (CPR)":
            self.fourth_combo.setCurrentText("CPR Straightened")
            self.measure_combo.setCurrentText("CPR Centreline Points")
        elif mode == "Thick Slab":
            if self.slab_spin.value() < 1.0:
                self.slab_spin.setValue(10.0)
            if self.mode_combo.currentText() == "MPR":
                self.mode_combo.setCurrentText("MIP")
        self._refresh_all()

    def _on_fourth_changed(self, mode: str):
        # swap 4th viewport between oblique widget and 3D volume widget
        if mode == "3D Volume":
            if self.volume_view is None:
                self.oblique.setVisible(True)
                self.oblique.title_label.setText("3D Volume")
                self.oblique.info_label.setText("VTK 3D volume is unavailable in this environment.")
                self._refresh_all()
                return
            if self.volume_view.parent() is None:
                self._view_layout.rows[1].insertWidget(1, self.volume_view)
            self.oblique.setVisible(False)
            self.volume_view.setVisible(True)
            # volume_view is always None in this build (VTK 3D removed), so the
            # above branch only runs if a volume_view is ever re-attached; the
            # former _sync_3d_volume() helper was dead code referencing an
            # undefined vtk_available() and has been removed.
        else:
            if self.volume_view is not None:
                self.volume_view.setVisible(False)
                if self.volume_view.parent() is not None:
                    self.volume_view.setParent(None)
                    self.volume_view.setParent(self)
                    self.volume_view.setVisible(False)
            self.oblique.setVisible(True)
        self._refresh_all()

    def _on_measure_changed(self, mode: str):
        mapping = {
            "None (Navigate)": "none",
            "Distance": "distance",
            "Angle": "angle",
            "Area (Polygon)": "area",
            "Polyline / Length": "polyline",
            "CPR Centreline Points": "cpr",
        }
        m = mapping.get(mode, "none")
        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp.set_measure_mode(m)

    def _finish_measure(self):
        mode = self.measure_combo.currentText()
        if mode == "CPR Centreline Points":
            # gather CPR points from whichever viewport has them
            pts = []
            for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
                if vp._measure_mode == "cpr" and vp._draft_points:
                    pts = list(vp._draft_points)
                    vp._draft_points.clear()
                    vp._update_scaled()
                    break
            if len(pts) >= 2:
                self._cpr_points = pts
                for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
                    vp.set_cpr_points(self._cpr_points)
                self.cpr_status.setText(f"Centreline defined with {len(pts)} points. Press 'Build CPR' to generate straightened view.")
                self._build_cpr()
            return

        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            m = vp.finish_draft()
            if m is not None:
                self.measure_list.addItem(f"{m.kind}: {m.label} ({m.plane})")
                return

    def _clear_measures(self):
        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp.clear_measurements()
        self.measure_list.clear()

    def _on_slice_changed(self, plane_name: str, value: int):
        if not self.engine or self._loading:
            return
        self.engine.set_slice_index(plane_name, value)
        self._sync_slice_sliders(exclude=plane_name)
        self._schedule_refresh(immediate=False)

    def _on_rotation_changed(self, _=None):
        if not self.engine:
            return
        self.engine.oblique_axial_deg = float(self.rot_axial.value())
        self.engine.oblique_coronal_deg = float(self.rot_coronal.value())
        self.engine.oblique_sagittal_deg = float(self.rot_sagittal.value())
        self._refresh_all()

    def _on_interval_changed(self, value: int):
        step = max(1, int(value))
        self.slice_axial.setSingleStep(step)
        self.slice_coronal.setSingleStep(step)
        self.slice_sagittal.setSingleStep(step)
        self.bottom_interval.setText(f"Interval: {step} slice(s) / {self.engine.geometry.spacing_slice*step:.2f} mm" if self.engine else f"Interval: {step}")

    def _schedule_refresh(self, immediate: bool = False):
        if immediate:
            self._refresh_timer.stop()
            self._refresh_all()
        else:
            if not self._refresh_timer.isActive():
                self._refresh_timer.start()

    def _on_point_picked(self, plane_name: str, patient_point: np.ndarray):
        if not self.engine:
            return
        if self.chk_lock_crosshair.isChecked():
            return
        # Ignore picks from CPR straightened display (dummy plane)
        if plane_name == "oblique" and self.fourth_combo.currentText() == "CPR Straightened":
            return
        # set crosshair to picked point (keep it in 3D)
        self.engine.crosshair_patient = np.asarray(patient_point, dtype=np.float64)
        self._sync_slice_sliders()
        self._schedule_refresh(immediate=False)

    def set_external_tool(self, tool: str) -> None:
        self._external_tool = str(tool or 'select')
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            if v is not None and hasattr(v, 'set_external_tool'):
                try:
                    v.set_external_tool(tool)
                except Exception:
                    pass

    def _toggle_right_panel(self, checked: bool):
        if hasattr(self, '_right_panel') and self._right_panel is not None:
            self._right_panel.setVisible(checked)

    def _on_mouse_moved(self, plane_name: str, patient_point: np.ndarray):
        if not self.engine:
            return
        p = np.asarray(patient_point, dtype=np.float64)
        z, y, x = self.engine.geometry.patient_to_voxel(p)
        # Show coordinates (LPS mm + voxel)
        self.bottom_coord.setText(
            f"Patient L/R:{p[0]:.1f} A/P:{p[1]:.1f} S/I:{p[2]:.1f} mm | voxel z:{z:.1f} y:{y:.1f} x:{x:.1f}"
        )

    def _reset(self):
        if not self.engine:
            return
        self.engine.reset_crosshair()
        self.rot_axial.setValue(0.0)
        self.rot_coronal.setValue(0.0)
        self.rot_sagittal.setValue(0.0)
        self.slab_spin.setValue(0.0)
        self.mode_combo.setCurrentText("MPR")
        self.recon_combo.setCurrentText("Standard MPR")
        self._sync_slice_sliders()
        self._refresh_all()

    def _toggle_maximize(self, view: MPRViewport) -> None:
        maximized = self._view_layout.toggle_maximize(view)
        self._maximized_view = view if maximized else None
        for v in (self.axial, self.coronal, self.sagittal, self.oblique):
            v.hint_label.setText("Double-click: restore" if maximized and v is view else "Double-click: maximize")
        if not maximized:
            self._on_fourth_changed(self.fourth_combo.currentText())
        self._refresh_all()

    def _export_view(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export MPR Screenshot", "mpr_screenshot.png", "PNG Image (*.png)")
        if not path:
            return
        pix = self.grab()
        if not pix.save(path):
            notifications.warning(self, "Export failed", "Could not save screenshot.")

    def _add_landmark(self):
        if not self.engine:
            return
        p = self.engine.crosshair_patient
        z, y, x = self.engine.crosshair_voxel()
        name = f"Landmark {len(self.localization.landmarks) + 1}"
        lm = self.localization.add_landmark(name=name, patient_xyz=[float(p[0]), float(p[1]), float(p[2])], voxel_zyx=[z, y, x], category="MPR")
        self.measure_list.addItem(f"Landmark: {lm.landmark_id} {lm.name} @ LPS({p[0]:.1f},{p[1]:.1f},{p[2]:.1f})mm")
        self.bottom_coord.setText(f"Landmark added: {lm.landmark_id} {self.engine.patient_coord_label()}")

    def _export_landmarks(self):
        if not self.localization.landmarks:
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
            notifications.information(self, "Landmarks exported", f"Saved: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    # ------------------------------------------------------------------ rendering
    def _sync_slice_sliders(self, exclude: Optional[str] = None):
        if not self.engine:
            return
        self._loading = True
        try:
            z, y, x = self.engine.crosshair_voxel()
            zi = int(round(np.clip(z, 0, self.engine.geometry.slices - 1)))
            yi = int(round(np.clip(y, 0, self.engine.geometry.rows - 1)))
            xi = int(round(np.clip(x, 0, self.engine.geometry.cols - 1)))
            if exclude != 'axial':
                self.slice_axial.setValue(zi)
            if exclude != 'coronal':
                self.slice_coronal.setValue(yi)
            if exclude != 'sagittal':
                self.slice_sagittal.setValue(xi)
            self.lbl_axial.setText(f"{zi + 1} / {self.engine.geometry.slices}")
            self.lbl_coronal.setText(f"{yi + 1} / {self.engine.geometry.rows}")
            self.lbl_sagittal.setText(f"{xi + 1} / {self.engine.geometry.cols}")
            self.bottom_slice.setText(f"Slice: A {zi+1}/{self.engine.geometry.slices}  C {yi+1}/{self.engine.geometry.rows}  S {xi+1}/{self.engine.geometry.cols}")
        finally:
            self._loading = False

    def _plane_info(self, plane: PlaneState, index: int, total: int) -> str:
        mode = self.mode_combo.currentText()
        return f"Slice {index+1}/{total}  ·  {mode}  ·  {plane.spacing_u:.2f}×{plane.spacing_v:.2f} mm/px"

    def _refresh_all(self):
        if not self.engine:
            return
        # Build planes
        axial_p = self.engine.make_axial_plane()
        coronal_p = self.engine.make_coronal_plane()
        sagittal_p = self.engine.make_sagittal_plane()

        # Extract slices
        axial_arr = self.engine.extract_plane(axial_p)
        coronal_arr = self.engine.extract_plane(coronal_p)
        sagittal_arr = self.engine.extract_plane(sagittal_p)

        # Crosshair uv for each plane
        ch = self.engine.crosshair_patient
        axial_uv = axial_p.project_patient_to_uv(ch)
        coronal_uv = coronal_p.project_patient_to_uv(ch)
        sagittal_uv = sagittal_p.project_patient_to_uv(ch)

        z, y, x = self.engine.crosshair_voxel()
        zi = int(round(np.clip(z, 0, self.engine.geometry.slices - 1)))
        yi = int(round(np.clip(y, 0, self.engine.geometry.rows - 1)))
        xi = int(round(np.clip(x, 0, self.engine.geometry.cols - 1)))

        self.axial.set_plane(axial_p)
        self.coronal.set_plane(coronal_p)
        self.sagittal.set_plane(sagittal_p)

        self.axial.set_image(_np_to_qimage(_normalize_to_u8(axial_arr, self._wc, self._ww)), axial_uv,
                             self._plane_info(axial_p, zi, self.engine.geometry.slices), f"Z={zi+1}")
        self.coronal.set_image(_np_to_qimage(_normalize_to_u8(coronal_arr, self._wc, self._ww)), coronal_uv,
                               self._plane_info(coronal_p, yi, self.engine.geometry.rows), f"Y={yi+1}")
        self.sagittal.set_image(_np_to_qimage(_normalize_to_u8(sagittal_arr, self._wc, self._ww)), sagittal_uv,
                                self._plane_info(sagittal_p, xi, self.engine.geometry.cols), f"X={xi+1}")

        # 4th view
        mode4 = self.fourth_combo.currentText()
        if mode4 == "3D Volume" and self.volume_view is not None and self.volume_view.isVisible():
            # keep 3D in sync (lightweight)
            try:
                self.volume_view.set_window_level(self._wc, self._ww)
            except Exception:
                pass
        elif mode4 == "3D Volume" and self.volume_view is None:
            self.oblique.title_label.setText("3D Volume")
            self.oblique.info_label.setText("VTK 3D volume is unavailable in this environment.")
        elif mode4 == "CPR Straightened":
            self._render_cpr_view()
        else:
            # Oblique
            ob_p = self.engine.make_oblique_plane()
            ob_arr = self.engine.extract_plane(ob_p)
            ob_uv = ob_p.project_patient_to_uv(ch)
            self.oblique.set_plane(ob_p)
            self.oblique.title_label.setText("Oblique")
            self.oblique.set_image(_np_to_qimage(_normalize_to_u8(ob_arr, self._wc, self._ww)), ob_uv,
                                   f"Oblique | yaw {self.engine.oblique_axial_deg:.1f}° pitch {self.engine.oblique_coronal_deg:.1f}° roll {self.engine.oblique_sagittal_deg:.1f}°",
                                   "oblique")

        self.bottom_coord.setText(f"Patient: {self.engine.patient_coord_label()}")
        self.bottom_thickness.setText(f"Thickness: {self.engine.slab_thickness_mm:.1f} mm ({self.mode_combo.currentText()})")
        self.slice_thickness_label.setText(f"{max(self.engine.geometry.spacing_slice, self.engine.slab_thickness_mm):.2f} mm")

    # ------------------------------------------------------------------ CPR
    def _clear_cpr(self):
        self._cpr_points = []
        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp.set_cpr_points([])
            if vp._measure_mode == "cpr":
                vp._draft_points.clear()
                vp._update_scaled()
        self.cpr_status.setText("Centreline cleared.")
        self.cpr_info.setText("")
        if self.fourth_combo.currentText() == "CPR Straightened":
            self._refresh_all()

    def _build_cpr(self):
        if len(self._cpr_points) < 2:
            self.cpr_status.setText("Need at least 2 centreline points.")
            return
        self.cpr_status.setText(f"CPR centreline: {len(self._cpr_points)} points. Straightened view rendered in 4th viewport.")
        # mark cross-sections
        length = sum(float(np.linalg.norm(self._cpr_points[i] - self._cpr_points[i-1])) for i in range(1, len(self._cpr_points)))
        self.cpr_info.setText(f"Centreline length: {length:.2f} mm\nPoints: {len(self._cpr_points)}\nCross-section: perpendicular to local tangent (simplified).")
        for vp in (self.axial, self.coronal, self.sagittal, self.oblique):
            vp.set_cpr_points(self._cpr_points)
        self.fourth_combo.setCurrentText("CPR Straightened")
        self._refresh_all()

    def _render_cpr_view(self):
        """Render a simple straightened CPR into the 4th viewport."""
        if not self.engine or len(self._cpr_points) < 2:
            # show placeholder
            self.oblique.title_label.setText("CPR Straightened")
            self.oblique.info_label.setText("Define a centreline (CPR Centreline Points mode) then click Finish/Build CPR.")
            return

        pts = [np.asarray(p, dtype=np.float64) for p in self._cpr_points]
        # Resample centreline to uniform spacing
        spacing = min(self.engine.geometry.spacing_row, self.engine.geometry.spacing_col, self.engine.geometry.spacing_slice)
        spacing = max(0.5, float(spacing))

        # cumulative lengths
        cum = [0.0]
        for i in range(1, len(pts)):
            cum.append(cum[-1] + float(np.linalg.norm(pts[i] - pts[i-1])))
        total = cum[-1]
        if total < 1e-6:
            return
        n_samples = max(10, int(np.ceil(total / spacing)) + 1)
        s_vals = np.linspace(0.0, total, n_samples)

        # interpolate points
        sampled = []
        for s in s_vals:
            # find segment
            seg = 0
            for i in range(1, len(cum)):
                if cum[i] >= s:
                    seg = i - 1
                    break
                seg = i - 1
            s0, s1 = cum[seg], cum[seg + 1]
            t = 0.0 if abs(s1 - s0) < 1e-8 else (s - s0) / (s1 - s0)
            p = pts[seg] * (1 - t) + pts[seg + 1] * t
            sampled.append(p)
        sampled = np.array(sampled, dtype=np.float64)

        # Build straightened CPR: for each centreline point, sample a line perpendicular to tangent.
        # Use a stable in-plane normal. Default perpendicular in axial-ish plane using volume row/col dirs.
        # tangent
        tangents = np.zeros_like(sampled)
        for i in range(len(sampled)):
            if i == 0:
                t = sampled[1] - sampled[0]
            elif i == len(sampled) - 1:
                t = sampled[-1] - sampled[-2]
            else:
                t = sampled[i + 1] - sampled[i - 1]
            n = float(np.linalg.norm(t))
            tangents[i] = t / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])

        # choose reference "up" as slice_dir (or Z)
        ref_up = self.engine.geometry.slice_dir.copy()
        width_mm = max(40.0, min(self.engine.geometry.rows * self.engine.geometry.spacing_row,
                                 self.engine.geometry.cols * self.engine.geometry.spacing_col) * 0.6)
        half_w = width_mm / 2.0
        n_w = max(32, int(np.ceil(width_mm / spacing)))
        w_offsets = np.linspace(-half_w, half_w, n_w)

        # sample CPR image: rows = along centreline, cols = perpendicular width
        out = np.zeros((n_samples, n_w), dtype=np.float32)
        for i in range(n_samples):
            tan = tangents[i]
            # perpendicular direction: cross(tangent, ref_up) gives lateral
            lateral = np.cross(tan, ref_up)
            ln = float(np.linalg.norm(lateral))
            if ln < 1e-6:
                lateral = np.cross(tan, self.engine.geometry.row_dir)
                ln = float(np.linalg.norm(lateral))
            if ln < 1e-6:
                lateral = np.array([1.0, 0.0, 0.0])
                ln = 1.0
            lateral = lateral / ln
            # sample points
            coords = sampled[i][None, :] + lateral[None, :] * w_offsets[:, None]  # (n_w,3)
            # convert to voxel coords
            A = np.column_stack([
                self.engine.geometry.row_dir * self.engine.geometry.spacing_col,
                self.engine.geometry.col_dir * self.engine.geometry.spacing_row,
                self.engine.geometry.slice_dir * self.engine.geometry.spacing_slice,
            ])
            rel = (coords.T - self.engine.geometry.origin.reshape(3, 1))
            try:
                sol = np.linalg.solve(A, rel)  # x,y,z
            except Exception:
                sol = np.vstack([
                    (rel * self.engine.geometry.row_dir.reshape(3, 1)).sum(axis=0) / max(self.engine.geometry.spacing_col, 1e-8),
                    (rel * self.engine.geometry.col_dir.reshape(3, 1)).sum(axis=0) / max(self.engine.geometry.spacing_row, 1e-8),
                    (rel * self.engine.geometry.slice_dir.reshape(3, 1)).sum(axis=0) / max(self.engine.geometry.spacing_slice, 1e-8),
                ])
            x = sol[0]; y = sol[1]; z = sol[2]
            # trilinear sample (reuse engine's interpolation via direct call)
            from ..mpr.resampling import _trilinear_sample, _nearest_sample
            vox = np.vstack([z, y, x])
            if self.engine.interpolation == "nearest":
                vals = _nearest_sample(self.engine.volume, vox, cval=0.0)
            else:
                vals = _trilinear_sample(self.engine.volume, vox, cval=0.0)
            out[i, :] = vals

        # Display CPR as image (rows=distance along centreline, cols=width)
        img = _np_to_qimage(_normalize_to_u8(out, self._wc, self._ww))
        # build a fake plane for overlay mapping (not meaningful for picking, but avoids crashes)
        # Use a simple plane state
        origin = sampled[0]
        axis_u = np.array([1.0, 0.0, 0.0])  # dummy
        axis_v = np.array([0.0, 1.0, 0.0])
        plane = PlaneState("CPR", origin_patient=origin, axis_u=axis_u, axis_v=axis_v,
                           spacing_u=spacing, spacing_v=spacing, width=out.shape[1], height=out.shape[0])
        self.oblique.set_plane(plane)
        self.oblique.title_label.setText("CPR (Straightened)")
        # no crosshair meaning here
        self.oblique.set_image(img, None,
                               f"Straightened CPR | length {total:.1f} mm | width {width_mm:.1f} mm | samples {n_samples}x{n_w}",
                               f"{total:.1f}mm")
        # store cross section info
        self.cpr_info.setText(
            f"Centreline length: {total:.2f} mm\n"
            f"Points: {len(self._cpr_points)}\n"
            f"CPR size: {n_samples} (along) x {n_w} (width) px\n"
            f"Sampling spacing: {spacing:.2f} mm\n"
            f"Cross-section: perpendicular to local tangent (simplified straightened CPR)."
        )

    # ------------------------------------------------------------------ presets
    def _apply_preset(self, name: str):
        if not self.engine:
            return
        name = name.lower()
        if name == "brain":
            self._wc, self._ww = 40.0, 80.0
        elif name == "spine":
            self._wc, self._ww = 300.0, 1500.0
        elif name == "chest":
            self._wc, self._ww = -600.0, 1500.0
        elif name == "abdomen":
            self._wc, self._ww = 40.0, 400.0
        else:
            return
        self.wc_slider.blockSignals(True); self.ww_slider.blockSignals(True)
        self.wc_slider.setValue(int(round(self._wc)))
        self.ww_slider.setValue(int(round(max(1, self._ww))))
        self.wc_slider.blockSignals(False); self.ww_slider.blockSignals(False)
        self.wc_label.setText(str(int(round(self._wc))))
        self.ww_label.setText(str(int(round(self._ww))))
        self.bottom_wl.setText(f"WL/WW: {int(self._wc)}/{int(self._ww)}")
        self._refresh_all()
