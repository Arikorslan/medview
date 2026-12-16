"""Segmentation window: threshold/region-grow segmentation with 3D preview."""
from __future__ import annotations

from .resizable_views import ResizableViews
from .view_overlay import ImageOverlay, style_image_labels
from .. import notifications
import logging


from typing import Optional
import json

import numpy as np
from PySide6.QtCore import Qt, Signal, QObject, QThread, QTimer
from pathlib import Path
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QTransform
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSizePolicy, QComboBox, QSpinBox, QPushButton, QFormLayout,
    QFileDialog, QMessageBox, QCheckBox, QSplitter, QFrame, QTabWidget, QLineEdit,
    QProgressBar, QTextEdit, QMenu, QProgressDialog, QApplication,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView, QScrollArea, QToolButton, QToolTip,
    QInputDialog,
)

from ..dicom_loader import DicomImage
from .mpr_dialog import _normalize_to_u8, _estimate_slice_spacing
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


# ---------------------------------------------------------------------------
# Undo-history snapshot storage
#
# Snapshots used to hold uncompressed full-volume copies. A 512x512x300 CT
# label volume is ~78 MB, so 30 snapshots could exceed 2 GB. Snapshots are now
# stored compressed (zlib, lossless): small arrays stay raw, larger ones are
# compressed and unpacked transparently on restore.
# ---------------------------------------------------------------------------

_HISTORY_COMPRESS_THRESHOLD = 1_048_576  # bytes; below this, keep arrays raw


def _medview_version() -> str:
    """Application version recorded in segment provenance."""
    try:
        from .. import __version__
        return str(__version__)
    except Exception:
        return "0.2.0"


def _remove_temp_dir(path) -> None:
    """Best-effort recursive delete of an AI export temp directory.

    The AI hand-off writes a copy of the patient volume to a per-run temp
    directory; these copies must not be left behind after the job ends.
    """
    try:
        import shutil
        p = str(path or "").strip()
        if p and Path(p).exists():
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


def _pack_history_array(arr) -> dict:
    """Return an opaque, usually-compressed snapshot payload for ``arr``."""
    a = np.array(arr, copy=True, order='C')
    raw = a.tobytes()
    if len(raw) < _HISTORY_COMPRESS_THRESHOLD:
        return {'raw': a}
    import zlib
    return {'z': zlib.compress(raw, 1), 'shape': tuple(int(v) for v in a.shape), 'dtype': str(a.dtype)}


def _unpack_history_array(obj):
    """Inverse of :func:`_pack_history_array`; also accepts plain arrays/dicts."""
    if isinstance(obj, dict):
        if 'raw' in obj:
            return np.asarray(obj['raw'])
        if 'z' in obj:
            import zlib
            raw = zlib.decompress(obj['z'])
            return np.frombuffer(raw, dtype=np.dtype(str(obj.get('dtype') or 'uint8'))).reshape(tuple(obj['shape'])).copy()
    return np.asarray(obj)


def _history_snapshot_nbytes(snap) -> int:
    """Memory held by a history snapshot (compressed payload bytes)."""
    total = 0
    try:
        if isinstance(snap, dict):
            for key in ('mask', 'labels'):
                v = snap.get(key)
                if isinstance(v, dict):
                    if 'z' in v:
                        total += len(v['z'])
                    elif 'raw' in v:
                        total += int(np.asarray(v['raw']).nbytes)
                elif isinstance(v, np.ndarray):
                    total += int(v.nbytes)
        elif isinstance(snap, np.ndarray):
            total += int(snap.nbytes)
    except Exception:
        pass
    return total


class _CollapsibleSection(QWidget):
    """Small collapsible section with a header toggle and content area."""

    def __init__(self, title: str, parent=None, expanded: bool = True):
        super().__init__(parent)
        self._toggle = QToolButton(self)
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(expanded)
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self._toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._toggle.setStyleSheet(
            "QToolButton { border: 1px solid #999999; border-radius: 4px; font-weight: 600; padding: 6px 8px; text-align: left; }"
            "QToolButton:hover { background: rgba(127,127,127,0.08); }"
        )
        self._toggle.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 6, 8, 8)
        self._content_layout.setSpacing(6)
        self._content.setVisible(expanded)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._toggle)
        layout.addWidget(self._content)

    def _on_toggled(self, checked: bool):
        self._toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._content.setVisible(bool(checked))

    def content_layout(self):
        return self._content_layout

    def content_widget(self):
        return self._content


class _AIWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self):
        try:
            result = self._fn(*self._args, **self._kwargs)
            if not isinstance(result, dict):
                result = {"result": result}
            self.finished.emit(result)
        except Exception as e:
            self.failed.emit(str(e))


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
        self._view_rotation = 0  # 0/90/180/270
        self._view_flip_h = False
        self._view_flip_v = False
        self._context_menu_open = False
        self._context_menu_last_close = 0.0
        # Per-view cine playback (driven from the right-click context menu).
        self._cine_timer = None
        self._cine_playing = False
        self._cine_fps = 10
        self._zoom_factor = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._panning = False
        self._pan_last = None
        self._hover_img_point = None  # (x,y) in original image coords
        self._transformed_image_size = (1, 1)
        # Manual width/height size factors (1.0 = fitted size) for correcting
        # the displayed aspect ratio of derived / rescaled views.
        self._size_w = 1.0
        self._size_h = 1.0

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
        self.hint_label = QLabel("Click: seed · Double-click: maximize")
        self.info_label = QLabel("")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self._overlay = ImageOverlay(self, has_slider=True)

    def _view_transform_params(self):
        # returns (rotation_deg, flip_h, flip_v)
        return (int(getattr(self, '_view_rotation', 0)) % 360,
                bool(getattr(self, '_view_flip_h', False)),
                bool(getattr(self, '_view_flip_v', False)))

    def _transformed_pixmap_and_crosshair(self, pixmap: QPixmap, crosshair_x=None, crosshair_y=None):
        rot, flip_h, flip_v = self._view_transform_params()
        img = pixmap.toImage()
        w, h = img.width(), img.height()
        cx2, cy2 = crosshair_x, crosshair_y

        # Flips first
        if flip_h or flip_v:
            img = img.mirrored(flip_h, flip_v)
            if cx2 is not None and cy2 is not None:
                if flip_h:
                    cx2 = (w - 1) - float(cx2)
                if flip_v:
                    cy2 = (h - 1) - float(cy2)

        # Rotation (Qt positive = clockwise on screen)
        rot = rot % 360
        if rot == 90:
            img = img.transformed(QTransform().rotate(90), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = (h - 1 - float(cy2)), float(cx2)
        elif rot == 180:
            img = img.transformed(QTransform().rotate(180), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = (w - 1 - float(cx2)), (h - 1 - float(cy2))
        elif rot == 270:
            img = img.transformed(QTransform().rotate(270), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = float(cy2), (w - 1 - float(cx2))

        return QPixmap.fromImage(img), cx2, cy2

    def _inverse_transform_image_point(self, x: float, y: float, w: int, h: int):
        # x,y are in transformed-image coordinates (before scaling to widget)
        rot, flip_h, flip_v = self._view_transform_params()
        # inverse rotation
        rx, ry = float(x), float(y)
        # Determine transformed size for inverse
        if rot % 360 in (90, 270):
            tw, th = h, w
        else:
            tw, th = w, h
        # Clamp to transformed bounds
        rx = max(0.0, min(tw - 1.0, rx))
        ry = max(0.0, min(th - 1.0, ry))
        if rot % 360 == 90:
            # forward: (x,y) -> (rh-1-y, x) with rw=rh_old? easier inverse:
            # inverse of 90 cw: 270 cw
            ox = ry
            oy = (tw - 1 - rx)
        elif rot % 360 == 180:
            ox = (tw - 1 - rx)
            oy = (th - 1 - ry)
        elif rot % 360 == 270:
            ox = (th - 1 - ry)
            oy = rx
        else:
            ox, oy = rx, ry
        # inverse flips (applied after flips in forward)
        if flip_h:
            ox = (w - 1) - ox
        if flip_v:
            oy = (h - 1) - oy
        ox = int(round(max(0, min(w - 1, ox))))
        oy = int(round(max(0, min(h - 1, oy))))
        return ox, oy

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
        # Apply view transform (flip/rotate) to pixmap and crosshair
        pm0 = self._pixmap
        cross_x = self._crosshair_x
        cross_y = self._crosshair_y
        pm, cx_t, cy_t = self._transformed_pixmap_and_crosshair(pm0, cross_x, cross_y)

        target = self.image_label.size()
        if target.width() <= 1 or target.height() <= 1:
            return
        base = pm.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        zf = max(0.2, min(10.0, float(getattr(self, '_zoom_factor', 1.0))))
        size_w = max(0.25, min(4.0, float(getattr(self, '_size_w', 1.0) or 1.0)))
        size_h = max(0.25, min(4.0, float(getattr(self, '_size_h', 1.0) or 1.0)))
        sw = max(1, int(round(base.width() * zf * size_w)))
        sh = max(1, int(round(base.height() * zf * size_h)))
        # IgnoreAspectRatio: the size factors may intentionally distort the
        # aspect ratio (that is the point of the Adjust Size control).
        scaled = pm.scaled(sw, sh, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)

        # Clamp pan so image doesn't get lost.
        max_pan_x = max(0, (scaled.width() - target.width()) // 2 + 80)
        max_pan_y = max(0, (scaled.height() - target.height()) // 2 + 80)
        self._pan_x = max(-max_pan_x, min(max_pan_x, int(getattr(self, '_pan_x', 0))))
        self._pan_y = max(-max_pan_y, min(max_pan_y, int(getattr(self, '_pan_y', 0))))

        xoff = (self.image_label.width() - scaled.width()) // 2 + self._pan_x
        yoff = (self.image_label.height() - scaled.height()) // 2 + self._pan_y
        self._display_rect = (xoff, yoff, scaled.width(), scaled.height())
        # Store transformed image size for coordinate mapping.
        self._transformed_image_size = (pm.width(), pm.height())

        sx = (scaled.width() / pm.width()) if pm.width() > 0 else 1.0
        sy = (scaled.height() / pm.height()) if pm.height() > 0 else 1.0
        has_crosshair = (cx_t is not None and cy_t is not None and pm.width() > 0 and pm.height() > 0)
        dlg = getattr(self, '_dialog', None)
        try:
            mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
        except Exception:
            mode_text = ''
        has_brush_cursor = ('Brush' in mode_text and getattr(self, '_hover_img_point', None) is not None)
        # Check for measurements on this view/slice.
        has_measurements = False
        plane = getattr(self, '_plane', None)
        slice_idx = int(self.slider.value()) if hasattr(self, 'slider') else None
        try:
            if dlg is not None and plane is not None and slice_idx is not None:
                ms = list(getattr(dlg, '_measurements', []) or [])
                am = getattr(dlg, '_active_measurement', None)
                if am is not None:
                    ms = ms + [am]
                has_measurements = any(isinstance(m, dict) and m.get('plane') == plane and int(m.get('slice', -999999)) == int(slice_idx) for m in ms)
        except Exception:
            has_measurements = False

        if (has_crosshair or has_measurements or has_brush_cursor) and pm.width() > 0 and pm.height() > 0:
            painted = QPixmap(scaled)
            p = QPainter(painted)

            if has_crosshair:
                cx = int(cx_t * sx)
                cy = int(cy_t * sy)
                pen = QPen(self._color)
                pen.setWidth(1)
                p.setPen(pen)
                p.drawLine(0, cy, painted.width(), cy)
                p.drawLine(cx, 0, cx, painted.height())

            # Draw measurements (length/angle/rect/ellipse) for this view/slice.
            try:
                if has_measurements and dlg is not None and plane is not None and slice_idx is not None:
                    ms = list(getattr(dlg, '_measurements', []) or [])
                    am = getattr(dlg, '_active_measurement', None)
                    if am is not None:
                        ms = ms + [am]
                    w0, h0 = self._image_size
                    rot, flip_h, flip_v = self._view_transform_params()

                    def _to_disp(pt):
                        px, py = float(pt[0]), float(pt[1])
                        # Apply same point transform as crosshair (without re-transforming pixmap).
                        if flip_h:
                            px = (w0 - 1) - px
                        if flip_v:
                            py = (h0 - 1) - py
                        if rot == 90:
                            tx, ty = (h0 - 1 - py), px
                        elif rot == 180:
                            tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                        elif rot == 270:
                            tx, ty = py, (w0 - 1 - px)
                        else:
                            tx, ty = px, py
                        return (int(tx * sx), int(ty * sy))

                    for m in ms:
                        if not isinstance(m, dict):
                            continue
                        if m.get('plane') != plane or int(m.get('slice', -999999)) != int(slice_idx):
                            continue
                        pts = m.get('points', [])
                        mtype = m.get('type')
                        pen_m = QPen(QColor(255, 220, 80))
                        pen_m.setWidth(2)
                        p.setPen(pen_m)
                        if mtype == 'length' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                p.drawLine(p1[0], p1[1], p2[0], p2[1])
                                # label in patient millimetres (calibrated from spacing)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    dx = (pts[1][0] - pts[0][0]); dy = (pts[1][1] - pts[0][1])
                                    txt = f"{(dx * dx + dy * dy) ** 0.5:.1f}px"
                                p.drawText((p1[0] + p2[0]) // 2 + 4, (p1[1] + p2[1]) // 2 - 4, txt)
                        elif mtype == 'rect' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
                                x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
                                p.drawRect(x1, y1, x2 - x1, y2 - y1)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    wpx = abs(pts[1][0] - pts[0][0]); hpx = abs(pts[1][1] - pts[0][1])
                                    txt = f"{wpx:.0f}x{hpx:.0f}px"
                                p.drawText(x1 + 3, max(12, y1 - 4), txt)
                        elif mtype == 'ellipse' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
                                x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
                                p.drawEllipse(x1, y1, x2 - x1, y2 - y1)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    wpx = abs(pts[1][0] - pts[0][0]); hpx = abs(pts[1][1] - pts[0][1])
                                    txt = f"{wpx:.0f}x{hpx:.0f}px"
                                p.drawText(x1 + 3, max(12, y1 - 4), txt)
                        elif mtype == 'angle' and len(pts) >= 3:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1]); p3 = _to_disp(pts[2])
                            if p1 and p2 and p3:
                                p.drawLine(p1[0], p1[1], p2[0], p2[1])
                                p.drawLine(p2[0], p2[1], p3[0], p3[1])
                                # angle at p2
                                import math
                                a1 = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                                a2 = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]))
                                ang = abs(a2 - a1)
                                if ang > 180:
                                    ang = 360 - ang
                                p.drawText(p2[0] + 6, p2[1] - 6, f"{ang:.1f}°")
            except Exception:
                pass

            # Slice labels overlay (DB-backed point annotations)
            try:
                if dlg is not None and bool(getattr(dlg, '_show_slice_labels', False)) and plane is not None and slice_idx is not None:
                    labels = dlg._labels_for_view(plane, slice_idx)
                    if labels:
                        w0, h0 = self._image_size
                        rot, flip_h, flip_v = self._view_transform_params()

                        def _to_disp_lbl(pt):
                            px, py = float(pt[0]), float(pt[1])
                            if flip_h:
                                px = (w0 - 1) - px
                            if flip_v:
                                py = (h0 - 1) - py
                            if rot == 90:
                                tx, ty = (h0 - 1 - py), px
                            elif rot == 180:
                                tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                            elif rot == 270:
                                tx, ty = py, (w0 - 1 - px)
                            else:
                                tx, ty = px, py
                            return (int(tx * sx), int(ty * sy))

                        for row in labels:
                            try:
                                lx = float(row.get('image_x', 0.0))
                                ly = float(row.get('image_y', 0.0))
                            except Exception:
                                continue
                            dx, dy = _to_disp_lbl((lx, ly))
                            # marker
                            pen_l = QPen(QColor(255, 215, 0))
                            pen_l.setWidth(2)
                            p.setPen(pen_l)
                            p.setBrush(Qt.BrushStyle.NoBrush)
                            p.drawEllipse(dx - 5, dy - 5, 10, 10)
                            p.drawLine(dx - 8, dy, dx + 8, dy)
                            p.drawLine(dx, dy - 8, dx, dy + 8)
                            # text
                            txt = str(row.get('text', 'Label'))
                            p.setPen(QPen(QColor(255, 245, 180)))
                            p.drawText(dx + 8, dy - 8, txt[:40])
            except Exception:
                pass

            # Brush cursor / size preview.
            try:
                if has_brush_cursor and dlg is not None:
                    hx, hy = self._hover_img_point
                    w0, h0 = self._image_size
                    rot, flip_h, flip_v = self._view_transform_params()
                    px, py = float(hx), float(hy)
                    if flip_h:
                        px = (w0 - 1) - px
                    if flip_v:
                        py = (h0 - 1) - py
                    if rot == 90:
                        tx, ty = (h0 - 1 - py), px
                    elif rot == 180:
                        tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                    elif rot == 270:
                        tx, ty = py, (w0 - 1 - px)
                    else:
                        tx, ty = px, py
                    cxp = int(tx * sx)
                    cyp = int(ty * sy)
                    # Brush radius is in image pixels; show in display pixels.
                    r_px = max(2, int(round(float(dlg.brush_size_spin.value()) * ((sx + sy) / 2.0))))
                    pen_c = QPen(QColor(255, 235, 120, 230))
                    pen_c.setWidth(1)
                    pen_c.setStyle(Qt.PenStyle.DashLine)
                    p.setPen(pen_c)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(int(cxp - r_px), int(cyp - r_px), int(2 * r_px), int(2 * r_px))
                    # center dot/crosshair
                    p.setPen(QPen(QColor(255, 235, 120, 230), 1))
                    p.drawLine(cxp - 4, cyp, cxp + 4, cyp)
                    p.drawLine(cxp, cyp - 4, cxp, cyp + 4)
            except Exception:
                pass

            p.end()
            scaled = painted

        # Use a canvas when zoomed/panned so the image can extend beyond label center.
        if (abs(zf - 1.0) > 1e-3 or abs(size_w - 1.0) > 1e-3 or abs(size_h - 1.0) > 1e-3
                or self._pan_x != 0 or self._pan_y != 0 or scaled.size() != target):
            canvas = QPixmap(target)
            canvas.fill(QColor(0, 0, 0))
            qp = QPainter(canvas)
            qp.drawPixmap(xoff, yoff, scaled)
            qp.end()
            self.image_label.setPixmap(canvas)
        else:
            self.image_label.setPixmap(scaled)

    def _menu_rotate_cw(self, _checked=False):
        self._apply_view_transform(rotate_delta=90)

    def _menu_rotate_ccw(self, _checked=False):
        self._apply_view_transform(rotate_delta=-90)

    def _menu_flip_h(self, _checked=False):
        self._apply_view_transform(flip_h=True)

    def _menu_flip_v(self, _checked=False):
        self._apply_view_transform(flip_v=True)

    def _menu_reset_transform(self, _checked=False):
        self._apply_view_transform(reset=True)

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

    def _menu_toggle_cine(self, _checked=False):
        self.toggle_cine()

    # ---------- per-view cine playback ----------
    def is_cine_playing(self) -> bool:
        return bool(getattr(self, '_cine_playing', False))

    def toggle_cine(self) -> None:
        """Start or stop cine (slice animation) for this view only."""
        if self.is_cine_playing():
            self.stop_cine()
        else:
            self.start_cine()

    def start_cine(self, fps: int | None = None) -> None:
        try:
            slider = self.slider
        except Exception:
            return
        if slider is None or slider.maximum() <= slider.minimum():
            self._show_cine_unavailable()
            return
        if fps is not None:
            self._cine_fps = max(1, min(60, int(fps)))
        if self._cine_timer is None:
            self._cine_timer = QTimer(self)
            self._cine_timer.timeout.connect(self._cine_step)
        # Start from the first slice so playback is predictable (same as the
        # main viewer's cine).
        slider.setValue(slider.minimum())
        self._cine_playing = True
        self._cine_timer.start(max(16, int(1000 / max(1, int(self._cine_fps)))))
        self._update_cine_hint()

    def stop_cine(self) -> None:
        self._cine_playing = False
        try:
            if self._cine_timer is not None:
                self._cine_timer.stop()
        except Exception:
            pass
        self._update_cine_hint()

    def set_cine_fps(self, fps: int) -> None:
        self._cine_fps = max(1, min(60, int(fps)))
        try:
            if self._cine_playing and self._cine_timer is not None:
                self._cine_timer.start(max(16, int(1000 / self._cine_fps)))
        except Exception:
            pass

    def _cine_step(self) -> None:
        try:
            slider = self.slider
            if slider is None or slider.maximum() <= slider.minimum():
                self.stop_cine()
                return
            nxt = int(slider.value()) + 1
            if nxt > slider.maximum():
                nxt = slider.minimum()
            slider.setValue(nxt)
        except Exception:
            self.stop_cine()

    def _update_cine_hint(self) -> None:
        """Reflect playback state in the view's hint label (keeps layout calm)."""
        try:
            label = getattr(self, 'hint_label', None)
            if label is None:
                return
            maximized = False
            dlg = getattr(self, '_dialog', None)
            if dlg is not None and getattr(dlg, '_maximized_view', None) is self:
                maximized = True
            base = "Double-click: restore" if maximized else "Click: seed · Double-click: maximize"
            if self.is_cine_playing():
                label.setText(f"Cine playing ({int(getattr(self, '_cine_fps', 10))} fps) · right-click to pause")
            else:
                label.setText(base)
        except Exception:
            pass

    def _show_cine_unavailable(self) -> None:
        try:
            label = getattr(self, 'info_label', None)
            if label is not None:
                label.setText("Cine needs a view with more than one slice")
        except Exception:
            pass

    def _apply_view_transform(self, *, rotate_delta: int = 0, flip_h: bool = False, flip_v: bool = False, reset: bool = False):
        try:
            if reset:
                self._view_rotation = 0
                self._view_flip_h = False
                self._view_flip_v = False
            else:
                if rotate_delta:
                    self._view_rotation = (int(getattr(self, '_view_rotation', 0)) + int(rotate_delta)) % 360
                if flip_h:
                    self._view_flip_h = not bool(getattr(self, '_view_flip_h', False))
                if flip_v:
                    self._view_flip_v = not bool(getattr(self, '_view_flip_v', False))
            # Apply transform immediately; if source pixmap is stale/missing, rebuild via refresh.
            self._update_scaled()
            try:
                self.image_label.update()
                self.update()
            except Exception:
                pass
            # If the view was never fully rendered (no pixmap), force a refresh.
            if not getattr(self, '_pixmap', None) or self._pixmap.isNull():
                dlg = getattr(self, '_dialog', None)
                if dlg is not None and hasattr(dlg, '_refresh_all'):
                    dlg._refresh_all()
        except Exception:
            # Never leave UI in a broken state because of a transform action.
            try:
                self._update_scaled()
            except Exception:
                pass

    def _show_context_menu(self, global_pos, image_point=None):
        # Non-blocking menu to avoid nested-event-loop freezes in the event filter.
        if getattr(self, '_context_menu_open', False):
            return
        import time
        now = time.monotonic()
        if now - float(getattr(self, '_context_menu_last_close', 0.0) or 0.0) < 0.25:
            return
        self._ctx_global_pos = global_pos
        self._context_menu_open = True
        try:
            menu = QMenu(self)
            self._context_menu = menu  # prevent premature GC while popup is open
            # ---- Cine (play/pause slice animation) for this view ----
            try:
                can_cine = bool(self.slider.maximum() > self.slider.minimum())
            except Exception:
                can_cine = False
            playing = self.is_cine_playing()
            if can_cine or playing:
                a_cine = menu.addAction("Pause Cine" if playing else "Play Cine")
                a_cine.setStatusTip("Play or pause slice animation for this view")
                a_cine.setToolTip("Slice animation for this view only (this view resets to its first slice when playback starts)")
                a_cine.triggered.connect(self._menu_toggle_cine)
                cine_menu = menu.addMenu("Cine Speed")
                for label_txt, fps in (("4 fps", 4), ("8 fps", 8), ("10 fps", 10), ("15 fps", 15), ("24 fps", 24)):
                    act = cine_menu.addAction(label_txt)
                    act.setCheckable(True)
                    try:
                        act.setChecked(int(getattr(self, '_cine_fps', 10)) == fps)
                    except Exception:
                        pass
                    act.triggered.connect(lambda _c=False, f=fps: self.set_cine_fps(f))
                menu.addSeparator()
            a_rot_cw = menu.addAction("Rotate 90° CW")
            a_rot_ccw = menu.addAction("Rotate 90° CCW")
            menu.addSeparator()
            a_flip_h = menu.addAction("Flip Horizontal")
            a_flip_v = menu.addAction("Flip Vertical")
            menu.addSeparator()
            a_reset = menu.addAction("Reset View Transform")
            menu.addSeparator()
            a_size = menu.addAction("Adjust Size\u2026")
            a_size.setToolTip("Width / height sliders to correct the image size and aspect ratio")
            a_reset_size = menu.addAction("Reset Size (100%)")
            a_reset_size.setEnabled(
                abs(float(getattr(self, '_size_w', 1.0)) - 1.0) > 1e-3
                or abs(float(getattr(self, '_size_h', 1.0)) - 1.0) > 1e-3
            )
            menu.addSeparator()
            a_add_label = menu.addAction("Add label here...")
            a_add_label.setEnabled(image_point is not None and getattr(self, '_dialog', None) is not None)

            # If near an existing label on this slice, offer delete.
            near_label = None
            try:
                dlg = getattr(self, '_dialog', None)
                if dlg is not None and image_point is not None and bool(getattr(dlg, '_show_slice_labels', False)):
                    plane = str(getattr(self, '_plane', ''))
                    slice_index = int(self.slider.value()) if hasattr(self, 'slider') else 0
                    labels = dlg._labels_for_view(plane, slice_index)
                    x, y = float(image_point[0]), float(image_point[1])
                    best_d2 = None
                    for row in labels:
                        lx = float(row.get('image_x', 0.0)); ly = float(row.get('image_y', 0.0))
                        d2 = (lx-x)*(lx-x) + (ly-y)*(ly-y)
                        if d2 <= 12.0*12.0 and (best_d2 is None or d2 < best_d2):
                            near_label = row
                            best_d2 = d2
            except Exception:
                near_label = None
            a_del_label = None
            if near_label is not None:
                nm = str(near_label.get('text', 'label'))
                a_del_label = menu.addAction(f"Delete label '{nm[:30]}'")

            a_rot_cw.triggered.connect(self._menu_rotate_cw)
            a_rot_ccw.triggered.connect(self._menu_rotate_ccw)
            a_flip_h.triggered.connect(self._menu_flip_h)
            a_flip_v.triggered.connect(self._menu_flip_v)
            a_reset.triggered.connect(self._menu_reset_transform)
            a_size.triggered.connect(self._menu_adjust_size)
            a_reset_size.triggered.connect(self._menu_reset_size)

            def _add_label(_checked=False, pt=image_point):
                try:
                    dlg = getattr(self, '_dialog', None)
                    if dlg is not None and pt is not None:
                        dlg._add_slice_label_at(self, pt)
                except Exception:
                    pass
            a_add_label.triggered.connect(_add_label)

            if near_label is not None:
                def _del_label(_checked=False, row=near_label):
                    try:
                        dlg = getattr(self, '_dialog', None)
                        if dlg is not None:
                            dlg._delete_slice_label(row)
                    except Exception:
                        pass
                try:
                    a_del_label.triggered.connect(_del_label)
                except Exception:
                    pass

            def _closed(*_args):
                self._context_menu_open = False
                try:
                    import time as _time
                    self._context_menu_last_close = _time.monotonic()
                except Exception:
                    self._context_menu_last_close = 0.0

            menu.aboutToHide.connect(_closed)
            menu.popup(global_pos)
        except Exception:
            self._context_menu_open = False
            try:
                import time as _time
                self._context_menu_last_close = _time.monotonic()
            except Exception:
                self._context_menu_last_close = 0.0

    def eventFilter(self, obj, event):
        if obj is self.image_label:
            et = event.type()
            if et == event.Type.Leave:
                if getattr(self, '_hover_img_point', None) is not None:
                    self._hover_img_point = None
                    # lightweight repaint to remove cursor preview
                    try:
                        self._update_scaled()
                    except Exception:
                        pass
                return False
            if et == event.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.doubleClicked.emit()
                return True

            # Wheel: scroll slices by default; Ctrl+wheel = zoom.
            if et == event.Type.Wheel:
                try:
                    delta = event.angleDelta().y()
                except Exception:
                    delta = 0
                if delta == 0:
                    return True
                try:
                    mods = event.modifiers()
                except Exception:
                    mods = Qt.KeyboardModifier.NoModifier
                ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
                if ctrl:
                    factor = 1.15 if delta > 0 else (1.0 / 1.15)
                    old = float(getattr(self, '_zoom_factor', 1.0))
                    self._zoom_factor = max(0.2, min(10.0, old * factor))
                    self._update_scaled()
                else:
                    # Slice scrolling (smooth, one step per notch).
                    step = 1 if delta > 0 else -1
                    try:
                        # Prefer slider step if available.
                        if hasattr(self, 'slider') and self.slider is not None:
                            v = int(self.slider.value()) + (-step)  # wheel up = previous? match common DICOM feel
                            # Actually in DICOM viewers wheel up often goes to next slice; keep natural:
                            # delta>0 means wheel up -> increase slice index
                            v = int(self.slider.value()) + step
                            v = max(self.slider.minimum(), min(self.slider.maximum(), v))
                            if v != self.slider.value():
                                self.slider.setValue(v)
                    except Exception:
                        pass
                return True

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

            # Hover tracking for brush cursor preview (non-drag) + slice label tooltip.
            if et == event.Type.MouseMove and not self._dragging and not getattr(self, '_panning', False):
                pt = self._image_point(event)
                old_pt = getattr(self, '_hover_img_point', None)
                if pt != old_pt:
                    self._hover_img_point = pt
                    dlg = getattr(self, '_dialog', None)
                    try:
                        mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
                    except Exception:
                        mode_text = ''
                    if 'Brush' in mode_text:
                        try:
                            self._update_scaled()
                        except Exception:
                            pass
                    # Tooltip for labeled structures.
                    try:
                        if dlg is not None and bool(getattr(dlg, '_show_slice_labels', False)):
                            tip = dlg._slice_label_tooltip(self, pt) if pt is not None else None
                            if tip:
                                from PySide6.QtGui import QCursor
                                QToolTip.showText(QCursor.pos(), tip, self.image_label)
                            else:
                                QToolTip.hideText()
                    except Exception:
                        pass
                return False

            # Context menu (right-click) - show view transform options.
            # Use MouseButtonPress as the single trigger to avoid double popup/freezes.
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.RightButton:
                try:
                    from PySide6.QtGui import QCursor
                    gp = QCursor.pos()
                except Exception:
                    try:
                        gp = event.globalPosition().toPoint()
                    except Exception:
                        gp = event.globalPos()
                img_pt = None
                try:
                    img_pt = self._image_point(event)
                except Exception:
                    img_pt = None
                self._show_context_menu(gp, img_pt)
                return True
            if et == event.Type.ContextMenu:
                # Consume to prevent duplicate menu; primary trigger is right-button press.
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.RightButton:
                return True
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                dlg = getattr(self, '_dialog', None)
                ext = getattr(dlg, '_external_tool', 'select') if dlg is not None else 'select'
                mode_text = ''
                try:
                    mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
                except Exception:
                    mode_text = ''
                is_measure_mode = mode_text.startswith('Measure ')

                # Main toolbar explicit overrides take precedence over seg draw mode.
                if ext == 'pan':
                    self._panning = True
                    try:
                        self._pan_last = event.position().toPoint()
                    except Exception:
                        self._pan_last = event.pos()
                    return True

                # Determine active measurement tool.
                tool = None
                if ext in ('length', 'angle', 'rect', 'ellipse'):
                    tool = ext
                elif ext in ('select', 'wl', 'zoom', None, ''):
                    # Fall back to seg mode combo when main toolbar is not an explicit measurement/pan tool.
                    if is_measure_mode:
                        tool = {'Measure Length': 'length', 'Measure Angle': 'angle',
                                'Measure Rect ROI': 'rect', 'Measure Ellipse ROI': 'ellipse'}.get(mode_text)
                    else:
                        tool = None
                else:
                    tool = None

                # Continue in-progress angle measurement.
                if dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    am = dlg._active_measurement
                    if am.get('type') == 'angle' and int(am.get('_stage', 0)) == 1:
                        # Don't steal from explicit pan tool.
                        if ext != 'pan':
                            tool = 'angle'

                if tool is not None:
                    pt = self._image_point(event)
                    if pt is not None:
                        plane = getattr(self, '_plane', 'axial')
                        slice_idx = int(self.slider.value()) if hasattr(self, 'slider') else 0
                        # Continue an in-progress angle measurement (stage 1).
                        if tool == 'angle' and getattr(dlg, '_active_measurement', None) is not None:
                            am = dlg._active_measurement
                            if am.get('type') == 'angle' and int(am.get('_stage', 0)) == 1 and am.get('plane') == plane and int(am.get('slice', -1)) == slice_idx:
                                pts = am.get('points', [])
                                if len(pts) >= 3:
                                    pts[2] = pt
                                self._dragging = True
                                self._measuring = True
                                self._update_scaled()
                                return True
                        m = {
                            'type': tool,
                            'plane': plane,
                            'slice': slice_idx,
                            'points': [pt, pt],
                            'done': False,
                        }
                        # angle needs 3 points: start, vertex, end
                        if tool == 'angle':
                            m['points'] = [pt, pt, pt]
                            m['_stage'] = 0
                        dlg._active_measurement = m
                        self._dragging = True
                        self._measuring = True
                        self._update_scaled()
                    return True

                # Default: fall through to seg drawing/seed behavior (Select/WL/Zoom/unknown).
                # (Pan and explicit measurement tools were already handled above.)
                self._dragging = True
                self._measuring = False
                pt = self._image_point(event)
                if pt is not None:
                    self.mousePressed.emit(pt[0], pt[1])
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseMove and self._dragging:
                # Pan drag (main toolbar pan tool)
                if getattr(self, '_panning', False) and not getattr(self, '_measuring', False):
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
                dlg = getattr(self, '_dialog', None)
                if getattr(self, '_measuring', False) and dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    pt = self._image_point(event)
                    if pt is not None:
                        self._hover_img_point = pt
                        m = dlg._active_measurement
                        pts = m.get('points', [])
                        if m.get('type') == 'angle':
                            stage = int(m.get('_stage', 0))
                            if stage == 0:
                                # setting vertex/second point
                                if len(pts) >= 2:
                                    pts[1] = pt
                                    pts[2] = pt
                            else:
                                if len(pts) >= 3:
                                    pts[2] = pt
                        else:
                            if len(pts) >= 2:
                                pts[1] = pt
                            elif len(pts) == 1:
                                pts.append(pt)
                        self._update_scaled()
                    return True
                pt = self._image_point(event)
                if pt is not None:
                    self._hover_img_point = pt
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                was_dragging = self._dragging
                self._dragging = False
                # End pan drag (main toolbar pan tool).
                if getattr(self, '_panning', False) and not getattr(self, '_measuring', False):
                    self._panning = False
                    self._pan_last = None
                    return True
                dlg = getattr(self, '_dialog', None)
                if getattr(self, '_measuring', False) and dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    self._measuring = False
                    m = dlg._active_measurement
                    pt = self._image_point(event)
                    if pt is not None:
                        pts = m.get('points', [])
                        if m.get('type') == 'angle':
                            stage = int(m.get('_stage', 0))
                            if stage == 0:
                                # first drag set points[0]-points[1], now wait for third point
                                if len(pts) >= 2:
                                    pts[1] = pt
                                    pts[2] = pt
                                m['_stage'] = 1
                                dlg._active_measurement = m
                                self._update_scaled()
                                return True
                            else:
                                if len(pts) >= 3:
                                    pts[2] = pt
                                m['done'] = True
                                dlg._measurements.append(m)
                                dlg._active_measurement = None
                                self._update_scaled()
                                try:
                                    dlg._report_measurement(m)
                                except Exception:
                                    pass
                                return True
                        else:
                            if len(pts) >= 2:
                                pts[1] = pt
                            elif len(pts) == 1:
                                pts.append(pt)
                            m['done'] = True
                            dlg._measurements.append(m)
                            dlg._active_measurement = None
                            self._update_scaled()
                            try:
                                dlg._report_measurement(m)
                            except Exception:
                                pass
                    else:
                        dlg._active_measurement = None
                        self._update_scaled()
                    return True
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
        # Map to transformed-image coordinates
        tw, th = getattr(self, '_transformed_image_size', self._image_size)
        ix_t = int(x * tw / max(1, dw))
        iy_t = int(y * th / max(1, dh))
        ix_t = max(0, min(tw - 1, ix_t))
        iy_t = max(0, min(th - 1, iy_t))
        # Inverse transform back to original image coordinates
        ow, oh = self._image_size
        ix, iy = self._inverse_transform_image_point(ix_t, iy_t, ow, oh)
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
        self._volume_images: list[DicomImage] = []  # filtered/sorted images matching volume z order
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None  # uint8 (z,y,x) active segment (legacy compat)
        self._wc = 40.0
        self._ww = 400.0
        self._invert = False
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
        # Memory budget for undo/redo snapshots (compressed bytes). Oldest
        # snapshots are evicted first when the budget is exceeded.
        self._history_bytes_limit = 512 * 1024 * 1024
        self._polygon_points: list[tuple[int,int]] = []  # (x,y) in current slice coords
        self._freehand_points: list[tuple[int,int]] = []  # (col,row) in displayed slice coords
        self._last_non_measure_mode = "Threshold"
        self._freehand_plane: Optional[str] = None
        self._freehand_slice_index: Optional[int] = None
        # Measurements (length/angle/rect/ellipse) in segmentation views
        self._measurements = []  # list of dicts
        self._active_measurement = None
        self._measurement_tool = None  # 'length','angle','rect','ellipse' or None

        # AI service integration (local MONAI service)
        self._ai_service_manager = None
        self._ai_client = None
        self._ai_job_id = None
        self._ai_last_result = None
        self._ai_poll_timer = QTimer(self)
        self._ai_poll_timer.setInterval(1500)
        self._ai_poll_timer.timeout.connect(self._poll_ai_job)
        self._ai_thread = None
        self._ai_worker = None
        # Temp export dirs handed to the AI service, keyed by job id. They hold a
        # copy of the patient volume, so they are deleted as soon as the job
        # reaches a terminal state (and unconditionally when the dialog closes).
        self._ai_temp_dirs: dict[str, str] = {}

        # Slice label annotations (DB-backed)
        self._label_store = None
        self._slice_labels = []
        self._show_slice_labels = False
        self._ai_poll_inflight = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # ---- Top toolbar (compact) ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.workspace_title_label = QLabel("Segmentation Workspace")
        self.workspace_title_label.setStyleSheet("font-size: 15px; font-weight: 700; color: #e8f3ff;")
        toolbar.addWidget(self.workspace_title_label)
        toolbar.addSpacing(10)

        toolbar.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Threshold", "Seed Region Growing", "Brush Paint (slice)", "Brush Erase (slice)",
            "3D Brush Paint", "3D Brush Erase", "Freehand Draw (fill)", "Polygon Fill (slice)", "Rectangle Fill (slice)", "Ellipse Fill (slice)",
            "Measure Length", "Measure Angle", "Measure Rect ROI", "Measure Ellipse ROI"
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
        row2b = QHBoxLayout(); self.btn_smooth = QPushButton("Smooth"); self.btn_interp = QPushButton("Interpolate gaps")
        self.btn_smooth.clicked.connect(self._smooth_mask)
        self.btn_interp.clicked.connect(self._interpolate_slices)
        row2b.addWidget(self.btn_smooth); row2b.addWidget(self.btn_interp)
        rw2b = QWidget(); rw2b.setLayout(row2b); fref.addRow(rw2b)

        row_prop = QHBoxLayout()
        row_prop.addWidget(QLabel("N slices:"))
        self.propagate_n_spin = QSpinBox()
        self.propagate_n_spin.setRange(1, 200)
        self.propagate_n_spin.setValue(5)
        self.propagate_n_spin.setToolTip("Number of slices for propagate/interpolate operations.")
        row_prop.addWidget(self.propagate_n_spin)
        self.btn_propagate = QPushButton("Propagate ±N")
        self.btn_propagate.setToolTip("Copy the active label mask from the current axial slice to N slices above/below (preview before apply).")
        self.btn_propagate.clicked.connect(self._propagate_slices_n)
        row_prop.addWidget(self.btn_propagate)
        rwprop = QWidget(); rwprop.setLayout(row_prop); fref.addRow(rwprop)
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
        self.draw_help_label = QLabel(
            "Draw tools use the Mode selector in the toolbar.\n\n"
            "• Brush Paint/Erase: click/drag on any slice view.\n"
            "• 3D Brush: spherical brush across slices.\n"
            "• Freehand Draw (fill): drag to draw around a lesion, release to fill it.\n"
            "• Rectangle/Ellipse: click 2 points on a slice.\n"
            "• Polygon: click points; click near first point to close/fill.\n\n"
            "Use crosshair by clicking views. Mouse wheel/slider changes slices."
        )
        self.draw_help_label.setWordWrap(True)
        self.draw_help_label.setStyleSheet("color:#c8d7e6; font-size:11px;")
        fdraw.addWidget(self.draw_help_label)
        fdraw.addStretch(1)
        tool_tabs.addTab(tab_draw, "Draw")

        # -- Tab: AI (MONAI local service) --
        tab_ai = QWidget()
        fai = QVBoxLayout(tab_ai)
        fai.setContentsMargins(8, 8, 8, 8)
        fai.setSpacing(6)

        self.ai_title_label = QLabel("MONAI AI Service (local)")
        self.ai_title_label.setStyleSheet("font-weight: 700; color: #d7ecff;")
        fai.addWidget(self.ai_title_label)

        svc_row = QHBoxLayout()
        self.btn_ai_start = QPushButton("Start Service")
        self.btn_ai_stop = QPushButton("Stop Service")
        self.btn_ai_refresh = QPushButton("Refresh")
        svc_row.addWidget(self.btn_ai_start)
        svc_row.addWidget(self.btn_ai_stop)
        svc_row.addWidget(self.btn_ai_refresh)
        fai.addLayout(svc_row)

        self.ai_status_label = QLabel("Service: not connected (expected at http://127.0.0.1:8765/api/v1)")
        self.ai_status_label.setWordWrap(True)
        self.ai_status_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        fai.addWidget(self.ai_status_label)

        fai.addWidget(QLabel("Model:"))
        self.ai_model_combo = QComboBox()
        self.ai_model_combo.setToolTip("Select an AI model from the local AI service")
        fai.addWidget(self.ai_model_combo)

        self.btn_ai_load_model = QPushButton("Refresh Models")
        fai.addWidget(self.btn_ai_load_model)
        self.btn_ai_load_selected = QPushButton("Load Selected Model")
        fai.addWidget(self.btn_ai_load_selected)
        self.btn_ai_install = QPushButton("Install Selected Bundle")
        self.btn_ai_install.setToolTip("Download/install the selected MONAI bundle into the AI service models directory (requires MONAI installed in the AI service environment).")
        fai.addWidget(self.btn_ai_install)

        fai.addWidget(QLabel("Device:"))
        self.ai_device_combo = QComboBox()
        self.ai_device_combo.addItems(["auto", "cpu", "cuda"])
        fai.addWidget(self.ai_device_combo)

        self.btn_ai_run = QPushButton("Run AI Segmentation")
        self.btn_ai_run.setStyleSheet("font-weight: 600;")
        fai.addWidget(self.btn_ai_run)

        self.btn_ai_cancel = QPushButton("Cancel Job")
        fai.addWidget(self.btn_ai_cancel)

        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 100)
        self.ai_progress.setValue(0)
        fai.addWidget(self.ai_progress)

        self.ai_job_label = QLabel("No AI job")
        self.ai_job_label.setWordWrap(True)
        self.ai_job_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        fai.addWidget(self.ai_job_label)

        import_row = QHBoxLayout()
        self.btn_ai_import = QPushButton("Import Result to Mask")
        self.btn_ai_import.setEnabled(False)
        import_row.addWidget(self.btn_ai_import)
        fai.addLayout(import_row)

        self.ai_log = QTextEdit()
        self.ai_log.setReadOnly(True)
        self.ai_log.setMaximumHeight(140)
        self.ai_log.setPlaceholderText("AI service log / status...")
        fai.addWidget(self.ai_log)
        fai.addStretch(1)
        tool_tabs.addTab(tab_ai, "AI")

        left_layout.addWidget(tool_tabs, 1)
        splitter.addWidget(left_panel)

        # Center: views
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)

        self.axial = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
        self.coronal = _MaskSliceView("Coronal (Y)", QColor(255, 210, 80))
        self.sagittal = _MaskSliceView("Sagittal (X)", QColor(120, 255, 140))
        for _v, _p in ((self.axial, 'axial'), (self.coronal, 'coronal'), (self.sagittal, 'sagittal')):
            _v._dialog = self
            _v._plane = _p
        self._view_layout = ResizableViews([[self.axial, self.coronal], [self.sagittal]])
        center_layout.addWidget(self._view_layout, 1)

        # Geometry warning banner (e.g. irregular slice spacing). Hidden unless
        # the loaded series fails a geometry sanity check.
        self.geometry_warning_label = QLabel("")
        self.geometry_warning_label.setWordWrap(True)
        self.geometry_warning_label.setStyleSheet(
            "background: #4a3600; color: #ffe8a3; border: 1px solid #b8860b; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11px;"
        )
        self.geometry_warning_label.setVisible(False)
        center_layout.addWidget(self.geometry_warning_label)

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9fb3c8; padding: 4px;")
        self.status.setVisible(False)
        self.status.setMaximumHeight(0)
        center_layout.addWidget(self.status)
        splitter.addWidget(center)

        # Right panel (tabbed)
        right_panel = QFrame()
        right_panel.setMinimumWidth(280)
        right_panel.setMaximumWidth(440)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_tabs = QTabWidget()

        tab_segments = QWidget()
        fsegs_outer = QVBoxLayout(tab_segments)
        fsegs_outer.setContentsMargins(0, 0, 0, 0)
        fsegs_outer.setSpacing(0)

        seg_scroll = QScrollArea()
        seg_scroll.setWidgetResizable(True)
        seg_scroll.setFrameShape(QFrame.Shape.NoFrame)
        seg_scroll_content = QWidget()
        fsegs = QVBoxLayout(seg_scroll_content)
        fsegs.setContentsMargins(8, 8, 8, 8)
        fsegs.setSpacing(8)

        # --- Active segment (collapsible) ---
        sec_active = _CollapsibleSection("Active segment", expanded=True)
        ga = sec_active.content_layout()

        quick_row = QHBoxLayout(); quick_row.setSpacing(6)
        self.btn_mark_tumor = QPushButton("Mark Tumor")
        self.btn_mark_tumor.clicked.connect(lambda: self._quick_new_segment("Tumor", "#FF4D4D"))
        self.btn_mark_lesion = QPushButton("Mark Lesion")
        self.btn_mark_lesion.clicked.connect(lambda: self._quick_new_segment("Lesion", "#FFA500"))
        quick_row.addWidget(self.btn_mark_tumor); quick_row.addWidget(self.btn_mark_lesion)
        qw = QWidget(); qw.setLayout(quick_row); ga.addWidget(qw)

        seg_sel_row = QHBoxLayout(); seg_sel_row.setSpacing(6)
        lbl_active = QLabel("Active:")
        lbl_active.setMinimumWidth(52)
        seg_sel_row.addWidget(lbl_active)
        self.segment_combo = QComboBox()
        self.segment_combo.currentIndexChanged.connect(self._on_segment_changed)
        self.segment_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        seg_sel_row.addWidget(self.segment_combo, 1)
        sw = QWidget(); sw.setLayout(seg_sel_row); ga.addWidget(sw)

        seg_btn_row = QHBoxLayout(); seg_btn_row.setSpacing(6)
        self.btn_add_segment = QPushButton("Add segment")
        self.btn_add_segment.clicked.connect(self._add_segment)
        self.btn_remove_segment = QPushButton("Remove")
        self.btn_remove_segment.clicked.connect(self._remove_segment)
        seg_btn_row.addWidget(self.btn_add_segment)
        seg_btn_row.addWidget(self.btn_remove_segment)
        sw2 = QWidget(); sw2.setLayout(seg_btn_row); ga.addWidget(sw2)

        name_row = QHBoxLayout(); name_row.setSpacing(6)
        lbl_name = QLabel("Name:")
        lbl_name.setMinimumWidth(52)
        name_row.addWidget(lbl_name)
        self.segment_name_edit = QLineEdit()
        self.segment_name_edit.setPlaceholderText("Segment name")
        name_row.addWidget(self.segment_name_edit, 1)
        nw = QWidget(); nw.setLayout(name_row); ga.addWidget(nw)

        color_row = QHBoxLayout(); color_row.setSpacing(6)
        lbl_color = QLabel("Color:")
        lbl_color.setMinimumWidth(52)
        color_row.addWidget(lbl_color)
        self.segment_color_combo = QComboBox()
        self.segment_color_combo.addItems(["Red (#FF4D4D)", "Orange (#FFA500)", "Yellow (#FFD166)", "Green (#3DDC97)", "Cyan (#35D0D6)", "Blue (#4EA1FF)", "Purple (#B388FF)", "Pink (#FF7EB6)"])
        self.segment_color_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        color_row.addWidget(self.segment_color_combo, 1)
        self.btn_apply_segment_style = QPushButton("Apply")
        self.btn_apply_segment_style.clicked.connect(self._apply_segment_style)
        color_row.addWidget(self.btn_apply_segment_style)
        cw = QWidget(); cw.setLayout(color_row); ga.addWidget(cw)

        flags_row = QHBoxLayout(); flags_row.setSpacing(10)
        self.segment_visible_chk = QCheckBox("Visible")
        self.segment_visible_chk.setChecked(True)
        self.segment_visible_chk.toggled.connect(self._apply_segment_visibility)
        flags_row.addWidget(self.segment_visible_chk)
        self.segment_locked_chk = QCheckBox("Lock (protect from edits)")
        self.segment_locked_chk.setChecked(False)
        self.segment_locked_chk.toggled.connect(self._apply_segment_locked)
        flags_row.addWidget(self.segment_locked_chk)
        flags_row.addStretch(1)
        fw = QWidget(); fw.setLayout(flags_row); ga.addWidget(fw)

        op_row = QHBoxLayout(); op_row.setSpacing(6)
        lbl_sop = QLabel("Segment opacity:")
        lbl_sop.setMinimumWidth(100)
        op_row.addWidget(lbl_sop)
        self.segment_opacity_slider = QSlider(Qt.Orientation.Horizontal); self.segment_opacity_slider.setRange(0,100); self.segment_opacity_slider.setValue(40)
        self.segment_opacity_slider.valueChanged.connect(self._apply_segment_opacity)
        op_row.addWidget(self.segment_opacity_slider, 1)
        opw = QWidget(); opw.setLayout(op_row); ga.addWidget(opw)

        fsegs.addWidget(sec_active)

        # --- Overlay display (collapsible) ---
        sec_overlay = _CollapsibleSection("Overlay display", expanded=True)
        go = sec_overlay.content_layout()

        op_row2 = QHBoxLayout(); op_row2.setSpacing(6)
        lbl_gop = QLabel("Global overlay:")
        lbl_gop.setMinimumWidth(100)
        op_row2.addWidget(lbl_gop)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal); self.opacity_slider.setRange(0,100); self.opacity_slider.setValue(40)
        self.opacity_slider.valueChanged.connect(self._schedule_view_refresh)
        op_row2.addWidget(self.opacity_slider, 1)
        opw2 = QWidget(); opw2.setLayout(op_row2); go.addWidget(opw2)

        mode_row = QHBoxLayout(); mode_row.setSpacing(6)
        lbl_mode = QLabel("Overlay mode:")
        lbl_mode.setMinimumWidth(100)
        mode_row.addWidget(lbl_mode)
        self.overlay_mode_combo = QComboBox()
        self.overlay_mode_combo.addItems(["Fill + Contour", "Fill only", "Contour only"])
        self.overlay_mode_combo.currentIndexChanged.connect(self._schedule_view_refresh)
        mode_row.addWidget(self.overlay_mode_combo, 1)
        mw = QWidget(); mw.setLayout(mode_row); go.addWidget(mw)

        self.protect_other_labels_chk = QCheckBox("Protect other labels when painting")
        self.protect_other_labels_chk.setChecked(True)
        self.protect_other_labels_chk.setToolTip("When enabled, brush/shape edits only modify the active segment and do not overwrite other segment labels.")
        go.addWidget(self.protect_other_labels_chk)

        self.chk_show_slice_labels = QCheckBox("Show slice labels (hover tooltip)")
        self.chk_show_slice_labels.setChecked(False)
        self.chk_show_slice_labels.setToolTip("When enabled, labeled points/structures on slices show a tooltip on hover. Right-click a slice to add a label.")
        self.chk_show_slice_labels.toggled.connect(self._on_toggle_slice_labels)
        go.addWidget(self.chk_show_slice_labels)

        self.btn_export_slice_labels = QPushButton("Export Labels (CSV/XLSX)")
        self.btn_export_slice_labels.clicked.connect(self._export_slice_labels)
        go.addWidget(self.btn_export_slice_labels)

        fsegs.addWidget(sec_overlay)

        # --- Segments list (collapsible) ---
        sec_list = _CollapsibleSection("Segments list", expanded=True)
        gl = sec_list.content_layout()

        self.segment_table = QTableWidget(0, 6)
        self.segment_table.setHorizontalHeaderLabels(["Lbl", "Name", "Visible", "Opacity", "Color", "Lock"])
        self.segment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.segment_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.segment_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.segment_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.segment_table.setMinimumHeight(220)
        self.segment_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.segment_table.verticalHeader().setDefaultSectionSize(26)
        self.segment_table.setAlternatingRowColors(True)
        self.segment_table.itemSelectionChanged.connect(self._on_segment_table_selection)
        self.segment_table.itemChanged.connect(self._on_segment_table_item_changed)
        gl.addWidget(self.segment_table, 1)

        seg_table_btn_row = QHBoxLayout(); seg_table_btn_row.setSpacing(6)
        self.btn_seg_show_all = QPushButton("Show All")
        self.btn_seg_show_all.clicked.connect(lambda: self._set_all_segments_visible(True))
        self.btn_seg_hide_all = QPushButton("Hide All")
        self.btn_seg_hide_all.clicked.connect(lambda: self._set_all_segments_visible(False))
        self.btn_seg_refresh = QPushButton("Refresh")
        self.btn_seg_refresh.clicked.connect(self._sync_segment_table)
        seg_table_btn_row.addWidget(self.btn_seg_show_all)
        seg_table_btn_row.addWidget(self.btn_seg_hide_all)
        seg_table_btn_row.addWidget(self.btn_seg_refresh)
        seg_table_btn_w = QWidget(); seg_table_btn_w.setLayout(seg_table_btn_row)
        gl.addWidget(seg_table_btn_w)

        seg_table_btn_row2 = QHBoxLayout(); seg_table_btn_row2.setSpacing(6)
        self.btn_seg_delete = QPushButton("Delete")
        self.btn_seg_delete.setToolTip("Delete the selected segment and remove its label voxels from the mask.")
        self.btn_seg_delete.clicked.connect(self._delete_selected_segment)
        self.btn_seg_merge = QPushButton("Merge...")
        self.btn_seg_merge.setToolTip("Merge the selected segment's voxels into another label, then remove the selected segment.")
        self.btn_seg_merge.clicked.connect(self._merge_selected_segment)
        self.btn_seg_toggle_lock = QPushButton("Lock/Unlock")
        self.btn_seg_toggle_lock.clicked.connect(self._toggle_selected_segment_lock)
        seg_table_btn_row2.addWidget(self.btn_seg_delete)
        seg_table_btn_row2.addWidget(self.btn_seg_merge)
        seg_table_btn_row2.addWidget(self.btn_seg_toggle_lock)
        seg_table_btn_w2 = QWidget(); seg_table_btn_w2.setLayout(seg_table_btn_row2)
        gl.addWidget(seg_table_btn_w2)

        fsegs.addWidget(sec_list)

        # --- Stats ---
        self.stats_label = QLabel("Mask: empty")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color: #666; font-size: 11px; padding: 2px 2px;")
        fsegs.addWidget(self.stats_label)
        self.btn_segment_stats = QPushButton("Compute Segment Stats")
        self.btn_segment_stats.clicked.connect(self._show_segment_stats)
        fsegs.addWidget(self.btn_segment_stats)

        fsegs.addStretch(1)
        seg_scroll.setWidget(seg_scroll_content)
        fsegs_outer.addWidget(seg_scroll)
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
        self.btn_export_nifti = QPushButton("Export NIfTI (.nii.gz)")
        self.btn_export_nifti.clicked.connect(self._export_nifti)
        fexp.addRow(self.btn_export_nifti)
        self.btn_export_nrrd = QPushButton("Export NRRD (.nrrd)")
        self.btn_export_nrrd.clicked.connect(self._export_nrrd)
        fexp.addRow(self.btn_export_nrrd)
        self.btn_export_dicom_seg = QPushButton("Export DICOM SEG (.dcm)")
        self.btn_export_dicom_seg.clicked.connect(self._export_dicom_seg)
        fexp.addRow(self.btn_export_dicom_seg)
        self.btn_export_slice_pngs = QPushButton("Export Segmented Slices (PNG)")
        self.btn_export_slice_pngs.clicked.connect(self._export_segmented_slice_pngs)
        fexp.addRow(self.btn_export_slice_pngs)
        self.btn_save_session = QPushButton("Save Session (.seg.npz)")
        self.btn_save_session.clicked.connect(self._save_segmentation_session)
        fexp.addRow(self.btn_save_session)
        self.btn_load_session = QPushButton("Load Session (.seg.npz)")
        self.btn_load_session.clicked.connect(self._load_segmentation_session)
        fexp.addRow(self.btn_load_session)
        self.btn_export_labels = QPushButton("Export Labels+Meta")
        self.btn_export_labels.clicked.connect(self._export_labels_bundle)
        fexp.addRow(self.btn_export_labels)
        self.btn_export_stl = QPushButton("Export Surface (STL/OBJ/PLY/VTK)")
        self.btn_export_stl.clicked.connect(self._export_surface)
        fexp.addRow(self.btn_export_stl)
        self.btn_import_mask = QPushButton("Import Mask (NIfTI/NRRD/NPZ/NPY)")
        self.btn_import_mask.clicked.connect(self._import_mask_file)
        fexp.addRow(self.btn_import_mask)
        right_tabs.addTab(tab_export, "Export")

        right_layout.addWidget(right_tabs, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([260, 840, 340])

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

    def stop_all_cine(self) -> None:
        """Stop cine playback on every view (used before close / reload)."""
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            if v is None:
                continue
            try:
                if v.is_cine_playing():
                    v.stop_cine()
            except Exception:
                pass

    def any_cine_playing(self) -> bool:
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            if v is None:
                continue
            try:
                if v.is_cine_playing():
                    return True
            except Exception:
                pass
        return False

    def hideEvent(self, event):
        # Don't keep stepping sliders in a view the user cannot see.
        try:
            self.stop_all_cine()
        except Exception:
            pass
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        # First show: refresh after layout settles so slice images render at correct size.
        if not getattr(self, '_initial_refresh_done', False):
            self._initial_refresh_done = True
            QTimer.singleShot(0, self._safe_initial_refresh)
            QTimer.singleShot(80, self._safe_initial_refresh)

    def _safe_initial_refresh(self):
        try:
            if self.volume is not None:
                self._refresh_all()
        except Exception:
            pass

    def _apply_style(self):
        self._theme = "light"
        self.apply_theme("light")

    def apply_theme(self, theme: str) -> None:
        """Apply dark/light theme. Image display areas remain dark."""
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        dark = self._theme == "dark"
        if dark:
            self.setStyleSheet("""
                QWidget { background-color: #2f333b; color: #e4e8ee; font-size: 12px; }
                QLabel { background: transparent; color: #e4e8ee; }
                QSlider::groove:horizontal { height: 5px; background: #5e6875; border-radius: 2px; }
                QSlider::handle:horizontal { background: #e8edf3; border: 2px solid #7fb2e8; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #272b32; color: #e6eaef; border: 1px solid #5f6978; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #3d4450; color: #e6eaef; border: 1px solid #6a7585; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #4a5260; border-color: #8ab7e6; }
                QGroupBox { border: 1px solid #5d6776; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #2b2f37; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #e9edf2; }
                QTabWidget::pane { border: 1px solid #596373; background: #2f333b; }
                QTabBar::tab { background: #3a404a; color: #d8dee7; padding: 6px 10px; border: 1px solid #596373; border-bottom: none; }
                QTabBar::tab:selected { background: #454d59; color: #edf1f5; }
                QTextEdit, QPlainTextEdit { background: #272b32; color: #e4e8ee; border: 1px solid #5f6978; }
                QProgressBar { border: 1px solid #5f6978; border-radius: 4px; background: #272b32; text-align: center; color: #e4e8ee; }
                QProgressBar::chunk { background: #5a93d1; }
                QScrollArea { background: #2f333b; border: none; }
                QCheckBox { color: #e4e8ee; }
            """)
            title_c = "#edf1f6"; sub_c = "#e3e8ee"; muted = "#c5ced8"; hint = "#b7c2cf"; help_c = "#dbe2ea"
        else:
            # Light "old skool" style: only DICOM image areas stay dark.
            self.setStyleSheet("""
                QWidget { background-color: #f5f7fa; color: #1f2a33; font-size: 12px; }
                QLabel { background: transparent; color: #1f2a33; }
                QSlider::groove:horizontal { height: 5px; background: #c8d5e3; border-radius: 2px; }
                QSlider::handle:horizontal { background: #ffffff; border: 2px solid #4a90e2; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #f2f5f8; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #e6eef8; border-color: #4a90e2; }
                QGroupBox { border: 1px solid #ccd7e3; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #fbfcfe; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #243242; }
                QTabWidget::pane { border: 1px solid #ccd7e3; background: #f5f7fa; }
                QTabBar::tab { background: #e9eef4; color: #415266; padding: 6px 10px; border: 1px solid #ccd7e3; border-bottom: none; }
                QTabBar::tab:selected { background: #f7f9fc; color: #1f2a33; }
                QTextEdit, QPlainTextEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; }
                QProgressBar { border: 1px solid #bfcad7; border-radius: 4px; background: #ffffff; text-align: center; color: #1f2a33; }
                QProgressBar::chunk { background: #4a90e2; }
                QScrollArea { background: #f5f7fa; border: none; }
                QCheckBox { color: #1f2a33; }
            """)
            title_c = "#1f2a33"; sub_c = "#243242"; muted = "#5f6f82"; hint = "#6b7c90"; help_c = "#334455"

        # Image labels must remain dark (DICOM display) in both themes.
        for view in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None),
                     getattr(self, 'view_axial', None), getattr(self, 'view_coronal', None), getattr(self, 'view_sagittal', None)):
            if view is None:
                continue
            try:
                style_image_labels(view)
            except Exception:
                pass

        # Update known labels with hardcoded dark-theme colors.
        label_styles = {
            'workspace_title_label': f"font-size: 15px; font-weight: 700; color: {title_c}; background: transparent;",
            'draw_help_label': f"color: {help_c}; font-size: 11px; background: transparent;",
            'ai_title_label': f"font-weight: 700; color: {sub_c}; background: transparent;",
            'status': f"color: {muted}; padding: 4px; background: transparent;",
            'ai_status_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'ai_job_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'instruction_label': f"color: {help_c}; background: transparent;",
            'coord_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'stats_label': f"color: {sub_c}; background: transparent;",
            'stats_detail': f"color: {muted}; font-size: 11px; background: transparent;",
        }
        for name, style in label_styles.items():
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.setStyleSheet(style)
                except Exception:
                    pass

        # Best-effort: fix other hardcoded inline-styled labels in this dialog.
        if not dark:
            remap = {
                '#e8f3ff': title_c, '#d7ecff': sub_c, '#9fb3c8': muted, '#7f8a96': hint, '#c8d7e6': help_c,
                '#f5f8fc': title_c, '#eef3f8': sub_c, '#d5dde7': muted, '#c8d2de': hint, '#e6ebf2': help_c,
                '#edf1f6': title_c, '#e3e8ee': sub_c, '#c5ced8': muted, '#b7c2cf': hint, '#dbe2ea': help_c,
                '#dce7f2': '#1f2a33', '#f1f3f6': '#1f2a33', '#e4e8ee': '#1f2a33',
            }
        else:
            remap = {
                '#e8f3ff': title_c, '#d7ecff': sub_c, '#9fb3c8': muted, '#7f8a96': hint, '#c8d7e6': help_c,
                '#dce7f2': '#e4e8ee', '#1f2a33': '#e4e8ee', '#243242': sub_c, '#334455': help_c,
                '#5f6f82': muted, '#6b7c90': hint, '#415266': '#d8dee7', '#44566b': '#d8dee7',
            }
        try:
            from PySide6.QtWidgets import QLabel as _QLabel
            for lbl in self.findChildren(_QLabel):
                ss = lbl.styleSheet()
                if not ss:
                    continue
                if 'background: #000' in ss or 'background:#000' in ss:
                    continue
                new_ss = ss
                for old_c, new_c in remap.items():
                    new_ss = new_ss.replace(old_c, new_c)
                if new_ss != ss:
                    lbl.setStyleSheet(new_ss)
        except Exception:
            pass

        # Re-apply key labels after best-effort remap.
        for name, style in label_styles.items():
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.setStyleSheet(style)
                except Exception:
                    pass

        # Keep bottom status hidden (user correction).
        try:
            self.status.setMaximumHeight(0)
            self.status.setVisible(False)
        except Exception:
            pass

        # Tab-bar scroll arrows are QToolButtons; keep them visible in both themes.
        from .tab_scroll import style_tab_scroll_buttons
        try:
            style_tab_scroll_buttons(self, self._theme)
        except Exception:
            pass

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
        self._sync_segment_table()

    def _sync_segment_table(self):
        if not hasattr(self, 'segment_table') or self.segment_table is None:
            return
        table = self.segment_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            if self.seg_model is None:
                return
            active = int(getattr(self.seg_model, 'active_label', 0))
            for label, seg in sorted(self.seg_model.segments.items()):
                row = table.rowCount()
                table.insertRow(row)
                it_label = QTableWidgetItem(str(int(label)))
                it_label.setData(Qt.ItemDataRole.UserRole, int(label))
                it_label.setFlags((it_label.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)

                it_name = QTableWidgetItem(str(seg.name))
                it_name.setData(Qt.ItemDataRole.UserRole, int(label))
                it_name.setFlags(it_name.flags() | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)

                it_vis = QTableWidgetItem("")
                it_vis.setData(Qt.ItemDataRole.UserRole, int(label))
                it_vis.setFlags((it_vis.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                it_vis.setCheckState(Qt.CheckState.Checked if bool(getattr(seg, 'visible', True)) else Qt.CheckState.Unchecked)

                it_op = QTableWidgetItem(f"{int(round(float(getattr(seg, 'opacity', 0.35)) * 100))}%")
                it_op.setData(Qt.ItemDataRole.UserRole, int(label))
                it_op.setFlags((it_op.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)

                it_color = QTableWidgetItem(str(getattr(seg, 'color', '#3DDC97')))
                it_color.setData(Qt.ItemDataRole.UserRole, int(label))
                it_color.setFlags((it_color.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                try:
                    c = QColor(str(getattr(seg, 'color', '#3DDC97')))
                    if c.isValid():
                        it_color.setForeground(c)
                except Exception:
                    pass

                it_lock = QTableWidgetItem("")
                it_lock.setData(Qt.ItemDataRole.UserRole, int(label))
                it_lock.setFlags((it_lock.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                it_lock.setCheckState(Qt.CheckState.Checked if bool(getattr(seg, 'locked', False)) else Qt.CheckState.Unchecked)

                table.setItem(row, 0, it_label)
                table.setItem(row, 1, it_name)
                table.setItem(row, 2, it_vis)
                table.setItem(row, 3, it_op)
                table.setItem(row, 4, it_color)
                table.setItem(row, 5, it_lock)
                if int(label) == active:
                    table.selectRow(row)
        finally:
            table.blockSignals(False)

    def _on_segment_table_selection(self):
        if self.seg_model is None or not hasattr(self, 'segment_table'):
            return
        items = self.segment_table.selectedItems()
        if not items:
            return
        row = items[0].row()
        it = self.segment_table.item(row, 0)
        if it is None:
            return
        label = it.data(Qt.ItemDataRole.UserRole)
        if label is None:
            return
        try:
            label = int(label)
        except Exception:
            return
        if label == int(getattr(self.seg_model, 'active_label', -1)):
            return
        # Reuse combo change flow by setting combo index.
        if hasattr(self, 'segment_combo'):
            idx = self.segment_combo.findData(label)
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
                return
        # Fallback
        self._sync_mask_to_model()
        self.seg_model.set_active(label)
        self._sync_mask_from_model()
        self._sync_segment_style_fields()
        self._sync_segment_table()
        self._refresh_all()

    def _set_all_segments_visible(self, visible: bool):
        if self.seg_model is None:
            return
        for seg in self.seg_model.segments.values():
            seg.visible = bool(visible)
        if hasattr(self, 'segment_visible_chk'):
            self.segment_visible_chk.blockSignals(True)
            try:
                active = self.seg_model.segments.get(self.seg_model.active_label)
                if active is not None:
                    self.segment_visible_chk.setChecked(bool(active.visible))
            except Exception:
                pass
            self.segment_visible_chk.blockSignals(False)
        self._sync_segment_table()
        self._refresh_all()

    def _on_segment_table_item_changed(self, item):
        if getattr(self, '_syncing_segment_table', False) or self.seg_model is None or item is None:
            return
        table = getattr(self, 'segment_table', None)
        if table is None:
            return
        row = item.row()
        col = item.column()
        it0 = table.item(row, 0)
        if it0 is None:
            return
        label = it0.data(Qt.ItemDataRole.UserRole)
        try:
            label = int(label)
        except Exception:
            return
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        if col == 1:
            name = str(item.text()).strip() or f"Segment {label}"
            seg.name = name
            self._syncing_segment_table = True
            try:
                self._sync_segment_combo()
            finally:
                self._syncing_segment_table = False
            self._sync_segment_style_fields()
            self.status.setText(f"Renamed segment {label} to '{name}'.")
        elif col == 2:
            seg.visible = (item.checkState() == Qt.CheckState.Checked)
            if hasattr(self, 'segment_visible_chk') and int(getattr(self.seg_model, 'active_label', -1)) == label:
                self.segment_visible_chk.blockSignals(True)
                self.segment_visible_chk.setChecked(bool(seg.visible))
                self.segment_visible_chk.blockSignals(False)
            self._refresh_all()
        elif col == 5:
            seg.locked = (item.checkState() == Qt.CheckState.Checked)
            if hasattr(self, 'segment_locked_chk') and int(getattr(self.seg_model, 'active_label', -1)) == label:
                self.segment_locked_chk.blockSignals(True)
                self.segment_locked_chk.setChecked(bool(seg.locked))
                self.segment_locked_chk.blockSignals(False)
            self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _selected_segment_label_from_table(self):
        table = getattr(self, 'segment_table', None)
        if table is None:
            return None
        items = table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        it0 = table.item(row, 0)
        if it0 is None:
            return None
        try:
            return int(it0.data(Qt.ItemDataRole.UserRole))
        except Exception:
            return None

    def _toggle_selected_segment_lock(self):
        if self.seg_model is None:
            return
        label = self._selected_segment_label_from_table()
        if label is None:
            label = int(getattr(self.seg_model, 'active_label', 0))
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        seg.locked = not bool(getattr(seg, 'locked', False))
        self._sync_segment_style_fields()
        self._sync_segment_table()
        self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _delete_selected_segment(self):
        if self.seg_model is None:
            return
        label = self._selected_segment_label_from_table()
        if label is None:
            notifications.information(self, "Delete segment", "Select a segment in the table first.")
            return
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        if len(self.seg_model.segments) <= 1:
            notifications.information(self, "Delete segment", "Cannot delete the last remaining segment.")
            return
        # Count voxels
        vox = 0
        try:
            labels = np.asarray(self.seg_model.labels)
            vox = int((labels == int(label)).sum())
        except Exception:
            vox = 0
        res = notifications.question(
            self,
            "Delete segment",
            f"Delete segment [{label}] '{seg.name}'?\n\nThis will remove {vox} labeled voxel(s) from the mask.\nThis cannot be undone (except via Undo).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return
        self._push_history(full=True)
        try:
            labels = np.asarray(self.seg_model.labels).copy()
            labels[labels == int(label)] = 0
            self.seg_model.set_labels(labels)
            # remove segment def
            try:
                del self.seg_model.segments[int(label)]
            except Exception:
                pass
            # ensure active label is valid
            if int(getattr(self.seg_model, 'active_label', -1)) == int(label):
                remaining = sorted(self.seg_model.segments.keys())
                if remaining:
                    self.seg_model.active_label = remaining[0]
            self._mask_from_model_labels(active_label=int(getattr(self.seg_model, 'active_label', 1)))
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
            self._update_stats(); self._refresh_all()
            try:
                self.maskChanged.emit(self.mask)
            except Exception:
                pass
            self.status.setText(f"Deleted segment [{label}] '{seg.name}' ({vox} voxels removed).")
        except Exception as e:
            notifications.warning(self, "Delete segment failed", str(e))

    def _merge_selected_segment(self):
        if self.seg_model is None:
            return
        src_label = self._selected_segment_label_from_table()
        if src_label is None:
            notifications.information(self, "Merge segment", "Select a source segment in the table first.")
            return
        src_seg = self.seg_model.segments.get(src_label)
        if src_seg is None:
            return
        # Build target choices
        targets = [(int(l), s) for l, s in sorted(self.seg_model.segments.items()) if int(l) != int(src_label)]
        if not targets:
            notifications.information(self, "Merge segment", "No other segment to merge into.")
            return
        items = [f"[{l}] {s.name}" for l, s in targets]
        from PySide6.QtWidgets import QInputDialog
        choice, ok = QInputDialog.getItem(self, "Merge segment", f"Merge [{src_label}] '{src_seg.name}' into:", items, 0, False)
        if not ok or not choice:
            return
        # parse label
        try:
            tgt_label = int(str(choice).split(']')[0].lstrip('[').strip())
        except Exception:
            notifications.warning(self, "Merge segment", "Could not parse target segment.")
            return
        if tgt_label == int(src_label) or tgt_label not in self.seg_model.segments:
            return
        tgt_seg = self.seg_model.segments.get(tgt_label)
        try:
            labels = np.asarray(self.seg_model.labels)
            vox = int((labels == int(src_label)).sum())
        except Exception:
            vox = 0
        res = notifications.question(
            self,
            "Merge segment",
            f"Merge [{src_label}] '{src_seg.name}' into [{tgt_label}] '{getattr(tgt_seg, 'name', tgt_label)}'?\n\n"
            f"This will relabel {vox} voxel(s) and remove source segment [{src_label}].",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return
        self._push_history(full=True)
        try:
            labels = np.asarray(self.seg_model.labels).copy()
            labels[labels == int(src_label)] = int(tgt_label)
            self.seg_model.set_labels(labels)
            try:
                del self.seg_model.segments[int(src_label)]
            except Exception:
                pass
            if int(getattr(self.seg_model, 'active_label', -1)) == int(src_label):
                self.seg_model.active_label = int(tgt_label)
            self._mask_from_model_labels(active_label=int(getattr(self.seg_model, 'active_label', tgt_label)))
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
            self._update_stats(); self._refresh_all()
            try:
                self.maskChanged.emit(self.mask)
            except Exception:
                pass
            self.status.setText(f"Merged segment [{src_label}] into [{tgt_label}] ({vox} voxels relabeled).")
        except Exception as e:
            notifications.warning(self, "Merge segment failed", str(e))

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
        if hasattr(self, 'segment_visible_chk'):
            self.segment_visible_chk.blockSignals(True)
            self.segment_visible_chk.setChecked(bool(getattr(seg, 'visible', True)))
            self.segment_visible_chk.blockSignals(False)
        if hasattr(self, 'segment_locked_chk'):
            self.segment_locked_chk.blockSignals(True)
            self.segment_locked_chk.setChecked(bool(getattr(seg, 'locked', False)))
            self.segment_locked_chk.blockSignals(False)
        if hasattr(self, 'segment_opacity_slider'):
            self.segment_opacity_slider.blockSignals(True)
            try:
                op = int(round(float(getattr(seg, 'opacity', 0.35)) * 100))
            except Exception:
                op = 40
            self.segment_opacity_slider.setValue(max(0, min(100, op)))
            self.segment_opacity_slider.blockSignals(False)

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
        self._sync_segment_table()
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

    def _apply_segment_visibility(self, checked: bool):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        seg.visible = bool(checked)
        self._sync_segment_table()
        self._refresh_all()

    def _apply_segment_opacity(self, value: int):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        try:
            seg.opacity = max(0.0, min(1.0, float(value) / 100.0))
        except Exception:
            seg.opacity = 0.35
        self._sync_segment_table()
        self._refresh_all()

    def _apply_segment_locked(self, checked: bool):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        seg.locked = bool(checked)
        self._sync_segment_table()
        self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _remove_segment(self):
        if self.seg_model is None:
            return
        label = self.seg_model.active_label
        self.seg_model.remove_segment(label)
        self._sync_segment_combo()
        self._sync_mask_from_model()
        self._refresh_all()
        self.maskChanged.emit(self.mask)

    def _sync_mask_to_model(self, *, force_binary: bool = False):
        # Sync active mask into the multi-label model.
        # Performance: this can be expensive on large volumes. Call it on stroke end / explicit
        # actions, not on every refresh. Uses cheap checks and avoids np.unique() for normal painting.
        if self.seg_model is None or self.mask is None:
            return
        try:
            m_arr = np.asarray(self.mask)
            if m_arr.shape != self.seg_model.labels.shape:
                return
            lbl = self.seg_model.ensure_active()
            labels = self.seg_model.labels

            # Fast path for normal painting: active mask is binary (0/1).
            # Avoid np.unique() full-volume scan.
            is_binary_like = force_binary
            if not is_binary_like:
                try:
                    # cheap check: max value tells us if it's binary-like
                    mx = int(m_arr.max()) if m_arr.size else 0
                    mn = int(m_arr.min()) if m_arr.size else 0
                    is_binary_like = (mn >= 0 and mx <= 1)
                except Exception:
                    is_binary_like = False

            if is_binary_like:
                m = m_arr > 0
                protect = True
                try:
                    if hasattr(self, 'protect_other_labels_chk') and self.protect_other_labels_chk is not None:
                        protect = bool(self.protect_other_labels_chk.isChecked())
                except Exception:
                    protect = True

                # Fast path: no other labels exist -> simple assign/clear.
                try:
                    has_other_labels = bool(np.any((labels != 0) & (labels != lbl)))
                except Exception:
                    has_other_labels = True

                if (not protect) or (not has_other_labels):
                    # No protection needed or no conflicting labels.
                    labels[(labels == lbl) & (~m)] = 0
                    labels[m] = lbl
                    return

                # Protect other labels: do not overwrite voxels belonging to other segments.
                blocked = m & (labels != 0) & (labels != lbl)
                if np.any(blocked):
                    m2 = m & (~blocked)
                    try:
                        # Keep working mask consistent with protected labels.
                        if self.mask is not None and self.mask.shape == m2.shape:
                            self.mask[m2 != m] = 0
                    except Exception:
                        pass
                    m = m2
                labels[(labels == lbl) & (~m)] = 0
                labels[m & ((labels == 0) | (labels == lbl))] = lbl
                return

            # Multi-label mask: preserve all labels (do not collapse to active label).
            # This path is for imports / explicit multi-label loads (rare, not per-brush-stroke).
            labels[:] = np.clip(m_arr, 0, 65535).astype(labels.dtype)
            try:
                existing = set(getattr(self.seg_model, 'segments', {}).keys())
                unique_nonzero = [int(v) for v in np.unique(m_arr) if int(v) != 0]
                palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                           '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                for vi in unique_nonzero:
                    if vi in existing:
                        continue
                    try:
                        from ..segmentation_model import SegmentDef
                        name = f"Segment {vi}"
                        color = palette[(max(1, vi) - 1) % len(palette)]
                        self.seg_model.segments[vi] = SegmentDef(label=vi, name=name, color=color)
                    except Exception:
                        pass
                if self.seg_model.active_label not in self.seg_model.segments and self.seg_model.segments:
                    self.seg_model.active_label = sorted(self.seg_model.segments.keys())[0]
            except Exception:
                pass
        except Exception:
            pass

    def _sync_mask_from_model(self):
        if self.seg_model is None:
            return
        try:
            self.mask = self.seg_model.active_mask().astype(np.uint8)
        except Exception:
            pass

    def _mask_from_model_labels(self, active_label=None):
        """Refresh the editable active-label mask from the model's label volume."""
        if self.seg_model is None:
            return
        try:
            if active_label is not None:
                try:
                    if int(active_label) in self.seg_model.segments:
                        self.seg_model.active_label = int(active_label)
                except Exception:
                    pass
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
        notifications.information(self, "Segment Statistics", "\n".join(lines))

    def _export_surface(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        label = self._active_label_value()
        mask = self.seg_model.mask_for_label(label)
        if not np.any(mask):
            notifications.information(self, "Export surface", "Active segment is empty.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export surface mesh", f"segment_{label}.stl", "STL (*.stl);;OBJ (*.obj);;PLY (*.ply);;VTK (*.vtk)")
        if not path:
            return
        mask_copy = np.asarray(mask).astype(np.uint8).copy()
        geometry = self.geometry

        def work(progress=None):
            if progress: progress(10, 100, "Generating surface mesh...")
            from ..segmentation_model import export_surface_mesh_ply, export_surface_mesh_vtk
            lp = path.lower()
            if lp.endswith('.obj') or 'OBJ' in selected:
                info = export_surface_mesh_obj(path, mask_copy, geometry=geometry)
            elif lp.endswith('.ply') or 'PLY' in selected:
                info = export_surface_mesh_ply(path, mask_copy, geometry=geometry)
            elif lp.endswith('.vtk') or 'VTK' in selected:
                info = export_surface_mesh_vtk(path, mask_copy, geometry=geometry)
            else:
                info = export_surface_mesh_stl(path, mask_copy, geometry=geometry)
            if progress: progress(100, 100, "Done")
            return {"path": path, "info": info}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='surface_mesh', extra={'mesh': r.get('info', {}), 'active_label': int(label)})
            msg = f"Saved: {r['path']}\nTriangles: {r['info'].get('triangles')}\nVertices: {r['info'].get('vertices')}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            notifications.information(self, "Surface exported", msg)

        self._run_io_with_progress(
            "Export Surface", "Exporting surface mesh...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
            max_value=100,
        )

    def _export_labels_bundle(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        path, _ = QFileDialog.getSaveFileName(self, "Export labels (.npy)", "segmentation_labels.npy", "NumPy mask (*.npy)")
        if not path:
            return
        # Snapshot data on GUI thread
        try:
            labels = np.asarray(self.seg_model.labels).copy()
            metadata = self.seg_model.to_metadata()
            geometry = self.geometry
            volume = None if self.volume is None else np.asarray(self.volume)
            seg_model = self.seg_model
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))
            return

        def work(progress=None):
            if progress: progress(5, 100, "Saving label mask (.npy)...")
            np.save(path, labels)
            meta_path = str(path) + ".json"
            if progress: progress(25, 100, "Saving metadata (.json)...")
            # metadata json
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
            stats_path = str(path) + ".stats.json"
            if progress: progress(50, 100, "Computing/saving stats...")
            try:
                seg_model.save_stats_json(stats_path, volume_zyx=volume, geometry=geometry)
            except Exception:
                # fallback: write minimal stats
                with open(stats_path, 'w', encoding='utf-8') as f:
                    json.dump({"error": "stats export failed", "shape_zyx": list(labels.shape)}, f, indent=2)
            npz_path = str(path) + ".npz"
            if progress: progress(75, 100, "Saving NPZ bundle...")
            export_labelmap_nifti_like_npz(npz_path, labels, geometry=geometry, metadata=metadata)
            if progress: progress(100, 100, "Done")
            return {"path": path, "meta_path": meta_path, "stats_path": stats_path, "npz_path": npz_path}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='labels_bundle', extra={'meta_path': r.get('meta_path'), 'stats_path': r.get('stats_path'), 'npz_path': r.get('npz_path')})
            msg = f"Saved:\n{r['path']}\n{r['meta_path']}\n{r['stats_path']}\n{r['npz_path']}"
            if sidecar:
                msg += f"\n{sidecar}"
            self.status.setText(f"Labels exported: {r['path']}")
            notifications.information(self, "Labels exported", msg)

        self._run_io_with_progress(
            "Export Labels+Meta", "Exporting labels and metadata...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
            max_value=100,
        )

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

    def _plane_name_from_normal(self, normal) -> str:
        try:
            a = np.abs(np.asarray(normal, dtype=float)).reshape(3)
            idx = int(np.argmax(a))
            return ['Sagittal', 'Coronal', 'Axial'][idx]
        except Exception:
            return 'Unknown'

    def _update_view_orientation_labels(self):
        # Label views by actual patient-plane orientation (not just array axis names).
        if self.geometry is None:
            return
        try:
            axial_name = self._plane_name_from_normal(self.geometry.slice_dir)
            coronal_name = self._plane_name_from_normal(self.geometry.col_dir)
            sagittal_name = self._plane_name_from_normal(self.geometry.row_dir)
            self.axial.title_label.setText(f"{axial_name} (slice axis)")
            self.coronal.title_label.setText(f"{coronal_name} (row axis)")
            self.sagittal.title_label.setText(f"{sagittal_name} (col axis)")
        except Exception:
            pass

    def _build_volume(self):
        # Slice counts may change with a new volume; stop any running cine.
        self.stop_all_cine()
        imgs = [im for im in self.images if im.modality_pixels is not None and im.modality_pixels.ndim == 2]
        if not imgs:
            self.status.setText("No suitable images to build a volume.")
            self._slice_spacing_report = None
            self._update_geometry_warning()
            return
        rows, cols = imgs[0].rows, imgs[0].cols
        filtered = [im for im in imgs if im.rows == rows and im.cols == cols]
        if len(filtered) < 2:
            self.status.setText("Need at least 2 slices.")
            if filtered:
                self._volume_images = list(filtered)
                self.volume = filtered[0].modality_pixels[np.newaxis, :, :]
            self._slice_spacing_report = None
            self._update_geometry_warning()
            return
        def key(im: DicomImage):
            loc = im.slice_location if im.slice_location is not None else float("inf")
            inst = im.instance_number if im.instance_number is not None else 10**9
            # Multi-frame files share InstanceNumber across frames; frame_index
            # preserves the native frame order as the tiebreaker.
            return (loc, inst, int(getattr(im, "frame_index", 0) or 0))
        filtered.sort(key=key)
        # Store the exact slice list/order used to build the volume so exports (e.g. DICOM SEG)
        # reference the same slices in the same order as the mask.
        self._volume_images = list(filtered)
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
        # Geometry sanity check: volume/MPR/SEG math assumes uniform slice
        # spacing. Real series are sometimes irregular; flag it visibly.
        self._slice_spacing_report = None
        try:
            from ..mpr.volume_geometry import slice_spacing_report
            self._slice_spacing_report = slice_spacing_report(filtered)
        except Exception:
            self._slice_spacing_report = None
        self._update_geometry_warning()
        try:
            self.seg_model = SegmentationModel((z, y, x))
            self._sync_segment_combo()
        except Exception:
            self.seg_model = None
        self._update_view_orientation_labels()
        try:
            self._load_slice_labels()
        except Exception:
            self._slice_labels = []

    def _geometry_warnings(self) -> list[str]:
        """Human-readable geometry warnings for the loaded series."""
        out: list[str] = []
        try:
            rep = getattr(self, '_slice_spacing_report', None)
            if isinstance(rep, dict):
                out.extend(str(w) for w in (rep.get('warnings') or []))
        except Exception:
            pass
        try:
            geom = getattr(self, 'geometry', None)
            if geom is not None:
                for w in (getattr(geom, 'warnings', None) or []):
                    sw = str(w)
                    # "Irregular slice spacing detected; using median spacing" is
                    # already covered by the report above (with numbers).
                    if 'irregular slice spacing' in sw.lower():
                        continue
                    if sw not in out:
                        out.append(sw)
        except Exception:
            pass
        return out

    def _update_geometry_warning(self) -> None:
        """Show/hide the geometry warning banner above the slice views."""
        try:
            label = getattr(self, 'geometry_warning_label', None)
            if label is None:
                return
            warns = self._geometry_warnings()
            if warns:
                text = " \u26a0 Geometry warning: " + " ".join(warns[:2])
                if len(warns) > 2:
                    text += f" (+{len(warns) - 2} more)"
                label.setText(text)
                label.setToolTip("\n".join(warns))
                label.setVisible(True)
            else:
                label.setText("")
                label.setToolTip("")
                label.setVisible(False)
        except Exception:
            pass

    def _wire(self):
        self.axial.slider.valueChanged.connect(self._schedule_view_refresh)
        self.coronal.slider.valueChanged.connect(self._schedule_view_refresh)
        self.sagittal.slider.valueChanged.connect(self._schedule_view_refresh)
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
        if hasattr(self, 'brush_size_spin'):
            try:
                self.brush_size_spin.valueChanged.connect(lambda _v: self._refresh_brush_cursor_previews())
            except Exception:
                pass
        if hasattr(self, 'chk_3d_brush'):
            try:
                self.chk_3d_brush.toggled.connect(lambda _v: self._refresh_brush_cursor_previews())
            except Exception:
                pass
        # AI wiring
        if hasattr(self, 'btn_ai_start'):
            self.btn_ai_start.clicked.connect(self._ai_start_service)
            self.btn_ai_stop.clicked.connect(self._ai_stop_service)
            self.btn_ai_refresh.clicked.connect(self._ai_refresh)
            self.btn_ai_load_model.clicked.connect(self._ai_refresh)
            try:
                self.ai_model_combo.currentIndexChanged.connect(self._on_ai_model_changed)
            except Exception:
                pass
            self.btn_ai_load_selected.clicked.connect(self._ai_load_selected_model)
            self.btn_ai_install.clicked.connect(self._ai_install_selected_model)
            self.btn_ai_run.clicked.connect(self._ai_run_segmentation)
            self.btn_ai_cancel.clicked.connect(self._ai_cancel_job)
            self.btn_ai_import.clicked.connect(self._ai_import_result)
            # Auto-check if service is already running.
            QTimer.singleShot(800, self._ai_refresh)

    # ---------------------------- Slice labels (DB-backed) ----------------------------
    def _ensure_label_store(self):
        if self._label_store is None:
            try:
                from ..label_store import LabelStore
                self._label_store = LabelStore()
            except Exception:
                self._label_store = None
        return self._label_store

    def _current_series_uid(self) -> str:
        try:
            imgs = self.images or []
            if imgs:
                return str(getattr(imgs[0], 'series_instance_uid', '') or '')
        except Exception:
            pass
        return ''

    def _current_study_uid(self) -> str:
        try:
            imgs = self.images or []
            if imgs:
                return str(getattr(imgs[0], 'study_instance_uid', '') or '')
        except Exception:
            pass
        return ''

    def _load_slice_labels(self):
        store = self._ensure_label_store()
        if store is None:
            self._slice_labels = []
            return
        try:
            self._slice_labels = store.list_labels(series_uid=self._current_series_uid())
        except Exception:
            self._slice_labels = []

    def _on_toggle_slice_labels(self, checked: bool):
        self._show_slice_labels = bool(checked)
        if self._show_slice_labels:
            # Always reload so labels from DB / other sessions are visible.
            self._load_slice_labels()
        else:
            try:
                QToolTip.hideText()
            except Exception:
                pass
        self._refresh_all()

    def _image_point_to_voxel(self, plane: str, x: int, y: int) -> Optional[tuple[int, int, int]]:
        if self.volume is None:
            return None
        zdim, ydim, xdim = self.volume.shape
        # x,y are image coordinates of the view (the composed slice image, which is
        # spacing-stretched by _scale_image() in _refresh_all). Convert to voxel
        # indices with the same scale factors the seed-pick handlers use
        # (_on_axial_pick / _on_coronal_pick / _on_sagittal_pick), otherwise clicks
        # on coronal/sagittal views land on the wrong slice whenever slice spacing
        # differs from pixel spacing.
        if plane == 'axial':
            view = getattr(self, 'axial', None)
            img_w = max(1, int(getattr(view, '_image_size', (xdim, ydim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (xdim, ydim))[1]))
            zi = int(self.axial.slider.value())
            xi = int(max(0, min(xdim - 1, round(x * (xdim / img_w)))))
            yi = int(max(0, min(ydim - 1, round(y * (ydim / img_h)))))
            return (zi, yi, xi)
        if plane == 'coronal':
            view = getattr(self, 'coronal', None)
            img_w = max(1, int(getattr(view, '_image_size', (xdim, zdim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (xdim, zdim))[1]))
            yi = int(self.coronal.slider.value())
            xi = int(max(0, min(xdim - 1, round(x * (xdim / img_w)))))
            # y here is display-row in coronal image (0 top = max z). Convert to zi.
            zi_display = int(round(y * (zdim / img_h)))
            zi_display = max(0, min(zdim - 1, zi_display))
            zi = int((zdim - 1) - zi_display)
            return (zi, yi, xi)
        if plane == 'sagittal':
            view = getattr(self, 'sagittal', None)
            img_w = max(1, int(getattr(view, '_image_size', (ydim, zdim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (ydim, zdim))[1]))
            xi = int(self.sagittal.slider.value())
            yi = int(max(0, min(ydim - 1, round(x * (ydim / img_w)))))
            zi_display = int(round(y * (zdim / img_h)))
            zi_display = max(0, min(zdim - 1, zi_display))
            zi = int((zdim - 1) - zi_display)
            return (zi, yi, xi)
        return None

    # ---------- physical (mm) measurement helpers ----------

    def _mm_per_image_px(self, plane: str) -> tuple[float, float]:
        """Millimetres per (x, y) pixel of a plane's composed view image.

        The composed slice images are anisotropically stretched by _scale_image()
        in _refresh_all() (aspect ratio follows voxel spacing), so a view-image
        pixel is not a voxel and not a fixed length. Deliberately keeping the
        layout simple: use the actual rendered image size to recover the scale
        factors actually applied (including _scale_image's clamping), then map
        view-image pixels back to patient millimetres.
        """
        try:
            if self.volume is None:
                return (1.0, 1.0)
            zdim, ydim, xdim = self.volume.shape
            col = float(getattr(self, '_spacing_col', 1.0) or 1.0)
            row = float(getattr(self, '_spacing_row', 1.0) or 1.0)
            sl = float(getattr(self, '_slice_spacing', 1.0) or 1.0)
            plane = str(plane or 'axial')
            if plane == 'coronal':
                view = getattr(self, 'coronal', None)
                ow, oh, mm_x, mm_y = xdim, zdim, col, sl
            elif plane == 'sagittal':
                view = getattr(self, 'sagittal', None)
                ow, oh, mm_x, mm_y = ydim, zdim, row, sl
            else:
                view = getattr(self, 'axial', None)
                ow, oh, mm_x, mm_y = xdim, ydim, col, row
            iw, ih = getattr(view, '_image_size', (0, 0)) or (0, 0)
            sx = (float(iw) / float(ow)) if (iw and ow > 0) else 1.0
            sy = (float(ih) / float(oh)) if (ih and oh > 0) else 1.0
            if sx <= 1e-9:
                sx = 1.0
            if sy <= 1e-9:
                sy = 1.0
            return (mm_x / sx, mm_y / sy)
        except Exception:
            return (1.0, 1.0)

    def _measurement_geometry(self, m: dict) -> dict:
        """Compute pixel and millimetre geometry for a measurement dict.

        Points are stored in view-image coordinates; mm is derived from the
        plane's spacing calibration (see _mm_per_image_px) so the result is a
        patient-space length, not a display length.
        """
        out: dict = {'type': m.get('type'), 'px': (0.0, 0.0), 'mm': (0.0, 0.0), 'angle': None}
        try:
            mtype = m.get('type')
            pts = m.get('points', []) or []
            plane = str(m.get('plane') or 'axial')
            mpx, mpy = self._mm_per_image_px(plane)
            if mtype == 'length' and len(pts) >= 2:
                dx = float(pts[1][0] - pts[0][0]); dy = float(pts[1][1] - pts[0][1])
                out['px'] = (abs(dx), abs(dy))
                out['mm'] = (abs(dx) * mpx, abs(dy) * mpy)
                out['dist_px'] = (dx * dx + dy * dy) ** 0.5
                out['dist_mm'] = (( dx * mpx) ** 2 + (dy * mpy) ** 2) ** 0.5
            elif mtype in ('rect', 'ellipse') and len(pts) >= 2:
                dx = abs(float(pts[1][0] - pts[0][0])); dy = abs(float(pts[1][1] - pts[0][1]))
                out['px'] = (dx, dy)
                out['mm'] = (dx * mpx, dy * mpy)
            elif mtype == 'angle' and len(pts) >= 3:
                import math
                p1, p2, p3 = pts[0], pts[1], pts[2]
                a1 = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                a2 = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]))
                ang = abs(a2 - a1)
                if ang > 180:
                    ang = 360 - ang
                out['angle'] = ang
        except Exception:
            pass
        return out

    def _measurement_text(self, m: dict, *, compact: bool = False) -> str:
        """Human-readable measurement label; millimetres are the primary unit."""
        geo = self._measurement_geometry(m)
        mtype = geo.get('type')
        mm_w, mm_h = geo.get('mm', (0.0, 0.0))
        px_w, px_h = geo.get('px', (0.0, 0.0))
        if mtype == 'length':
            dist_mm = float(geo.get('dist_mm', 0.0) or 0.0)
            dist_px = float(geo.get('dist_px', 0.0) or 0.0)
            if compact:
                return f"{dist_mm:.1f} mm"
            return f"Length: {dist_mm:.2f} mm ({dist_px:.1f} px)"
        if mtype in ('rect', 'ellipse'):
            if compact:
                return f"{mm_w:.1f} \u00d7 {mm_h:.1f} mm"
            return f"{str(mtype).title()} ROI: {mm_w:.1f} \u00d7 {mm_h:.1f} mm ({px_w:.1f} \u00d7 {px_h:.1f} px)"
        if mtype == 'angle':
            ang = geo.get('angle')
            if ang is None:
                return ""
            return f"{ang:.1f}\u00b0"
        return ""

    def _add_slice_label_at(self, view, image_point: tuple[int, int]):
        if self.volume is None:
            return
        plane = str(getattr(view, '_plane', 'axial'))
        try:
            slice_index = int(view.slider.value())
        except Exception:
            slice_index = 0
        x, y = int(image_point[0]), int(image_point[1])
        voxel = self._image_point_to_voxel(plane, x, y)
        if voxel is None:
            return

        # Prefill with active segment name if any (helps accuracy/consistency).
        default_text = ""
        try:
            if self.seg_model is not None:
                seg = self.seg_model.get_active_segment()
                if seg is not None and getattr(seg, 'name', ''):
                    # Only prefill if this voxel belongs to that segment or if mask is present
                    try:
                        if self.mask is not None and tuple(voxel) < self.mask.shape and int(self.mask[voxel]) > 0:
                            default_text = str(seg.name)
                    except Exception:
                        pass
        except Exception:
            default_text = ""
        text, ok = QInputDialog.getText(self, "Add Slice Label", "Label text (structure name):", text=default_text)
        if not ok:
            return
        text = str(text).strip()
        if not text:
            return

        patient = None
        try:
            if self.geometry is not None:
                z, yy, xx = voxel
                p = self.geometry.voxel_to_patient(int(z), int(yy), int(xx))
                patient = (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            patient = None

        # Capture segment identity at the labeled voxel (for structure-hover accuracy).
        seg_name = ""
        seg_label_val = None
        try:
            if self.seg_model is not None:
                seg = self.seg_model.get_active_segment()
                if seg is not None:
                    seg_name = str(getattr(seg, 'name', '') or '')
                    try:
                        seg_label_val = int(getattr(seg, 'label', None))
                    except Exception:
                        seg_label_val = None
            # If the voxel is inside any nonzero mask, prefer that segment label for hover matching.
            if self.mask is not None and voxel is not None:
                z, yy, xx = voxel
                if 0 <= z < self.mask.shape[0] and 0 <= yy < self.mask.shape[1] and 0 <= xx < self.mask.shape[2]:
                    mv = int(self.mask[z, yy, xx])
                    if mv > 0:
                        seg_label_val = mv
                        # try to resolve name from model
                        try:
                            if self.seg_model is not None:
                                for s in (getattr(self.seg_model, 'segments', []) or []):
                                    if int(getattr(s, 'label', -1)) == mv:
                                        seg_name = str(getattr(s, 'name', '') or seg_name)
                                        break
                        except Exception:
                            pass
        except Exception:
            pass

        store = self._ensure_label_store()
        row = None
        if store is not None:
            try:
                row = store.add_label(
                    text=text,
                    plane=plane,
                    slice_index=slice_index,
                    image_x=float(x),
                    image_y=float(y),
                    voxel_zyx=voxel,
                    patient_xyz=patient,
                    series_uid=self._current_series_uid(),
                    study_uid=self._current_study_uid(),
                    source_path=str(getattr(self.images[0], 'path', '') if self.images else ''),
                    segment_name=seg_name,
                    segment_label=seg_label_val,
                )
            except Exception as e:
                notifications.warning(self, "Label save failed", str(e))
                return
        else:
            row = {
                'id': f"LBL_{len(self._slice_labels)+1}",
                'text': text, 'plane': plane, 'slice_index': slice_index,
                'image_x': float(x), 'image_y': float(y),
                'voxel_z': voxel[0], 'voxel_y': voxel[1], 'voxel_x': voxel[2],
                'patient_x': (patient[0] if patient else None),
                'patient_y': (patient[1] if patient else None),
                'patient_z': (patient[2] if patient else None),
                'series_uid': self._current_series_uid(),
                'study_uid': self._current_study_uid(),
                'source_path': str(getattr(self.images[0], 'path', '') if self.images else ''),
                'created_at': '',
                'segment_name': seg_name,
                'segment_label': seg_label_val,
            }
        self._slice_labels.insert(0, row)
        # auto-enable display so user sees the label they just added
        if hasattr(self, 'chk_show_slice_labels') and not self.chk_show_slice_labels.isChecked():
            self.chk_show_slice_labels.setChecked(True)
        else:
            self._refresh_all()
        self.status.setText(f"Label saved: '{text}' ({plane} slice {slice_index}, voxel z={voxel[0]} y={voxel[1]} x={voxel[2]})")

    def _export_slice_labels(self):
        store = self._ensure_label_store()
        if store is None:
            notifications.warning(self, "Labels", "Label store is not available.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export Slice Labels", "slice_labels.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            if path.lower().endswith('.csv') or 'CSV' in str(selected):
                out = store.export_csv(path, series_uid=self._current_series_uid())
            else:
                out = store.export_xlsx(path, series_uid=self._current_series_uid())
            notifications.information(self, "Labels exported", f"Saved labels to:\n{out}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def _delete_slice_label(self, row: dict) -> None:
        if not row:
            return
        label_id = str(row.get('id', '') or '')
        if not label_id:
            return
        try:
            store = self._ensure_label_store()
            if store is not None:
                store.delete_label(label_id)
        except Exception:
            pass
        self._slice_labels = [r for r in (self._slice_labels or []) if str(r.get('id', '')) != label_id]
        try:
            QToolTip.hideText()
        except Exception:
            pass
        self._refresh_all()
        try:
            self.status.setText(f"Deleted label: {row.get('text', '')}")
        except Exception:
            pass

    def _labels_for_view(self, plane: str, slice_index: int) -> list[dict]:
        if not self._show_slice_labels:
            return []
        out = []
        for row in (self._slice_labels or []):
            try:
                if str(row.get('plane')) != str(plane):
                    continue
                if int(row.get('slice_index', -999999)) != int(slice_index):
                    continue
                out.append(row)
            except Exception:
                continue
        return out

    def _slice_label_tooltip(self, view, image_point: tuple[int, int]) -> Optional[str]:
        if not self._show_slice_labels or self.volume is None:
            return None
        plane = str(getattr(view, '_plane', ''))
        try:
            slice_index = int(view.slider.value())
        except Exception:
            return None
        labels = self._labels_for_view(plane, slice_index)
        x, y = float(image_point[0]), float(image_point[1])
        # 1) Nearest explicit label marker on this slice/plane (most precise).
        best = None
        best_d2 = None
        radius = 12.0
        for row in labels:
            try:
                lx = float(row.get('image_x', 0.0))
                ly = float(row.get('image_y', 0.0))
            except Exception:
                continue
            d2 = (lx - x) * (lx - x) + (ly - y) * (ly - y)
            if d2 <= radius * radius and (best_d2 is None or d2 < best_d2):
                best = row
                best_d2 = d2
        if best is not None:
            return self._format_label_tooltip(best)

        # 2) Structure hover: if hovered voxel belongs to a labeled segment, show that label.
        try:
            voxel = self._image_point_to_voxel(plane, int(round(x)), int(round(y)))
            if voxel is None:
                return None
            z, yy, xx = voxel
            # Determine segment label at voxel (prefer composed model/mask).
            seg_label_val = None
            if self.mask is not None and 0 <= z < self.mask.shape[0] and 0 <= yy < self.mask.shape[1] and 0 <= xx < self.mask.shape[2]:
                mv = int(self.mask[z, yy, xx])
                if mv > 0:
                    seg_label_val = mv
            # If no mask hit, try seg_model active/label volumes (cheap-ish single voxel checks).
            if seg_label_val is None and self.seg_model is not None:
                try:
                    for seg in (getattr(self.seg_model, 'segments', []) or []):
                        if not bool(getattr(seg, 'visible', True)):
                            continue
                        m = getattr(seg, 'mask', None)
                        if m is not None and 0 <= z < m.shape[0] and 0 <= yy < m.shape[1] and 0 <= xx < m.shape[2]:
                            if int(m[z, yy, xx]) > 0:
                                seg_label_val = int(getattr(seg, 'label', 0) or 0)
                                break
                except Exception:
                    pass
            if seg_label_val is None:
                return None
            # Find a label record for this segment (prefer same series; most recent).
            candidates = []
            series_uid = self._current_series_uid()
            for row in (self._slice_labels or []):
                try:
                    sl = row.get('segment_label', None)
                    if sl is None:
                        continue
                    if int(sl) != int(seg_label_val):
                        continue
                    # Prefer same series
                    row_series = str(row.get('series_uid', '') or '')
                    if series_uid and row_series and row_series != series_uid:
                        continue
                    candidates.append(row)
                except Exception:
                    continue
            if candidates:
                # Prefer one from same plane+slice, else most recent (list is already desc by created_at)
                same_slice = [r for r in candidates if str(r.get('plane')) == plane and int(r.get('slice_index', -1)) == slice_index]
                chosen = same_slice[0] if same_slice else candidates[0]
                return self._format_label_tooltip(chosen, voxel=voxel)
            # No explicit user label, but maybe show segment name as fallback? No: only user labels.
            return None
        except Exception:
            return None

    def _format_label_tooltip(self, row: dict, *, voxel: Optional[tuple[int, int, int]] = None) -> str:
        parts = [str(row.get('text', 'Label'))]
        seg_name = str(row.get('segment_name', '') or '').strip()
        if seg_name and seg_name.lower() != str(row.get('text', '')).strip().lower():
            parts.append(f"Segment: {seg_name}")
        try:
            vz = row.get('voxel_z'); vy = row.get('voxel_y'); vx = row.get('voxel_x')
            if voxel is not None:
                vz, vy, vx = voxel
            if vz is not None and vy is not None and vx is not None:
                parts.append(f"voxel(z={int(vz)}, y={int(vy)}, x={int(vx)})")
        except Exception:
            pass
        return "\n".join(parts)

    def set_external_tool(self, tool: str) -> None:
        """Receive tool selection from main window (pan/select/zoom/wl/length/etc.)."""
        new_tool = str(tool or 'select')
        old_tool = str(getattr(self, '_external_tool', 'select') or 'select')
        self._external_tool = new_tool
        # Cancel in-progress measurement when switching tools.
        if new_tool != old_tool:
            try:
                am = getattr(self, '_active_measurement', None)
                if am is not None:
                    # Keep only if same tool is still active and it's an angle mid-way? No - be safe and clear.
                    self._active_measurement = None
                    self._refresh_all()
            except Exception:
                self._active_measurement = None

    def set_invert(self, inverted: bool, *, refresh: bool = True) -> None:
        self._invert = bool(inverted)
        if refresh:
            try:
                self._refresh_all()
            except Exception:
                pass

    def toggle_invert(self) -> bool:
        self._invert = not bool(getattr(self, '_invert', False))
        try:
            self._refresh_all()
        except Exception:
            pass
        return bool(self._invert)

    def _active_measurement_tool(self):
        # Main toolbar tool takes precedence for pan/select; measurement modes via combo.
        ext = getattr(self, '_external_tool', None)
        if ext in ('pan', 'select', 'zoom', 'wl'):
            return None
        mode = self.mode_combo.currentText() if hasattr(self, 'mode_combo') else ''
        if mode == 'Measure Length':
            return 'length'
        if mode == 'Measure Angle':
            return 'angle'
        if mode == 'Measure Rect ROI':
            return 'rect'
        if mode == 'Measure Ellipse ROI':
            return 'ellipse'
        # Also allow external toolbar measurement tool to activate measurements.
        if ext == 'length':
            return 'length'
        if ext == 'angle':
            return 'angle'
        if ext == 'rect':
            return 'rect'
        if ext == 'ellipse':
            return 'ellipse'
        return None

    def _refresh_brush_cursor_previews(self):
        # Refresh slice view overlays so brush cursor size/visibility stays in sync.
        try:
            mode = self.mode_combo.currentText() if hasattr(self, 'mode_combo') else ''
        except Exception:
            mode = ''
        if 'Brush' not in str(mode):
            return
        # Keep status in sync with brush settings.
        try:
            r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
            dim = "3D sphere" if (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked()) or "3D" in mode else "2D slice"
            self.status.setText(f"{mode}: radius={r}px ({dim}). Cursor preview shows brush size.")
        except Exception:
            pass
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            try:
                if v is not None and getattr(v, '_hover_img_point', None) is not None:
                    v._update_scaled()
            except Exception:
                pass

    def _on_mode_changed(self, _mode: str):
        self._polygon_points = []
        self._freehand_points = []
        self._freehand_plane = None
        self._freehand_slice_index = None
        self._active_measurement = None
        mode = self.mode_combo.currentText()
        # Remember last non-measure mode so toolbar tool toggles can restore it.
        if mode and not str(mode).startswith("Measure "):
            self._last_non_measure_mode = str(mode)
        if "Freehand" in mode:
            self.status.setText("Freehand draw: press and drag on any slice view to draw around a lesion, then release to fill the contour with the active segment color.")
        elif "Polygon" in mode:
            self.status.setText("Polygon mode: click points on axial slice; click near the first point (or place 20 points) to close/fill.")
        elif "Rectangle" in mode or "Ellipse" in mode:
            if mode.startswith('Measure '):
                self.status.setText(f"{mode}: drag on a slice view to measure.")
            else:
                self.status.setText(f"{mode}: click 2 corners on the axial slice.")
        elif "Brush" in mode:
            r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
            dim = "3D sphere" if (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked()) or "3D" in mode else "2D slice"
            self.status.setText(f"{mode}: drag/click to paint. Radius={r}px ({dim}). Cursor preview shows brush size.")
        elif mode.startswith('Measure '):
            self.status.setText(f"{mode}: drag on any slice view to place measurement. Ctrl+wheel to zoom, middle-drag to pan.")
        # Refresh to show/hide brush cursor preview.
        try:
            for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
                if v is not None and getattr(v, '_hover_img_point', None) is not None:
                    v._update_scaled()
        except Exception:
            pass

    def _toggle_maximize(self, view):
        maximized = self._view_layout.toggle_maximize(view)
        self._maximized_view = view if maximized else None
        for v in (self.axial, self.coronal, self.sagittal):
            v.hint_label.setText("Double-click: restore" if maximized and v is view else "Click: seed · Double-click: maximize")
        self._refresh_all()
        # Keep the cine hint in sync on every view (a view may be animating).
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            try:
                v._update_cine_hint()
            except Exception:
                pass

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
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.axial, '_image_size', (x_dim, y_dim))[0]))
        img_h = max(1, int(getattr(self.axial, '_image_size', (x_dim, y_dim))[1]))
        vx = int(round(x * (x_dim / img_w)))
        vy = int(round(y * (y_dim / img_h)))
        self._seed = (zi, max(0, min(y_dim-1, vy)), max(0, min(x_dim-1, vx)))
        if self._record_freehand_point('axial', self._seed[2], self._seed[1]):
            return
        self.sagittal.slider.blockSignals(True)
        self.sagittal.slider.setValue(self._seed[2])
        self.sagittal.slider.blockSignals(False)
        self.coronal.slider.blockSignals(True)
        self.coronal.slider.setValue(self._seed[1])
        self.coronal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'axial'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            self._refresh_all()

    def _on_coronal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.coronal, '_image_size', (x_dim, z))[0]))
        img_h = max(1, int(getattr(self.coronal, '_image_size', (x_dim, z))[1]))
        vx = int(round(x * (x_dim / img_w)))
        vzi_display = int(round(y * (z / img_h)))
        zi_display = max(0, min(z-1, vzi_display))
        zi = (z - 1 - zi_display)
        xi = max(0, min(x_dim-1, vx))
        yi = self.coronal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('coronal', xi, zi_display):
            return
        self.axial.slider.blockSignals(True)
        self.axial.slider.setValue(zi)
        self.axial.slider.blockSignals(False)
        self.sagittal.slider.blockSignals(True)
        self.sagittal.slider.setValue(xi)
        self.sagittal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'coronal'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            self._refresh_all()

    def _on_sagittal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.sagittal, '_image_size', (y_dim, z))[0]))
        img_h = max(1, int(getattr(self.sagittal, '_image_size', (y_dim, z))[1]))
        vyi = int(round(x * (y_dim / img_w)))
        vzi_display = int(round(y * (z / img_h)))
        zi_display = max(0, min(z-1, vzi_display))
        zi = (z - 1 - zi_display)
        yi = max(0, min(y_dim-1, vyi))
        xi = self.sagittal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('sagittal', yi, zi_display):
            return
        self.axial.slider.blockSignals(True)
        self.axial.slider.setValue(zi)
        self.axial.slider.blockSignals(False)
        self.coronal.slider.blockSignals(True)
        self.coronal.slider.setValue(yi)
        self.coronal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'sagittal'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            self._refresh_all()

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
        # Respect locked active segment.
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg is not None and bool(getattr(seg, 'locked', False)):
                    self.status.setText(f"Segment '{seg.name}' is locked. Unlock it before editing.")
                    return
        except Exception:
            pass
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
        # Local protect-other-labels enforcement (cheap: brush bounding box only).
        if "Paint" in mode and self.seg_model is not None:
            protect = True
            try:
                if hasattr(self, 'protect_other_labels_chk') and self.protect_other_labels_chk is not None:
                    protect = bool(self.protect_other_labels_chk.isChecked())
            except Exception:
                protect = True
            if protect:
                try:
                    lbl = int(getattr(self.seg_model, 'active_label', 1) or 1)
                    local_labels = self.seg_model.labels[z0:z1, y0:y1, x0:x1]
                    blocked = (local_labels != 0) & (local_labels != lbl)
                    if np.any(blocked):
                        region = region & (~blocked)
                except Exception:
                    pass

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
        # Manual brush edit: an AUTOMATIC (AI) result becomes SEMIAUTOMATIC once
        # a human has edited it; a purely manual segment stays MANUAL.
        self._mark_segment_edited()
        # Show active segment context (useful for multi-label editing).
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg is not None:
                    action = "Painting" if "Paint" in mode else "Erasing"
                    self.status.setText(f"{action} segment [{seg.label}] {seg.name} ({seg.color})  r={r}{' 3D' if use_3d else ''}")
        except Exception:
            pass
        # Smooth drawing: defer heavy refresh/stats during drag.
        self._brush_stroke_dirty = True
        self._schedule_brush_refresh()

    def _active_segment_is_locked(self) -> bool:
        try:
            if self.seg_model is None:
                return False
            seg = self.seg_model.segments.get(self.seg_model.active_label)
            return bool(seg is not None and bool(getattr(seg, 'locked', False)))
        except Exception:
            return False

    def _ensure_brush_refresh_timer(self):
        if not hasattr(self, '_brush_refresh_timer'):
            self._brush_refresh_timer = QTimer(self)
            self._brush_refresh_timer.setSingleShot(True)
            self._brush_refresh_timer.setInterval(30)
            self._brush_refresh_timer.timeout.connect(self._do_brush_refresh)
        if not hasattr(self, '_brush_stroke_dirty'):
            self._brush_stroke_dirty = False

    def _schedule_brush_refresh(self):
        # Coalesce rapid mouse-move paints into a single refresh.
        self._ensure_brush_refresh_timer()
        if not self._brush_refresh_timer.isActive():
            self._brush_refresh_timer.start()

    def _schedule_view_refresh(self, *_args):
        # Cine playback drives one view's slider rapidly: refresh only that
        # view, immediately, so playback is smooth and the other planes are
        # not recomposed on every frame.
        axis = self._cine_axis_for_sender()
        if axis is not None:
            try:
                self._refresh_all(only_axes={axis})
            except Exception:
                pass
            return
        # Coalesce rapid slider/wheel/opacity updates for smooth scrolling.
        self._ensure_brush_refresh_timer()
        if not self._brush_refresh_timer.isActive():
            self._brush_refresh_timer.start()

    def _cine_axis_for_sender(self):
        """Return the view axis whose slider emitted the current signal
        and is playing cine, otherwise None."""
        try:
            s = self.sender()
        except Exception:
            s = None
        if s is None:
            return None
        for name in ('axial', 'coronal', 'sagittal'):
            view = getattr(self, name, None)
            if view is None or getattr(view, 'slider', None) is not s:
                continue
            try:
                return name if view.is_cine_playing() else None
            except Exception:
                return None
        return None

    def _do_brush_refresh(self):
        # Refresh views during drag (fast). Stats/emit are finalized on release.
        # Expensive full-model sync is intentionally NOT done here (done on stroke end).
        try:
            self._refresh_all()
        except Exception:
            pass

    def _finish_brush_stroke(self):
        # Called on mouse release after brush painting.
        if not getattr(self, '_brush_stroke_dirty', False):
            return
        self._brush_stroke_dirty = False
        try:
            if hasattr(self, '_brush_refresh_timer') and self._brush_refresh_timer.isActive():
                self._brush_refresh_timer.stop()
        except Exception:
            pass
        # Sync the painted active mask into the multi-label model before stats/export.
        try:
            self._sync_mask_to_model()
        except Exception:
            pass
        try:
            self._refresh_all()
        except Exception:
            pass
        try:
            self._update_stats()
        except Exception:
            pass
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _start_freehand(self, plane: str):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            self._freehand_points = []
            self._freehand_plane = None
            self._freehand_slice_index = None
            return
        if self.volume is None:
            return
        if self._active_segment_is_locked():
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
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
            # For brush modes, finalize the stroke on mouse release.
            if mode in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
                self._finish_brush_stroke()
            return
        if self._freehand_plane != plane:
            return
        if self._active_segment_is_locked():
            self._freehand_points = []
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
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
            # Manual hand-drawn contour: invalidate any prior AI (AUTOMATIC) provenance.
            self._mark_segment_edited()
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
        if self._active_segment_is_locked():
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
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
            try: self._sync_mask_to_model()
            except Exception: pass
            self._mark_segment_edited()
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
            try: self._sync_mask_to_model()
            except Exception: pass
            self._mark_segment_edited()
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
                self._mark_segment_edited()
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

    def _report_measurement(self, m: dict) -> None:
        try:
            txt = self._measurement_text(m)
            if txt:
                m['text'] = txt
                self.status.setText(txt)
        except Exception:
            pass

    def set_window_level(self, wc: float, ww: float, refresh: bool = True) -> None:
        """Set display window/level (for W/L presets from main viewer)."""
        try:
            self._wc = float(wc)
            self._ww = max(1.0, float(ww))
            if refresh:
                self._refresh_all()
        except Exception:
            pass

    def zoom_views(self, factor: float) -> None:
        """Zoom all slice views (used by main toolbar zoom actions)."""
        for v in (getattr(self, 'view_axial', None), getattr(self, 'view_coronal', None), getattr(self, 'view_sagittal', None)):
            if v is None:
                continue
            try:
                old = float(getattr(v, '_zoom_factor', 1.0))
                v._zoom_factor = max(0.2, min(10.0, old * float(factor)))
                v._update_scaled()
            except Exception:
                pass

    def _ensure_mask(self):
        if self.volume is None:
            return False
        if self.mask is None:
            self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        return True

    def _history_snapshot(self, *, full: bool = False):
        # Lightweight snapshot by default (fast): stores active mask only.
        # Full snapshot stores the complete multi-label volume + segment defs (needed for
        # delete/merge/propagate/import/session operations).
        # Arrays are stored via _pack_history_array (compressed for larger volumes)
        # so a deep undo stack does not hold gigabytes of uncompressed copies.
        if self.seg_model is not None:
            try:
                active = int(getattr(self.seg_model, 'active_label', 1))
                if not full:
                    # Fast path: copy only active mask (much smaller than full labels volume).
                    m = self.mask
                    if m is None:
                        m = self.seg_model.active_mask().astype(np.uint8)
                    return {
                        'kind': 'mask',
                        'mask': _pack_history_array(m),
                        'active_label': active,
                    }
                labels = _pack_history_array(np.asarray(self.seg_model.labels))
                return {
                    'kind': 'labels',
                    'labels': labels,
                    'active_label': active,
                    'segments': {int(k): {'name': v.name, 'color': v.color, 'opacity': float(getattr(v, 'opacity', 0.35)), 'visible': bool(getattr(v, 'visible', True)), 'locked': bool(getattr(v, 'locked', False)), 'category': str(getattr(v, 'category', 'General')), 'note': str(getattr(v, 'note', '')), 'algorithm_type': str(getattr(v, 'algorithm_type', 'MANUAL') or 'MANUAL'), 'provenance': dict(getattr(v, 'provenance', {}) or {})} for k, v in getattr(self.seg_model, 'segments', {}).items()},
                }
            except Exception:
                pass
        if self.mask is None:
            if self.volume is None:
                return None
            return {'kind': 'mask', 'mask': _pack_history_array(np.zeros_like(self.volume, dtype=np.uint8)), 'active_label': 1}
        return {'kind': 'mask', 'mask': _pack_history_array(np.asarray(self.mask)), 'active_label': int(getattr(self.seg_model, 'active_label', 1) if self.seg_model is not None else 1)}

    def _restore_history_snapshot(self, snap):
        if snap is None:
            return
        # Dict snapshot (new format)
        if isinstance(snap, dict):
            kind = snap.get('kind')
            if kind == 'labels' and self.seg_model is not None and 'labels' in snap:
                labels = _unpack_history_array(snap['labels'])
                if labels.shape == self.seg_model.labels.shape:
                    self.seg_model.labels[:] = labels.astype(self.seg_model.labels.dtype)
                    # restore segment defs (best effort)
                    segs = snap.get('segments') or {}
                    try:
                        if segs:
                            from ..segmentation_model import SegmentDef
                            new_segments = {}
                            for k, v in segs.items():
                                try:
                                    lbl = int(k)
                                except Exception:
                                    continue
                                if not isinstance(v, dict):
                                    continue
                                new_segments[lbl] = SegmentDef(
                                    label=lbl,
                                    name=str(v.get('name') or f'Segment {lbl}'),
                                    color=str(v.get('color') or '#3DDC97'),
                                    opacity=float(v.get('opacity', 0.35)),
                                    visible=bool(v.get('visible', True)),
                                    locked=bool(v.get('locked', False)),
                                    category=str(v.get('category', 'General')),
                                    note=str(v.get('note', '')),
                                    algorithm_type=str(v.get('algorithm_type') or 'MANUAL'),
                                    provenance=dict(v.get('provenance') or {}),
                                )
                            if new_segments:
                                self.seg_model.segments = new_segments
                    except Exception:
                        pass
                    active = int(snap.get('active_label', getattr(self.seg_model, 'active_label', 1)))
                    if active not in self.seg_model.segments and self.seg_model.segments:
                        active = sorted(self.seg_model.segments.keys())[0]
                    self.seg_model.active_label = active
                    self._mask_from_model_labels(active_label=active)
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                        self._sync_segment_table()
                    except Exception:
                        pass
                    return
            if kind == 'mask' and 'mask' in snap:
                arr = _unpack_history_array(snap['mask'])
                active = int(snap.get('active_label', getattr(self.seg_model, 'active_label', 1) if self.seg_model is not None else 1))
                self.mask = arr.copy()
                try:
                    if self.seg_model is not None:
                        # Ensure active label exists.
                        if active in getattr(self.seg_model, 'segments', {}):
                            self.seg_model.active_label = active
                        self._sync_mask_to_model(force_binary=True)
                        # Refresh active mask view from model (keeps consistency)
                        self._mask_from_model_labels(active_label=int(getattr(self.seg_model, 'active_label', active)))
                        self._sync_segment_style_fields()
                        self._sync_segment_table()
                except Exception:
                    pass
                return
            # Backward compat: dict with 'labels' but no 'kind'
            if 'labels' in snap and self.seg_model is not None:
                snap2 = dict(snap)
                snap2['kind'] = 'labels'
                return self._restore_history_snapshot(snap2)

        # Legacy/plain mask snapshot (old format)
        arr = np.asarray(snap)
        self.mask = arr.copy()
        try:
            if self.seg_model is not None:
                self._sync_mask_to_model(force_binary=True)
        except Exception:
            pass

    def _history_used_bytes(self) -> int:
        return sum(_history_snapshot_nbytes(s) for s in (self._history or [])) + \
               sum(_history_snapshot_nbytes(s) for s in (self._redo or []))

    def _history_update_ui(self) -> None:
        """Show the undo/redo stack size against the memory budget in the toolbar."""
        try:
            if hasattr(self, 'btn_undo') and self.btn_undo is not None:
                used = self._history_used_bytes() / (1024.0 * 1024.0)
                limit = self._history_bytes_limit / (1024.0 * 1024.0)
                self.btn_undo.setToolTip(
                    f"Undo — {len(self._history)}/{self._history_limit} steps, "
                    f"{used:.0f} of {limit:.0f} MB history budget"
                )
        except Exception:
            pass

    def _trim_history_stack(self, stack: list) -> list:
        """Enforce the step limit and the memory budget (oldest-first eviction)."""
        limit = max(1, int(getattr(self, '_history_bytes_limit', 512 * 1024 * 1024)))
        try:
            while len(stack) > self._history_limit:
                stack.pop(0)
            used = sum(_history_snapshot_nbytes(s) for s in stack)
            while len(stack) > 1 and used > limit:
                dropped = stack.pop(0)
                used -= _history_snapshot_nbytes(dropped)
        except Exception:
            pass
        return stack

    def _push_history(self, *, full: bool = False):
        snap = self._history_snapshot(full=full)
        if snap is None:
            return
        self._history.append(snap)
        self._trim_history_stack(self._history)
        self._redo.clear()
        self._history_update_ui()

    def _undo_mask(self):
        if not self._history:
            return
        cur = self._history_snapshot()
        if cur is not None:
            self._redo.append(cur)
            self._trim_history_stack(self._redo)
        snap = self._history.pop()
        self._restore_history_snapshot(snap)
        self._update_stats(); self._refresh_all()
        self._history_update_ui()
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _redo_mask(self):
        if not self._redo:
            return
        cur = self._history_snapshot()
        if cur is not None:
            self._history.append(cur)
            self._trim_history_stack(self._history)
        snap = self._redo.pop()
        self._restore_history_snapshot(snap)
        self._update_stats(); self._refresh_all()
        self._history_update_ui()
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _apply_threshold(self):
        if self.volume is None:
            return
        self._push_history()
        lo = int(self.thr_min.value())
        hi = int(self.thr_max.value())
        self.mask = ((self.volume >= lo) & (self.volume <= hi)).astype(np.uint8)
        self._mark_segment_tool('Threshold', algorithm_type='SEMIAUTOMATIC',
                                family='HistogramAnalysis', parameters={'min': lo, 'max': hi})
        self._update_stats()
        self._refresh_all()
        self.maskChanged.emit(self.mask)
        self.status.setText(f"Threshold mask applied: [{lo}, {hi}]")

    def _apply_region_grow(self):
        if self.volume is None or self._seed is None:
            notifications.information(self, "Seed required", "Click on a slice to select a seed point first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image/scipy is required for region growing.")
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
        self._mark_segment_tool('Region grow', algorithm_type='SEMIAUTOMATIC',
                                family='NeighborhoodAnalysis',
                                parameters={'seed_value': round(seed_val, 2), 'tolerance': round(tol, 2)})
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
        self._mark_segment_tool('Fill holes', family='MorphologicalOperations')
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
        self._mark_segment_tool(f'Morphological {kind}', family='MorphologicalOperations')
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _remove_small_islands(self, min_size: int = 500) -> None:
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        try:
            from skimage.morphology import remove_small_objects
            cleaned = remove_small_objects(self.mask.astype(bool), min_size=min_size)
            self.mask = cleaned.astype(np.uint8)
            self._mark_segment_tool('Remove small islands', family='MorphologicalOperations',
                                    parameters={'min_size_voxels': int(min_size)})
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
        self._mark_segment_tool('Keep largest component', family='MorphologicalOperations')
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _clear_mask(self):
        if self.volume is None:
            return
        self._push_history()
        self.mask = np.zeros_like(self.volume, dtype=np.uint8)
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    # ---------- per-segment provenance (DICOM SEG algorithm type) ----------

    _AI_PROVENANCE_KEYS = ('algorithm_type', 'name', 'version', 'source', 'family',
                           'parameters', 'job_id', 'model_id', 'model_hash')

    def _set_segment_provenance(self, label: int, prov: dict | None) -> None:
        """Record provenance for one segment (kept in SegmentDef fields)."""
        try:
            if self.seg_model is None:
                return
            seg = self.seg_model.segments.get(int(label))
            if seg is None:
                return
            p = dict(getattr(seg, 'provenance', {}) or {})
            for k in self._AI_PROVENANCE_KEYS:
                if prov and k in prov and prov[k] is not None:
                    p[k] = prov[k]
            seg.provenance = p
            if prov and prov.get('algorithm_type'):
                seg.algorithm_type = str(prov['algorithm_type']).upper()
        except Exception:
            pass

    def _mark_segment_edited(self, label=None) -> None:
        """Record that a segment was edited with a built-in tool.

        A manual edit invalidates a prior AUTOMATIC (AI) or SEMIAUTOMATIC
        provenance: the result is no longer purely algorithmic output, so it
        is exported as SEMIAUTOMATIC (refined), never as AUTOMATIC again.
        """
        try:
            if self.seg_model is None:
                return
            if label is None:
                label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            seg = self.seg_model.segments.get(int(label))
            if seg is None:
                return
            cur = str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL').upper()
            if cur == 'AUTOMATIC':
                seg.algorithm_type = 'SEMIAUTOMATIC'
                p = dict(getattr(seg, 'provenance', {}) or {})
                p['refined_manually'] = True
                p.setdefault('name', 'MedView manual refinement')
                seg.provenance = p
        except Exception:
            pass

    def _mark_segment_tool(self, tool_name: str, *, algorithm_type: str = 'SEMIAUTOMATIC',
                           family: str = 'MorphologicalOperations', parameters: dict | None = None) -> None:
        """Record that the active segment was produced by a built-in tool."""
        try:
            lbl = int(getattr(self.seg_model, 'active_label', 1) or 1) if self.seg_model is not None else 1
            prov = {
                'algorithm_type': algorithm_type,
                'name': f'MedView {tool_name}',
                'version': _medview_version(),
                'source': 'MedView',
                'family': family,
            }
            if parameters:
                prov['parameters'] = dict(parameters)
            self._set_segment_provenance(lbl, prov)
        except Exception:
            pass

    def _mark_all_present_segments_ai(self, job_id: str, model_id: str, model_hash: str = '') -> None:
        """Record AUTOMATIC provenance for every non-empty label just imported from AI."""
        try:
            if self.seg_model is None:
                return
            present = [int(v) for v in np.unique(self.seg_model.labels) if int(v) != 0]
            for lbl in present:
                self._set_segment_provenance(lbl, {
                    'algorithm_type': 'AUTOMATIC',
                    'name': str(model_id or 'MedView AI model'),
                    'version': _medview_version(),
                    'source': 'MedView AI service',
                    'family': 'ArtificialIntelligence',
                    'job_id': str(job_id or ''),
                    'model_id': str(model_id or ''),
                    'model_hash': str(model_hash or ''),
                })
        except Exception:
            pass

    def _segment_provenance_map(self) -> dict:
        """Provenance dict keyed by label value, for export_dicom_seg()."""
        out = {}
        try:
            if self.seg_model is not None:
                for lbl, seg in (self.seg_model.segments or {}).items():
                    p = dict(getattr(seg, 'provenance', {}) or {})
                    p.setdefault('algorithm_type', str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL'))
                    out[int(lbl)] = p
        except Exception:
            pass
        return out

    def _apply_imported_seg_metadata(self, meta: dict | None) -> None:
        """Carry DICOM SEG segment names/provenance onto the imported segments.

        The SEG labelmap uses segment numbers as voxel values, so the SEG
        ``segment_number`` maps directly to the model's label value.
        """
        if self.seg_model is None or not isinstance(meta, dict):
            return
        segs_meta = meta.get('segments')
        if not isinstance(segs_meta, list) or not segs_meta:
            return
        from ..segmentation_model import SegmentDef
        for s in segs_meta:
            try:
                if not isinstance(s, dict):
                    continue
                lbl = int(s.get('segment_number') or 0)
                if lbl <= 0:
                    continue
                seg = self.seg_model.segments.get(lbl)
                if seg is None:
                    seg = SegmentDef(label=lbl, name=f"Segment {lbl}")
                    self.seg_model.segments[lbl] = seg
                seg_name = str(s.get('segment_label') or '').strip()
                if seg_name and (seg.name in (f"Segment {lbl}", "") or seg.name.startswith("Segment ")):
                    seg.name = seg_name
                at = str(s.get('algorithm_type') or '').upper().strip()
                if at in ('MANUAL', 'SEMIAUTOMATIC', 'AUTOMATIC'):
                    seg.algorithm_type = at
                ident = s.get('algorithm_identification') if isinstance(s.get('algorithm_identification'), dict) else {}
                alg_name = str(s.get('algorithm_name') or ident.get('name') or '').strip()
                if at and at != 'MANUAL':
                    prov = dict(getattr(seg, 'provenance', {}) or {})
                    prov['algorithm_type'] = at
                    if alg_name:
                        prov['name'] = alg_name
                    if ident.get('version'):
                        prov['version'] = str(ident['version'])
                    if ident.get('source'):
                        prov['source'] = str(ident['source'])
                    if ident.get('family'):
                        prov['family'] = str(ident['family'])
                    if ident.get('parameters'):
                        # AlgorithmParameters is a flat "k=v,k=v" string in DICOM.
                        prov['parameters_raw'] = str(ident['parameters'])
                    seg.provenance = prov
                elif at == 'MANUAL':
                    seg.provenance = dict(getattr(seg, 'provenance', {}) or {})
                    seg.provenance['algorithm_type'] = 'MANUAL'
            except Exception:
                continue
        try:
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
        except Exception:
            pass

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
        logging.getLogger("medview.segmentation").info("Mask export requested")
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Mask", "mask.npy", "NumPy Array (*.npy)")
        if not path:
            return
        self._sync_mask_to_model()
        mask = np.asarray(self.mask).copy()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing mask export...")
            np.save(path, mask)
            if progress: progress(100, 100, "Done")
            return {"path": path}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='mask_npy')
            msg = f"Mask saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Mask saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        self._run_io_with_progress(
            "Export Mask", "Exporting mask (.npy)...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
            max_value=100,
        )

    def _export_nifti(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export NIfTI", "segmentation.nii.gz", "NIfTI (*.nii.gz *.nii)")
        if not path:
            return
        self._sync_mask_to_model()
        geom = getattr(self, 'geometry', None)
        geometry = self._geometry_manifest_dict() if geom is not None else None
        export_mask = self.mask
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                export_mask = self.seg_model.labels
        except Exception:
            export_mask = self.mask
        mask = np.asarray(export_mask).astype(np.uint16).copy()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing NIfTI export...")
            from ..segmentation.io.nifti_io import export_labelmap_nifti
            if progress: progress(30, 100, "Writing NIfTI file...")
            export_labelmap_nifti(path, mask, geometry=geometry, metadata={"source": "medview"})
            if progress: progress(100, 100, "Done")
            return {"path": path}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='mask_nifti')
            msg = f"NIfTI saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"NIfTI saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        self._run_io_with_progress(
            "Export NIfTI", "Exporting NIfTI mask...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "NIfTI export failed", str(msg)),
            max_value=100,
        )

    def _export_nrrd(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export NRRD", "segmentation.nrrd", "NRRD (*.nrrd)")
        if not path:
            return
        self._sync_mask_to_model()
        geom = getattr(self, 'geometry', None)
        geometry = self._geometry_manifest_dict() if geom is not None else None
        export_mask = self.mask
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                export_mask = self.seg_model.labels
        except Exception:
            export_mask = self.mask
        mask = np.asarray(export_mask).astype(np.uint16).copy()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing NRRD export...")
            from ..segmentation.io.nrrd_io import save_nrrd
            if progress: progress(30, 100, "Writing NRRD file...")
            save_nrrd(path, mask, geometry=geometry, metadata={"source": "medview"})
            if progress: progress(100, 100, "Done")
            return {"path": path}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='mask_nrrd')
            msg = f"NRRD saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"NRRD saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        self._run_io_with_progress(
            "Export NRRD", "Exporting NRRD mask...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "NRRD export failed", str(msg)),
            max_value=100,
        )

    def _export_dicom_seg(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export DICOM SEG", "segmentation.dcm", "DICOM SEG (*.dcm)")
        if not path:
            return
        try:
            self._sync_mask_to_model()
            # Build source datasets in the exact slice order used to build the volume/mask.
            volume_images = list(getattr(self, '_volume_images', None) or [])
            if not volume_images:
                # Fallback for older state: try to reconstruct from current images.
                volume_images = [im for im in (self.images or []) if getattr(im, 'modality_pixels', None) is not None and getattr(im, 'modality_pixels', None).ndim == 2]
            source_datasets = []
            for im in volume_images:
                ds = getattr(im, 'dataset', None)
                if ds is not None:
                    source_datasets.append(ds)
            if not source_datasets:
                raise ValueError("No source DICOM datasets available for DICOM SEG export.")
            # If there is a slice-count mismatch, give a clear message.
            if self.mask is not None and len(source_datasets) != int(self.mask.shape[0]):
                raise ValueError(
                    f"Source slice count ({len(source_datasets)}) does not match mask slices ({int(self.mask.shape[0])}). "
                    "The segmentation volume and source DICOM series must match."
                )
            label_map = {}
            export_mask = self.mask
            try:
                if self.seg_model is not None:
                    for seg in self.seg_model.segments.values():
                        label_map[int(seg.label)] = str(seg.name)
                    # Export the full multi-label segmentation (includes all segments), not just the active one.
                    if getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                        export_mask = self.seg_model.labels
            except Exception:
                export_mask = self.mask
            if export_mask is None:
                raise ValueError("No segmentation mask to export.")
            mask = np.asarray(export_mask).copy()
            # Copy label_map for thread safety
            label_map = dict(label_map)
            # Per-segment provenance (algorithm type MANUAL/SEMIAUTOMATIC/AUTOMATIC)
            provenance = self._segment_provenance_map()
        except Exception as e:
            notifications.warning(self, "DICOM SEG export failed", str(e))
            return

        def work(progress=None):
            if progress: progress(5, 100, "Preparing DICOM SEG export...")
            from ..segmentation.io.dicom_seg import export_dicom_seg
            if progress: progress(20, 100, "Building DICOM SEG object...")
            out = export_dicom_seg(path, mask, source_datasets=source_datasets, label_map=label_map, provenance=provenance)
            if progress: progress(100, 100, "Done")
            return {"path": str(out)}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='dicom_seg', extra={'label_map': {str(k): v for k, v in (label_map or {}).items()}, 'segment_provenance': {str(k): v for k, v in (provenance or {}).items()}})
            msg = f"DICOM SEG saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"DICOM SEG saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        self._run_io_with_progress(
            "Export DICOM SEG", "Exporting DICOM SEG...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "DICOM SEG export failed", str(msg)),
            max_value=100,
        )

    def _export_segmented_slice_pngs(self):
        """Export axial slices that contain segmentation as PNG images (base image + mask overlay)."""
        if self.mask is None or self.volume is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select folder for segmented slice PNGs")
        if not folder:
            return
        self._sync_mask_to_model()
        export_mask = self.mask
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                export_mask = self.seg_model.labels
        except Exception:
            export_mask = self.mask
        mask = np.asarray(export_mask).copy()
        if mask.ndim != 3:
            notifications.warning(self, "Export failed", f"Expected 3D mask, got {mask.shape}")
            return
        zs = np.where(np.any(mask > 0, axis=(1, 2)))[0]
        if len(zs) == 0:
            notifications.information(self, "No segmented slices", "Mask is empty - nothing to export.")
            return
        volume = np.asarray(self.volume).copy()
        wc = float(getattr(self, '_wc', 40.0))
        ww = float(getattr(self, '_ww', 400.0))
        alpha = 0.45
        try:
            if hasattr(self, 'opacity_slider'):
                alpha = max(0.05, min(0.95, float(self.opacity_slider.value()) / 100.0))
        except Exception:
            alpha = 0.45
        # Capture segment styles
        seg_styles = []
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'segments', None):
                for label, seg in sorted(self.seg_model.segments.items()):
                    if not getattr(seg, 'visible', True):
                        continue
                    color_hex = str(getattr(seg, 'color', '#00ff66') or '#00ff66').lstrip('#')
                    if len(color_hex) != 6:
                        color_hex = '00ff66'
                    try:
                        rv = int(color_hex[0:2], 16); gv = int(color_hex[2:4], 16); bv = int(color_hex[4:6], 16)
                    except Exception:
                        rv, gv, bv = 0, 255, 102
                    seg_styles.append((int(label), rv, gv, bv))
        except Exception:
            seg_styles = []
        folder_str = str(folder)

        def work(progress=None):
            folder_p = Path(folder_str)
            folder_p.mkdir(parents=True, exist_ok=True)
            total = max(1, len(zs))
            saved = 0
            for i, z in enumerate(zs.tolist()):
                if progress:
                    progress(i, total, f"Exporting slice {i+1}/{total} (z={int(z)})...")
                base = np.asarray(volume[z, :, :], dtype=np.float32)
                ww_eff = ww if ww > 0 else 1.0
                lo = wc - ww_eff / 2.0
                hi = wc + ww_eff / 2.0
                gray = np.clip((base - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                gray_u8 = (gray * 255.0).astype(np.uint8)
                rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)

                sl = mask[z, :, :]
                if seg_styles:
                    for label, rv, gv, bv in seg_styles:
                        m = (sl == int(label))
                        if not np.any(m):
                            continue
                        for c, val in enumerate((rv, gv, bv)):
                            ch = rgb[..., c]
                            ch[m] = (1.0 - alpha) * ch[m] + alpha * float(val)
                            rgb[..., c] = ch
                else:
                    m = sl > 0
                    if np.any(m):
                        for c, val in enumerate((0, 255, 102)):
                            ch = rgb[..., c]
                            ch[m] = (1.0 - alpha) * ch[m] + alpha * float(val)
                            rgb[..., c] = ch

                rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
                h, w = rgb_u8.shape[:2]
                qimg = QImage(rgb_u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                out_path = folder_p / f"seg_slice_z{int(z):04d}.png"
                if not qimg.save(str(out_path), "PNG"):
                    raise RuntimeError(f"Failed to save {out_path}")
                saved += 1
            if progress:
                progress(total, total, "Done")
            return {"folder": folder_str, "saved": saved}

        def _done(r):
            # Write summary next to the folder (as a JSON file inside folder)
            sidecar = None
            try:
                sidecar = self._write_export_sidecar(str(Path(r['folder']) / 'segmented_slices_export'), kind='segmented_slice_pngs', extra={'slices_exported': int(r.get('saved', 0)), 'folder': str(r.get('folder', ''))})
            except Exception:
                sidecar = None
            msg = f"Exported {r['saved']} segmented slice PNG(s) to:\n{r['folder']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Exported {r['saved']} segmented slice PNG(s) to: {r['folder']}")
            notifications.information(self, "Export complete", msg)

        self._run_io_with_progress(
            "Export Segmented Slices", f"Exporting {len(zs)} segmented slice(s)...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
            max_value=max(1, len(zs)),
        )

    def _save_segmentation_session(self):
        if self.seg_model is None or self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Segmentation Session", "segmentation_session.seg.npz", "MedView Seg Session (*.seg.npz *.npz)")
        if not path:
            return
        self._sync_mask_to_model()
        labels = np.asarray(self.seg_model.labels).copy()
        segments = []
        try:
            for _label, seg in sorted(self.seg_model.segments.items()):
                segments.append({
                    "label": int(seg.label),
                    "name": str(seg.name),
                    "color": str(seg.color),
                    "opacity": float(getattr(seg, 'opacity', 0.35)),
                    "visible": bool(getattr(seg, 'visible', True)),
                    "locked": bool(getattr(seg, 'locked', False)),
                    "category": str(getattr(seg, 'category', 'General')),
                    "note": str(getattr(seg, 'note', '')),
                    "algorithm_type": str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL'),
                    "provenance": dict(getattr(seg, 'provenance', {}) or {}),
                })
        except Exception:
            segments = []
        payload = {
            "format": "medview_seg_session_v1",
            "active_label": int(getattr(self.seg_model, 'active_label', 1)),
            "segments": segments,
            "geometry": self._geometry_manifest_dict(),
        }

        def work(progress=None):
            if progress: progress(10, 100, "Saving segmentation session...")
            # Store metadata as plain unicode arrays (no pickle required).
            np.savez_compressed(
                path,
                labels=labels.astype(np.uint16),
                meta_json=np.array(json.dumps(payload, ensure_ascii=False)),
                format=np.array("medview_seg_session_v1"),
            )
            if progress: progress(100, 100, "Done")
            return {"path": path, "labels": labels}

        def _done(r):
            sidecar = self._write_export_sidecar(r['path'], kind='segmentation_session')
            labels_list = [int(v) for v in np.unique(r['labels']) if int(v) != 0]
            msg = f"Segmentation session saved:\n{r['path']}\n\nLabels present: {labels_list}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Session saved: {r['path']}")
            notifications.information(self, "Session saved", msg)

        self._run_io_with_progress(
            "Save Segmentation Session", "Saving segmentation session...", work,
            on_done=_done,
            on_error=lambda msg: notifications.warning(self, "Save failed", str(msg)),
            max_value=100,
        )

    def _load_segmentation_session(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Segmentation Session", "", "MedView Seg Session (*.seg.npz *.npz);;All Files (*)")
        if not path:
            return

        def work(progress=None):
            if progress: progress(10, 100, "Loading segmentation session...")
            # Pickle-free loading only. Legacy object-array sessions are unsafe to unpickle.
            try:
                data = np.load(str(path), allow_pickle=False)
            except ValueError as e:
                raise ValueError(
                    "This segmentation session file uses legacy pickle/object arrays and cannot be loaded safely. "
                    "Open it with the previous MedView version and re-save it (new sessions are pickle-free)."
                ) from e
            try:
                labels = None
                if 'labels' in data:
                    labels = np.asarray(data['labels'])
                elif 'mask' in data:
                    labels = np.asarray(data['mask'])
                meta = {}
                if 'meta_json' in data:
                    raw = data['meta_json']
                    try:
                        # handle 0-d unicode array, 0-d bytes, or 1-element object/str array
                        if getattr(raw, 'shape', None) == ():
                            raw_val = raw.item()
                        elif hasattr(raw, '__len__') and len(raw) > 0:
                            raw_val = raw[0]
                        else:
                            raw_val = raw
                        if isinstance(raw_val, bytes):
                            raw_val = raw_val.decode('utf-8', errors='replace')
                        meta = json.loads(str(raw_val))
                    except Exception:
                        meta = {}
                return {"labels": labels, "meta": meta, "path": str(path)}
            finally:
                try:
                    data.close()
                except Exception:
                    pass

        def done(result):
            try:
                labels = result.get('labels')
                if labels is None:
                    raise ValueError("No 'labels' array found in session file.")
                labels = np.asarray(labels)
                if labels.ndim != 3:
                    raise ValueError(f"Expected 3D labels, got shape {labels.shape}")
                if self.volume is not None and labels.shape != self.volume.shape:
                    raise ValueError(f"Session mask shape {labels.shape} does not match volume shape {self.volume.shape}")
                existing = int((self.mask > 0).sum()) if self.mask is not None else 0
                msg = "Load segmentation session and replace current mask?"
                if existing > 0:
                    msg = f"Current mask has {existing} labeled voxels. Replace it with the session?"
                res = notifications.question(self, "Load session", msg, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if res != QMessageBox.StandardButton.Yes:
                    return
                self._push_history(full=True)
                labels_arr = np.clip(np.rint(np.asarray(labels)), 0, 65535).astype(np.uint16)
                meta = result.get('meta') or {}
                unique_nonzero = [int(v) for v in np.unique(labels_arr) if int(v) != 0]
                if self.seg_model is not None:
                    # restore segments if available
                    seg_defs = meta.get('segments') if isinstance(meta, dict) else None
                    self.seg_model.labels[:] = labels_arr.astype(self.seg_model.labels.dtype)
                    if isinstance(seg_defs, list) and seg_defs:
                        try:
                            from ..segmentation_model import SegmentDef
                            new_segments = {}
                            for s in seg_defs:
                                try:
                                    lbl = int(s.get('label', 0))
                                except Exception:
                                    continue
                                if lbl <= 0:
                                    continue
                                new_segments[lbl] = SegmentDef(
                                    label=lbl,
                                    name=str(s.get('name') or f'Segment {lbl}'),
                                    color=str(s.get('color') or '#3DDC97'),
                                    opacity=float(s.get('opacity', 0.35)),
                                    visible=bool(s.get('visible', True)),
                                    locked=bool(s.get('locked', False)),
                                    category=str(s.get('category', 'General')),
                                    note=str(s.get('note', '')),
                                    algorithm_type=str(s.get('algorithm_type') or 'MANUAL'),
                                    provenance=dict(s.get('provenance') or {}),
                                )
                            if new_segments:
                                self.seg_model.segments = new_segments
                        except Exception:
                            pass
                    # ensure all labels have segment defs
                    for vi in unique_nonzero:
                        if vi not in self.seg_model.segments:
                            from ..segmentation_model import SegmentDef
                            palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                                       '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                            self.seg_model.segments[vi] = SegmentDef(label=vi, name=f"Segment {vi}", color=palette[(vi-1)%len(palette)])
                    # active label
                    try:
                        active = int(meta.get('active_label', unique_nonzero[0] if unique_nonzero else 1))
                    except Exception:
                        active = unique_nonzero[0] if unique_nonzero else 1
                    if active not in self.seg_model.segments and unique_nonzero:
                        active = unique_nonzero[0]
                    self.seg_model.active_label = active
                    if self.seg_model.segments and self.seg_model.active_label not in self.seg_model.segments:
                        self.seg_model.active_label = sorted(self.seg_model.segments.keys())[0]
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                    except Exception:
                        pass
                    # active mask for editing
                    self.mask = self.seg_model.active_mask().astype(np.uint8)
                else:
                    # No segmentation model: fall back to binary mask.
                    self.mask = (labels_arr > 0).astype(np.uint8)
                self._refresh_all()
                self._update_stats()
                self.maskChanged.emit(self.mask)
                self.status.setText(f"Session loaded: {path} (labels={unique_nonzero})")

                # Geometry/orientation warning for session load.
                warn_lines = []
                try:
                    saved_geom = meta.get('geometry') if isinstance(meta, dict) else None
                    cur_geom = self._geometry_manifest_dict() or {}
                    if isinstance(saved_geom, dict) and cur_geom:
                        def _vclose(a, b, tol=1e-2):
                            try:
                                return len(a) == len(b) and all(abs(float(x)-float(y)) <= tol for x, y in zip(a, b, strict=True))
                            except Exception:
                                return False
                        for key, tol, label in [
                            ('spacing_zyx_mm', 1e-2, 'Spacing (zyx mm)'),
                            ('origin_xyz_mm', 1.0, 'Origin (xyz mm)'),
                            ('direction_cosines', 1e-3, 'Direction cosines'),
                        ]:
                            sv = saved_geom.get(key)
                            cv = cur_geom.get(key)
                            if sv and cv and not _vclose(sv, cv, tol=tol):
                                warn_lines.append(f"{label} differs from current volume (session {sv} vs volume {cv}).")
                        s_uid = str(saved_geom.get('series_instance_uid') or '')
                        c_uid = str(cur_geom.get('series_instance_uid') or '')
                        if s_uid and c_uid and s_uid != c_uid:
                            warn_lines.append("SeriesInstanceUID differs from current volume. Session may belong to a different series.")
                    elif saved_geom is None:
                        warn_lines.append("Session has no geometry metadata; alignment could not be verified.")
                except Exception:
                    pass

                msg = f"Segmentation session loaded:\n{path}\n\nLabels: {unique_nonzero}"
                if warn_lines:
                    msg += "\n\nGeometry/orientation warnings:\n" + "\n".join(f"- {w}" for w in warn_lines)
                notifications.information(self, "Session loaded", msg)
            except Exception as e:
                notifications.warning(self, "Load failed", str(e))

        self._run_io_with_progress(
            "Load Segmentation Session", "Loading segmentation session...", work,
            on_done=done,
            on_error=lambda msg: notifications.warning(self, "Load failed", str(msg)),
            max_value=100,
        )

    def _import_mask_file(self):
        logging.getLogger("medview.segmentation").info("Mask import requested")
        path, _ = QFileDialog.getOpenFileName(self, "Import Mask", "", "Mask files (*.nii.gz *.nii *.nrrd *.npz *.npy *.dcm *.seg.dcm);;NIfTI (*.nii.gz *.nii);;NRRD (*.nrrd);;NumPy (*.npy *.npz);;DICOM SEG (*.dcm);;All Files (*)")
        if not path:
            return
        p = Path(path)
        name = p.name.lower()

        def work(progress=None):
            if progress: progress(10, 100, f"Reading mask file: {p.name}...")
            mask = None
            meta = {}
            if name.endswith('.nii') or name.endswith('.nii.gz'):
                from ..segmentation.io.nifti_io import import_labelmap_nifti
                if progress: progress(30, 100, "Loading NIfTI mask...")
                mask, meta = import_labelmap_nifti(p)
            elif name.endswith('.nrrd'):
                from ..segmentation.io.nrrd_io import load_nrrd
                if progress: progress(30, 100, "Loading NRRD mask...")
                mask, meta = load_nrrd(p)
            elif name.endswith('.npy'):
                if progress: progress(30, 100, "Loading NumPy mask...")
                mask = np.load(str(p))
            elif name.endswith('.npz'):
                if progress: progress(30, 100, "Loading NPZ mask...")
                try:
                    data = np.load(str(p), allow_pickle=False)
                except ValueError as e:
                    # NPZ may contain object arrays (pickle). Do not unpickle untrusted files.
                    raise ValueError(
                        "This NPZ file requires pickle/object-array loading, which is blocked for safety. "
                        "Re-export as a numeric .npy/.nii/.nrrd mask, or use a trusted MedView session (.seg.npz) loader."
                    ) from e
                try:
                    for key in ('labels', 'mask', 'volume', 'segmentation'):
                        if key in data:
                            mask = data[key]
                            break
                    if mask is None and getattr(data, 'files', None):
                        mask = data[data.files[0]]
                finally:
                    try:
                        data.close()
                    except Exception:
                        pass
            elif name.endswith('.dcm'):
                if progress: progress(30, 100, "Loading DICOM SEG...")
                from ..segmentation.io.dicom_seg import import_dicom_seg, map_dicom_seg_to_volume
                res = import_dicom_seg(p)
                arr = np.asarray(res.get('pixel_array'))
                meta = res.get('meta', {}) if isinstance(res, dict) else {}
                mapping_report = None
                # Try to map to current volume geometry when available.
                try:
                    vol_shape = tuple(int(x) for x in (self.volume.shape if self.volume is not None else ()))
                    vol_images = list(getattr(self, '_volume_images', []) or [])
                    if len(vol_shape) == 3 and vol_images:
                        if progress: progress(55, 100, "Mapping DICOM SEG frames to volume...")
                        mapped = map_dicom_seg_to_volume(res, vol_images, vol_shape)  # type: ignore[arg-type]
                        mapping_report = mapped.get('report')
                        mapped_labels = mapped.get('labels')
                        # Only use mapped labels when mapping actually succeeded (prevents silent empty-mask import).
                        if mapped_labels is not None and isinstance(mapping_report, dict) and bool(mapping_report.get('mapped')):
                            arr = np.asarray(mapped_labels)
                        else:
                            # fall back to raw handling below; mapping_report (if any) is still shown to the user
                            pass
                    elif len(vol_shape) == 3 and (not vol_images):
                        # No source image list; try direct shape mapping
                        if progress: progress(55, 100, "Mapping DICOM SEG (no source image list; using shape heuristics)...")
                        mapped = map_dicom_seg_to_volume(res, [], vol_shape)  # type: ignore[arg-type]
                        mapping_report = mapped.get('report')
                        mapped_labels = mapped.get('labels')
                        if mapped_labels is not None and isinstance(mapping_report, dict) and bool(mapping_report.get('mapped')):
                            arr = np.asarray(mapped_labels)
                except Exception as _map_e:
                    mapping_report = {"mapped": False, "mapping_mode": "error", "warnings": [f"Mapping error: {_map_e}"], "frames_total": 0, "frames_mapped": 0, "frames_unmapped": 0, "segments": []}

                # Fallback raw-shape handling if mapping didn't produce a 3D volume.
                if arr.ndim == 4:
                    # (frames, rows, cols, segments) -> collapse to labelmap
                    if arr.shape[-1] <= 32:
                        # assume last axis is segments
                        lbl = np.zeros(arr.shape[:3], dtype=np.uint16)
                        for si in range(arr.shape[-1]):
                            lbl[arr[..., si] > 0] = si + 1
                        arr = lbl
                    elif arr.shape[0] <= 32:
                        lbl = np.zeros(arr.shape[1:], dtype=np.uint16)
                        for si in range(arr.shape[0]):
                            lbl[arr[si] > 0] = si + 1
                        arr = lbl
                if arr.ndim == 2:
                    arr = arr[np.newaxis, ...]
                mask = arr
                # attach mapping report to meta for the done() handler
                if mapping_report is not None:
                    meta = dict(meta)
                    meta['mapping_report'] = mapping_report
            else:
                raise ValueError("Unsupported mask format")
            if mask is None:
                raise ValueError("No mask data found in file.")
            mask = np.asarray(mask)
            if progress: progress(80, 100, "Validating mask...")
            if mask.ndim != 3:
                raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
            # Return as compact uint16/uint8-compatible array copy
            return {"mask": np.asarray(mask), "meta": meta, "path": str(p)}

        def done(result):
            try:
                mask = np.asarray(result.get("mask"))
                if mask.ndim != 3:
                    raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
                if self.volume is not None and mask.shape != self.volume.shape:
                    raise ValueError(f"Mask shape {mask.shape} does not match volume shape {self.volume.shape}")
                existing = int((self.mask > 0).sum()) if self.mask is not None else 0
                meta = result.get('meta', {}) if isinstance(result, dict) else {}
                geom_warnings = []
                try:
                    geom_warnings = self._mask_import_geometry_warnings(meta, mask_shape=tuple(mask.shape), source_name=str(result.get('path') or ''))
                except Exception:
                    geom_warnings = []

                msg = "Import mask and replace current mask?"
                if existing > 0:
                    msg = f"Current mask has {existing} labeled voxels. Replace it with imported mask?"
                if geom_warnings:
                    preview_warn = "\n".join(f"- {w}" for w in geom_warnings[:8])
                    if len(geom_warnings) > 8:
                        preview_warn += f"\n- ... ({len(geom_warnings)-8} more)"
                    msg += "\n\nGeometry/orientation warnings:\n" + preview_warn
                res = notifications.question(self, "Import mask", msg, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if res != QMessageBox.StandardButton.Yes:
                    return
                self._push_history(full=True)
                # Preserve multi-label masks (do not collapse to binary).
                mask_arr = np.asarray(mask)
                if mask_arr.dtype == np.bool_:
                    labels_full = mask_arr.astype(np.uint16)
                else:
                    labels_full = np.clip(np.rint(mask_arr), 0, 65535).astype(np.uint16)
                unique_nonzero = [int(v) for v in np.unique(labels_full) if int(v) != 0]
                try:
                    if self.seg_model is not None and len(unique_nonzero) > 1:
                        # Multi-label import: load full labelmap into model
                        self.seg_model.labels[:] = labels_full.astype(self.seg_model.labels.dtype)
                        for vi in unique_nonzero:
                            if vi not in self.seg_model.segments:
                                from ..segmentation_model import SegmentDef
                                palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                                           '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                                color = palette[(vi - 1) % len(palette)]
                                self.seg_model.segments[vi] = SegmentDef(label=vi, name=f"Segment {vi}", color=color)
                        self.seg_model.active_label = unique_nonzero[0]
                        try:
                            self._sync_segment_combo()
                            self._sync_segment_style_fields()
                        except Exception:
                            pass
                        # Set self.mask to active segment mask for editing
                        self.mask = self.seg_model.active_mask().astype(np.uint8)
                    elif self.seg_model is not None and len(unique_nonzero) == 1:
                        val = unique_nonzero[0]
                        # Preserve original label id in model so non-1 labels survive round-trip.
                        if val not in self.seg_model.segments:
                            from ..segmentation_model import SegmentDef
                            palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                                       '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                            color = palette[(max(1, val) - 1) % len(palette)]
                            self.seg_model.segments[val] = SegmentDef(label=val, name=f"Segment {val}", color=color)
                        if val != 1:
                            self.seg_model.active_label = val
                            try:
                                self._sync_segment_combo()
                                self._sync_segment_style_fields()
                            except Exception:
                                pass
                        # Load full labelmap into model then expose active mask for editing.
                        self.seg_model.labels[:] = labels_full.astype(self.seg_model.labels.dtype)
                        self.mask = self.seg_model.active_mask().astype(np.uint8)
                    else:
                        # Empty mask (or no model): clear labels for replace semantics.
                        self.mask = (labels_full > 0).astype(np.uint8)
                        if self.seg_model is not None:
                            try:
                                self.seg_model.labels[:] = 0
                            except Exception:
                                pass
                        self._sync_mask_to_model()
                except Exception:
                    try:
                        self._sync_mask_to_model()
                    except Exception:
                        pass
                self._refresh_all()
                self._update_stats()
                self.maskChanged.emit(self.mask)
                # DICOM SEG import: carry segment names and algorithm provenance
                # (MANUAL/SEMIAUTOMATIC/AUTOMATIC) from the SEG's SegmentSequence
                # over to the imported segments so re-export preserves them.
                try:
                    self._apply_imported_seg_metadata(meta)
                except Exception:
                    pass
                # Report from full model labels when available (multi-label safe).
                report_labels = None
                try:
                    if self.seg_model is not None:
                        report_labels = np.asarray(self.seg_model.labels)
                except Exception:
                    report_labels = None
                if report_labels is None:
                    report_labels = np.asarray(self.mask)
                nvox = int((report_labels > 0).sum())
                labels = [int(v) for v in np.unique(report_labels) if int(v) != 0]
                self.status.setText(f"Imported mask: {path} ({nvox} voxels, labels={labels})")

                # Build import report (includes DICOM SEG mapping report when present).
                report_lines = [
                    f"Imported mask: {path}",
                    f"Voxels: {nvox}",
                    f"Labels: {labels}",
                    f"Shape: {tuple(mask.shape)}",
                ]
                mapping_report = meta.get('mapping_report') if isinstance(meta, dict) else None
                if isinstance(mapping_report, dict):
                    report_lines += [
                        "",
                        "DICOM SEG mapping report:",
                        f"  mapped: {mapping_report.get('mapped')}",
                        f"  mapping_mode: {mapping_report.get('mapping_mode')}",
                        f"  frames_total: {mapping_report.get('frames_total')}",
                        f"  frames_mapped: {mapping_report.get('frames_mapped')}",
                        f"  frames_unmapped: {mapping_report.get('frames_unmapped')}",
                        f"  sop_matches: {mapping_report.get('sop_matches')}",
                        f"  position_matches: {mapping_report.get('position_matches')}",
                    ]
                    segs = mapping_report.get('segments') or []
                    if segs:
                        report_lines.append("  segments:")
                        for s in segs[:30]:
                            if isinstance(s, dict):
                                report_lines.append(f"    - [{s.get('segment_number')}] {s.get('segment_label')}")
                    unmapped = mapping_report.get('unmapped_frame_indices') or []
                    if unmapped:
                        report_lines.append(f"  unmapped_frame_indices(sample): {list(unmapped)[:20]}")
                    for w in (mapping_report.get('warnings') or []):
                        report_lines.append(f"  warning: {w}")
                if geom_warnings:
                    report_lines += ["", "Geometry/orientation warnings:"]
                    for w in geom_warnings:
                        report_lines.append(f"  - {w}")

                box = QMessageBox(self)
                box.setWindowTitle("Import complete")
                box.setIcon(QMessageBox.Icon.Information)
                box.setText(f"Imported mask:\n{path}\n\nVoxels: {nvox}\nLabels: {labels}")
                if geom_warnings or isinstance(mapping_report, dict):
                    box.setInformativeText(
                        ("Geometry/orientation warnings were detected. See details." if geom_warnings else "DICOM SEG mapping report available in details.")
                    )
                    box.setDetailedText("\n".join(report_lines))
                notifications.attach_copy_button(box)
                box.exec()
            except Exception as e:
                notifications.warning(self, "Import failed", str(e))

        self._run_io_with_progress(
            "Import Mask", f"Importing mask: {p.name}...", work,
            on_done=done,
            on_error=lambda msg: notifications.warning(self, "Import failed", str(msg)),
            max_value=100,
        )

    def _geometry_manifest_dict(self) -> dict:
        # Reuse AI export manifest shape for consistency.
        try:
            from ..ai.volume_export import build_geometry_manifest
            vol = self.volume if self.volume is not None else np.zeros((1,1,1), dtype=np.uint8)
            return build_geometry_manifest(list(self.images or []), vol, getattr(self, 'geometry', None))
        except Exception:
            return {}

    def _write_export_sidecar(self, export_path: str, *, kind: str, extra: dict | None = None) -> str | None:
        try:
            from datetime import datetime
            p = Path(export_path)
            labels = None
            if self.seg_model is not None:
                try:
                    labels = np.asarray(self.seg_model.labels)
                except Exception:
                    labels = None
            if labels is None and self.mask is not None:
                labels = np.where(np.asarray(self.mask) > 0, 1, 0).astype(np.uint8)
            per_label = []
            total = 0
            if labels is not None:
                try:
                    unique, counts = np.unique(labels, return_counts=True)
                    for v, c in zip(unique.tolist(), counts.tolist(), strict=True):
                        vi = int(v); ci = int(c)
                        if vi == 0:
                            continue
                        total += ci
                        seg = self.seg_model.segments.get(vi) if (self.seg_model is not None and hasattr(self.seg_model, 'segments')) else None
                        entry = {
                            "label": vi,
                            "name": getattr(seg, 'name', f'Segment {vi}') if seg is not None else f'Segment {vi}',
                            "color": getattr(seg, 'color', None) if seg is not None else None,
                            "visible": bool(getattr(seg, 'visible', True)) if seg is not None else True,
                            "locked": bool(getattr(seg, 'locked', False)) if seg is not None else False,
                            "voxel_count": ci,
                        }
                        per_label.append(entry)
                except Exception:
                    pass
            geom = {}
            try:
                geom = self._geometry_manifest_dict() or {}
            except Exception:
                geom = {}
            summary = {
                "medview_export_summary": {"version": 1, "kind": str(kind), "exported_at": datetime.now().isoformat(timespec='seconds')},
                "export_path": str(p),
                "source": {
                    "study_uid": str(getattr(self.images[0], 'study_instance_uid', '') if self.images else ''),
                    "series_uid": str(getattr(self.images[0], 'series_instance_uid', '') if self.images else ''),
                    "modality": str(getattr(self.images[0], 'modality', '') if self.images else ''),
                    "num_source_images": len(self.images or []),
                },
                "volume_shape_zyx": [int(x) for x in np.asarray(self.volume).shape] if self.volume is not None else None,
                "geometry": geom,
                "labels_total_voxels": int(total),
                "labels": per_label,
            }
            if extra:
                summary.update(extra)
            sidecar = Path(str(p) + '.summary.json')
            sidecar.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
            return str(sidecar)
        except Exception:
            return None

    def _mask_import_geometry_warnings(self, meta: dict | None, mask_shape=None, source_name: str = "") -> list[str]:
        warnings: list[str] = []
        meta = dict(meta or {})
        # Shape is checked separately as a hard error; we warn about orientation/spacing.
        if self.volume is None:
            warnings.append("No reference volume is loaded; cannot verify imported mask geometry/orientation.")
            return warnings

        # DICOM SEG mapping report warnings are surfaced separately, but include summary here too.
        mapping_report = meta.get('mapping_report') if isinstance(meta.get('mapping_report'), dict) else None
        if mapping_report is not None:
            if not mapping_report.get('mapped', False):
                warnings.append("DICOM SEG frame mapping did not confidently map frames to the current volume. Verify alignment before use.")
            for w in (mapping_report.get('warnings') or []):
                sw = str(w).strip()
                if sw:
                    warnings.append(f"DICOM SEG: {sw}")
            mode = str(mapping_report.get('mapping_mode') or 'none')
            if mode and mode != 'none':
                warnings.append(f"DICOM SEG mapping mode: {mode} (mapped {mapping_report.get('frames_mapped', 0)}/{mapping_report.get('frames_total', 0)} frames).")
            return warnings

        fmt = str(meta.get('format') or '').lower()
        # For NIfTI/NRRD, compare spacing/direction/origin when present.
        ref_geom = {}
        try:
            ref_geom = self._geometry_manifest_dict() or {}
        except Exception:
            ref_geom = {}

        def _vec_close(a, b, tol=1e-3):
            try:
                if a is None or b is None or len(a) != len(b):
                    return False
                return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True))
            except Exception:
                return False

        # Spacing
        imp_sp_zyx = meta.get('spacing_zyx_mm') or meta.get('spacing_zyx')
        ref_sp_zyx = ref_geom.get('spacing_zyx_mm') or ref_geom.get('spacing_zyx')
        if imp_sp_zyx and ref_sp_zyx:
            try:
                if not _vec_close(imp_sp_zyx, ref_sp_zyx, tol=1e-2):
                    warnings.append(f"Spacing differs (mask zyx mm {imp_sp_zyx} vs volume {ref_sp_zyx}). Mask was not resampled.")
            except Exception:
                pass
        elif fmt in ('nifti', 'nrrd'):
            warnings.append("Imported mask spacing metadata was unavailable; spacing/orientation could not be fully verified.")

        # Direction/orientation
        imp_dir = meta.get('direction')
        ref_dir = ref_geom.get('direction_cosines')
        if imp_dir and ref_dir:
            try:
                # imp_dir (SimpleITK GetDirection) is an ITK row-major matrix
                # whose columns are the image-axis directions; the manifest's
                # direction_cosines lists the three axis directions as rows
                # ([row_dir, col_dir, slice_dir]). Convert the ITK matrix to
                # the manifest layout (transpose) before comparing, otherwise
                # oblique/coronal/sagittal volumes always "differ".
                if len(imp_dir) == 9 and len(ref_dir) == 9:
                    itk = [float(x) for x in imp_dir]
                    imp_rows = [itk[0], itk[3], itk[6], itk[1], itk[4], itk[7], itk[2], itk[5], itk[8]]
                else:
                    imp_rows = imp_dir
                if not _vec_close(imp_rows, ref_dir, tol=1e-3):
                    warnings.append("Orientation/direction cosines differ from the loaded volume. Mask was not resampled/reoriented.")
            except Exception:
                pass
        elif fmt in ('nifti', 'nrrd'):
            # If NIfTI loaded via nibabel only, direction may be missing but affine exists.
            if meta.get('affine') is not None:
                warnings.append("NIfTI affine was found but not validated against the loaded DICOM orientation. Verify alignment before use.")
            else:
                warnings.append("Orientation metadata was unavailable; mask is assumed to match the loaded volume voxel order.")

        # Origin
        imp_org = meta.get('origin_xyz_mm') or meta.get('origin_xyz')
        ref_org = ref_geom.get('origin_xyz_mm')
        if imp_org and ref_org:
            try:
                if not _vec_close(imp_org, ref_org, tol=1.0):
                    warnings.append(f"Origin differs (mask {imp_org} vs volume {ref_org}). This may indicate a different volume/space.")
            except Exception:
                pass

        # Generic note for formats without strong geometry
        if fmt in ('numpy', '') and not imp_sp_zyx and not imp_dir:
            warnings.append("Imported mask has no geometry metadata (NumPy/raw). It is assumed to match the loaded volume voxel order (z,y,x).")

        # If nothing specific but still an external mask, give a soft note.
        if not warnings and fmt in ('nifti', 'nrrd'):
            warnings.append("Geometry metadata appears consistent, but mask was imported by voxel order (no resampling). Verify alignment.")
        return warnings

    def _smooth_mask(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        self._push_history()
        try:
            from scipy import ndimage as _ndi
            m = self.mask.astype(np.float32)
            m = _ndi.gaussian_filter(m, sigma=1.0)
            self.mask = (m > 0.5).astype(np.uint8)
            self._mark_segment_tool('Smooth mask', family='AdaptiveFiltering')
            self.status.setText("Mask smoothed.")
        except Exception as e:
            self.status.setText(f"Smooth failed: {e}")
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _propagate_slices_n(self):
        # Propagate the current axial slice's active-label mask to N slices above/below (with preview/confirmation).
        if self.volume is None:
            notifications.information(self, "No volume", "Load a volume first.")
            return
        if self.mask is None:
            notifications.information(self, "No mask", "No mask to propagate.")
            return
        n = int(self.propagate_n_spin.value()) if hasattr(self, 'propagate_n_spin') else 1
        z = int(self.axial.slider.value()) if hasattr(self, 'axial') else 0
        zdim = int(self.volume.shape[0])
        if z < 0 or z >= zdim:
            return
        # Source slice: use active label when available, else any nonzero.
        active_label = 1
        if self.seg_model is not None:
            try:
                active_label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            except Exception:
                active_label = 1
        # Prefer the full labels volume as source of truth.
        source_labels = None
        try:
            if self.seg_model is not None:
                full = self.seg_model.labels
                if full is not None and full.shape == self.volume.shape:
                    source_labels = np.asarray(full)
        except Exception:
            source_labels = None
        if source_labels is None:
            source_labels = np.where(np.asarray(self.mask) > 0, active_label, 0).astype(np.int32)

        src2d = (source_labels[z] == active_label)
        src_count = int(src2d.sum())
        if src_count <= 0:
            notifications.information(self, "Nothing to propagate", f"Current axial slice (z={z}) has no voxels for active label {active_label}.")
            return

        targets = [i for i in range(max(0, z - n), min(zdim, z + n + 1)) if i != z]
        if not targets:
            notifications.information(self, "No target slices", "No slices in range to propagate to.")
            return

        protect = bool(getattr(self, 'chk_protect_other_labels', None) is not None and self.chk_protect_other_labels.isChecked())
        # Preview summary.
        will_fill = 0
        will_overwrite_other = 0
        will_keep = 0
        already_same = 0
        per_slice = []
        for zi in targets:
            tgt = source_labels[zi]
            can_fill = src2d & (tgt == 0)
            same = src2d & (tgt == active_label)
            other = src2d & (tgt != 0) & (tgt != active_label)
            if protect:
                write = can_fill
                blocked = other
            else:
                write = src2d & (tgt != active_label)
                blocked = np.zeros_like(src2d, dtype=bool)
            will_fill += int(write.sum())
            will_overwrite_other += int((other & (~blocked)).sum())
            will_keep += int(blocked.sum())
            already_same += int(same.sum())
            per_slice.append((zi, int(write.sum()), int(blocked.sum())))

        # Build compact preview text.
        changed_slices = [(zi, w, b) for (zi, w, b) in per_slice if w > 0 or b > 0]
        lines = [
            f"Source: axial slice z={z} (label {active_label}, {src_count} voxels)",
            f"Range: z={max(0, z-n)}..{min(zdim-1, z+n)} (N={n}, {len(targets)} target slices)",
            f"Protect other labels: {'ON' if protect else 'OFF'}",
            "",
            f"Voxels to write: {will_fill}",
            f"Voxels already same label: {already_same}",
            f"Voxels blocked (other labels protected): {will_keep}",
            f"Voxels overwriting other labels: {will_overwrite_other}",
            "",
            "Per-slice (changed only):",
        ]
        # show up to 20 slices
        shown = 0
        for zi, w, b in changed_slices:
            if shown >= 20:
                lines.append(f"  ... ({len(changed_slices)-shown} more slices)")
                break
            note = f"z={zi}: write {w}"
            if b:
                note += f", blocked {b}"
            lines.append("  " + note)
            shown += 1
        if not changed_slices:
            lines.append("  (no changes needed)")
        lines.append("")
        lines.append("Apply propagation?")

        msg = QMessageBox(self)
        msg.setWindowTitle("Propagate preview")
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setText(f"Propagate label {active_label} from z={z} to {len(targets)} slices?")
        msg.setDetailedText("\n".join(lines))
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        # also put summary in informative text (short)
        msg.setInformativeText(
            f"Will write {will_fill} voxels across {len([x for x in changed_slices if x[1]>0])} slices. "
            f"Blocked by protection: {will_keep}. Overwrites other labels: {will_overwrite_other}."
        )
        notifications.attach_copy_button(msg)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            self.status.setText("Propagation cancelled.")
            return
        if will_fill <= 0:
            self.status.setText("Propagation: nothing to write (all target voxels already set or protected).")
            return

        self._push_history(full=True)
        try:
            # Work on full label volume when available.
            if self.seg_model is not None:
                labels = np.asarray(self.seg_model.labels).copy()
                if labels.shape != self.volume.shape:
                    raise ValueError("Segmentation model labels shape mismatch.")
            else:
                labels = np.where(np.asarray(self.mask) > 0, active_label, 0).astype(np.int32)

            written = 0
            for zi in targets:
                tgt = labels[zi]
                if protect:
                    write_mask = src2d & (tgt == 0)
                else:
                    write_mask = src2d & (tgt != active_label)
                if np.any(write_mask):
                    slice_copy = tgt.copy()
                    slice_copy[write_mask] = active_label
                    labels[zi] = slice_copy
                    written += int(write_mask.sum())

            # Commit back.
            if self.seg_model is not None:
                self.seg_model.set_labels(labels)
                self._mask_from_model_labels(active_label=active_label)
            else:
                self.mask = (labels == active_label).astype(np.uint8)
            self._update_stats(); self._refresh_all(); self._sync_segment_table()
            try:
                self.maskChanged.emit(self.mask)
            except Exception:
                pass
            self._mark_segment_tool('Slice propagation', family='MorphologicalOperations',
                                    parameters={'from_z': int(z), 'n_slices': int(n), 'label': int(active_label)})
            self.status.setText(f"Propagated label {active_label} from z={z} to ±{n} slices ({written} voxels written).")
        except Exception as e:
            notifications.warning(self, "Propagation failed", str(e))

    def _interpolate_slices(self):
        # Interpolate label mask between segmented slices. Uses N as max gap size; shows preview before applying.
        if self.mask is None or not _SKIMAGE_OK:
            return
        if self.volume is None:
            return
        nmax = int(self.propagate_n_spin.value()) if hasattr(self, 'propagate_n_spin') else 9999
        active_label = 1
        if self.seg_model is not None:
            try:
                active_label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            except Exception:
                active_label = 1

        # Source labels (prefer model)
        source_labels = None
        try:
            if self.seg_model is not None:
                full = self.seg_model.labels
                if full is not None and full.shape == self.volume.shape:
                    source_labels = np.asarray(full)
        except Exception:
            source_labels = None
        if source_labels is None:
            source_labels = np.where(np.asarray(self.mask) > 0, active_label, 0).astype(np.int32)

        m = (source_labels == active_label)
        z_indices = [i for i in range(m.shape[0]) if m[i].any()]
        if len(z_indices) < 2:
            self.status.setText("Interpolation needs at least 2 segmented slices for the active label.")
            return

        # Preview: compute which gaps/slices would be filled.
        gaps = []
        total_fill_vox = 0
        protect = bool(getattr(self, 'chk_protect_other_labels', None) is not None and self.chk_protect_other_labels.isChecked())
        # dry run
        for a, b in zip(z_indices[:-1], z_indices[1:], strict=True):
            gap = b - a - 1
            if gap <= 0:
                continue
            if gap > nmax:
                gaps.append((a, b, gap, 0, 0, True))
                continue
            fill_count = 0
            blocked = 0
            for z in range(a + 1, b):
                t = (z - a) / float(b - a)
                da = m[a].astype(np.float32)
                db = m[b].astype(np.float32)
                blend = (1 - t) * da + t * db
                interp = blend > 0.5
                tgt = source_labels[z]
                if protect:
                    write = interp & (tgt == 0)
                    blocked += int((interp & (tgt != 0) & (tgt != active_label)).sum())
                else:
                    write = interp & (tgt != active_label)
                fill_count += int(write.sum())
            gaps.append((a, b, gap, fill_count, blocked, False))
            total_fill_vox += fill_count

        eligible = [g for g in gaps if not g[5] and (g[3] > 0 or g[4] > 0)]
        skipped = [g for g in gaps if g[5]]
        lines = [
            f"Active label: {active_label}",
            f"Segmented slices (label): {len(z_indices)}  (range z={z_indices[0]}..{z_indices[-1]})",
            f"Max gap (N): {nmax} slices",
            f"Protect other labels: {'ON' if protect else 'OFF'}",
            "",
            f"Eligible gaps: {len(eligible)}",
            f"Skipped gaps (>N): {len(skipped)}",
            f"Voxels to write: {total_fill_vox}",
            "",
            "Gap preview (a -> b : gap slices, voxels to write, blocked):",
        ]
        shown = 0
        for a, b, gap, fill_count, blocked, too_big in gaps:
            if shown >= 25:
                lines.append(f"  ... ({len(gaps)-shown} more gaps)")
                break
            tag = "SKIP>N" if too_big else "ok"
            lines.append(f"  z={a} -> z={b}  gap={gap}  write={fill_count}  blocked={blocked}  [{tag}]")
            shown += 1
        lines.append("")
        lines.append("Apply interpolation?")

        msg = QMessageBox(self)
        msg.setWindowTitle("Interpolate preview")
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setText(f"Interpolate label {active_label} across {len(eligible)} gap(s)?")
        msg.setDetailedText("\n".join(lines))
        msg.setInformativeText(
            f"Will write {total_fill_vox} voxels across {len(eligible)} gap(s). "
            f"Skipped {len(skipped)} gap(s) larger than N={nmax}."
        )
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        notifications.attach_copy_button(msg)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            self.status.setText("Interpolation cancelled.")
            return
        if total_fill_vox <= 0 and not any(g[3] == 0 and not g[5] for g in gaps):
            # still allow apply if it fills something; but if nothing to write, report
            pass
        if len(eligible) == 0:
            self.status.setText("Interpolation: no eligible gaps to fill.")
            return

        self._push_history(full=True)
        try:
            if self.seg_model is not None:
                labels = np.asarray(self.seg_model.labels).copy()
                if labels.shape != self.volume.shape:
                    raise ValueError("Segmentation model labels shape mismatch.")
            else:
                labels = np.where(np.asarray(self.mask) > 0, active_label, 0).astype(np.int32)

            written = 0
            for a, b, gap, _fill_count, _blocked, too_big in gaps:
                if too_big or gap <= 0:
                    continue
                for z in range(a + 1, b):
                    t = (z - a) / float(b - a)
                    da = m[a].astype(np.float32)
                    db = m[b].astype(np.float32)
                    blend = (1 - t) * da + t * db
                    interp = blend > 0.5
                    tgt = labels[z]
                    if protect:
                        write_mask = interp & (tgt == 0)
                    else:
                        write_mask = interp & (tgt != active_label)
                    if np.any(write_mask):
                        sl = tgt.copy()
                        sl[write_mask] = active_label
                        labels[z] = sl
                        written += int(write_mask.sum())

            # Commit back.
            if self.seg_model is not None:
                self.seg_model.set_labels(labels)
                self._mask_from_model_labels(active_label=active_label)
            else:
                self.mask = (labels == active_label).astype(np.uint8)
            self._update_stats(); self._refresh_all(); self._sync_segment_table()
            try:
                self.maskChanged.emit(self.mask)
            except Exception:
                pass
            self._mark_segment_tool('Slice interpolation', family='MorphologicalOperations',
                                    parameters={'label': int(active_label), 'gaps_filled': int(len(eligible))})
            self.status.setText(f"Interpolation applied for label {active_label}: {written} voxels written across {len(eligible)} gap(s) (Nmax={nmax}).")
        except Exception as e:
            self.status.setText(f"Interpolation failed: {e}")

    def _apply_watershed(self):
        if self.volume is None or self._seed is None:
            notifications.information(self, "Seed required", "Click a seed point inside the target region first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image/scipy is required for watershed.")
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
            self._mark_segment_tool('Watershed', family='ClusterAnalysis',
                                    parameters={'seed_zyx': [int(z), int(y), int(x)], 'roi_radius': int(r)})
            self.status.setText("Watershed segmentation applied (local ROI).")
        except Exception as e:
            notifications.warning(self, "Watershed failed", str(e))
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
            notifications.warning(self, "Missing dependency", "scipy is required for connected components.")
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
                    self._mark_segment_tool('Connected component (seed)', family='ClusterAnalysis')
                    self.status.setText(f"Kept connected component {lbl}/{n} at seed.")
                    self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
                    return
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            self._push_history()
            self.mask = (labeled == largest).astype(np.uint8)
            self._mark_segment_tool('Connected component (largest)', family='ClusterAnalysis')
            self.status.setText(f"Kept largest connected component ({largest}/{n}).")
        except Exception as e:
            notifications.warning(self, "Connected components failed", str(e))
            return
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_active_contour(self):
        # Slice-wise active contour (morphological_chan_vese) around seed/ROI.
        if self.volume is None:
            notifications.information(self, "No volume", "Load a volume first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image is required for active contour.")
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
            self._mark_segment_tool('Active contour', family='DeformableModels',
                                    parameters={'slice_z': int(z), 'iterations': 40})
            self.status.setText(f"Active contour applied on axial slice {z + 1}.")
        except Exception as e:
            notifications.warning(self, "Active contour failed", str(e))
            return
        self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _preview_3d(self):
        if self.mask is None or self.volume is None:
            notifications.information(self, "No mask", "Create a segmentation mask first.")
            return
        # Open a 3D slicer window with the mask overlay
        from .slicer3d_window import Slicer3DWindow
        w = Slicer3DWindow(self.images, mask_volume=self.mask, parent=self)
        try:
            w.apply_theme(getattr(self, '_theme', 'light'))
        except Exception:
            pass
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

    def _refresh_all(self, *, only_axes=None):
        """Refresh slice views.

        Performance notes (important for painting/scrolling):
        - Do NOT sync the full 3D model here. Sync is done on stroke end / explicit actions.
        - During 2D brush drag we can refresh only affected axes.
        """
        if self.volume is None:
            return
        z, y, x = self.volume.shape
        zi = min(max(0, self.axial.slider.value()), z - 1)
        yi = min(max(0, self.coronal.slider.value()), y - 1)
        xi = min(max(0, self.sagittal.slider.value()), x - 1)
        try:
            self._update_coord_label(zi, yi, xi)
        except Exception:
            pass

        axes = set(only_axes) if only_axes else {'axial', 'coronal', 'sagittal'}
        # Skip hidden views (e.g. maximized mode) to avoid wasted composition work.
        for _name, _view in (('axial', getattr(self, 'axial', None)), ('coronal', getattr(self, 'coronal', None)), ('sagittal', getattr(self, 'sagittal', None))):
            if _name in axes and _view is not None:
                try:
                    if not _view.isVisible():
                        axes.discard(_name)
                except Exception:
                    pass
        alpha = self.opacity_slider.value() / 100.0

        if 'axial' in axes:
            axial = self.volume[zi, :, :]
            axial_img = self._compose_multi(axial, zi, 'axial', alpha)
            axial_img = self._scale_image(axial_img, self._spacing_col, self._spacing_row)
            axial_cx = int(round(xi * (axial_img.width() / max(1, axial.shape[1]))))
            axial_cy = int(round(yi * (axial_img.height() / max(1, axial.shape[0]))))
            self.axial.set_image(axial_img, axial_cx, axial_cy, f"Axial slice {zi+1}/{z}")
        else:
            # Still update crosshair/info cheaply when only other axes changed.
            try:
                self.axial.info_label.setText(f"Axial slice {zi+1}/{z}")
            except Exception:
                pass

        zi_display = (z - 1 - zi)
        if 'coronal' in axes:
            coronal = self.volume[::-1, yi, :]
            coronal_img = self._compose_multi(coronal, yi, 'coronal', alpha)
            coronal_img = self._scale_image(coronal_img, self._spacing_col, self._slice_spacing)
            cor_cx = int(round(xi * (coronal_img.width() / max(1, coronal.shape[1]))))
            cor_cy = int(round(zi_display * (coronal_img.height() / max(1, coronal.shape[0]))))
            self.coronal.set_image(coronal_img, cor_cx, cor_cy, f"Coronal row {yi+1}/{y}")
        if 'sagittal' in axes:
            sagittal = self.volume[::-1, :, xi]
            sagittal_img = self._compose_multi(sagittal, xi, 'sagittal', alpha)
            sagittal_img = self._scale_image(sagittal_img, self._spacing_row, self._slice_spacing)
            sag_cx = int(round(yi * (sagittal_img.width() / max(1, sagittal.shape[1]))))
            sag_cy = int(round(zi_display * (sagittal_img.height() / max(1, sagittal.shape[0]))))
            self.sagittal.set_image(sagittal_img, sag_cx, sag_cy, f"Sagittal col {xi+1}/{x}")

    def _overlay_mode(self) -> str:
        try:
            if hasattr(self, 'overlay_mode_combo') and self.overlay_mode_combo is not None:
                return str(self.overlay_mode_combo.currentText() or 'Fill + Contour')
        except Exception:
            pass
        return 'Fill + Contour'

    def _mask_contour(self, mask2d: np.ndarray) -> np.ndarray:
        # Return a boolean contour mask for a 2D binary mask.
        m = np.asarray(mask2d) > 0
        if not np.any(m):
            return m
        # Fast 4-neighborhood edge: pixel is on edge if in mask and any neighbor is outside.
        p = np.pad(m, 1, mode='constant', constant_values=False)
        center = p[1:-1, 1:-1]
        eroded = center & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        edge = center & (~eroded)
        return edge

    def _compose_multi(self, base_slice: np.ndarray, index: int, axis: str, alpha: float) -> QImage:
        # Compose base image and all visible segment masks for the given slice.
        gray = _normalize_to_u8(base_slice, self._wc, self._ww)
        if bool(getattr(self, '_invert', False)):
            gray = (255 - gray).astype(np.uint8)
        h, w = gray.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = gray; rgba[..., 1] = gray; rgba[..., 2] = gray; rgba[..., 3] = 255
        if alpha <= 0:
            qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
            return qimg.copy()

        mode = self._overlay_mode()
        show_fill = mode in ("Fill + Contour", "Fill only")
        show_contour = mode in ("Fill + Contour", "Contour only")

        def _slice_for_label(label_mask: np.ndarray):
            if axis == 'axial':
                return label_mask[index, :, :]
            if axis == 'coronal':
                return label_mask[::-1, index, :]
            return label_mask[::-1, :, index]

        def _blend(mask2d: np.ndarray, color_rgb: tuple[int, int, int], a: float):
            m = mask2d
            if not m.any():
                return
            a = max(0.0, min(1.0, float(a)))
            or_, og, ob = [int(x) for x in color_rgb]
            # In-place blend only on masked pixels (avoids full-slice temporaries).
            rgba[..., 0][m] = (rgba[..., 0][m] * (1.0 - a) + or_ * a).astype(np.uint8)
            rgba[..., 1][m] = (rgba[..., 1][m] * (1.0 - a) + og * a).astype(np.uint8)
            rgba[..., 2][m] = (rgba[..., 2][m] * (1.0 - a) + ob * a).astype(np.uint8)

        # Prefer model (multi-label). Fallback to active mask.
        if self.seg_model is not None:
            labels = self.seg_model.labels
            active_label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            # Use live active mask for the active label during painting/scrolling to avoid
            # expensive full-volume model sync on every refresh.
            active_sl = None
            if self.mask is not None:
                try:
                    active_sl = _slice_for_label(self.mask)
                except Exception:
                    active_sl = None

            for label, seg in sorted(self.seg_model.segments.items()):
                if not getattr(seg, 'visible', True):
                    continue
                try:
                    if int(label) == active_label and active_sl is not None:
                        sl = active_sl
                        m = sl > 0
                    else:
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
                try:
                    color = (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
                except Exception:
                    color = (61, 220, 151)
                seg_alpha = float(getattr(seg, 'opacity', 0.35))
                seg_alpha = max(0.0, min(1.0, seg_alpha * alpha))
                if show_fill:
                    _blend(m, color, seg_alpha)
                if show_contour:
                    edge = self._mask_contour(m)
                    _blend(edge, color, max(seg_alpha, min(1.0, alpha + 0.25)))
        elif self.mask is not None:
            sl = _slice_for_label(self.mask)
            m = sl > 0
            if m.any():
                color = self._active_overlay_rgb()
                if show_fill:
                    _blend(m, color, alpha)
                if show_contour:
                    edge = self._mask_contour(m)
                    _blend(edge, color, max(alpha, min(1.0, alpha + 0.25)))

        qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
        return qimg.copy()

    # ------------------------------------------------------------------ AI service integration
    def _ai_log_msg(self, msg: str) -> None:
        text = str(msg)
        # Keep status bar short; full details may be shown in message boxes.
        short = text.strip().replace("\n", " ")
        if len(short) > 220:
            short = short[:217] + "..."
        try:
            if hasattr(self, 'ai_log'):
                self.ai_log.append(text)
        except Exception:
            pass
        try:
            self.status.setText(short)
        except Exception:
            pass

    def _ai_ensure_client(self):
        from ..ai.client import AIServiceClient, AIClientConfig
        from ..ai.service_manager import AIServiceManager, AIServiceConfig
        if self._ai_service_manager is None:
            cfg = AIServiceConfig()
            self._ai_service_manager = AIServiceManager(cfg, parent=self)
            self._ai_service_manager.statusChanged.connect(self._ai_log_msg)
            self._ai_service_manager.outputReceived.connect(self._ai_log_msg)
            self._ai_service_manager.errorReceived.connect(lambda s: self._ai_log_msg(f"ERROR: {s}"))
            self._ai_service_manager.stopped.connect(self._ai_on_service_stopped)
        if self._ai_client is None:
            base = self._ai_service_manager.config.base_url
            self._ai_client = AIServiceClient(AIClientConfig(base_url=base))
        else:
            self._ai_client.config.base_url = self._ai_service_manager.config.base_url
        return self._ai_client

    def _ai_on_service_stopped(self, code: int):
        # If the process exits while we're waiting for readiness, stop polling and show the error.
        if hasattr(self, '_ai_ready_timer') and self._ai_ready_timer.isActive():
            self._ai_ready_timer.stop()
            self.ai_status_label.setText(f"Service: exited (code {code}). See log.")
            self._ai_log_msg(f"AI service process exited before becoming ready (code {code}).")
            self._ai_log_msg("Common causes: port 8765 already in use, missing dependencies in the AI env, or import error.")
            self._ai_log_msg("Try starting manually: .venv-ai\\Scripts\\activate  then  python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765")

    def _run_io_with_progress(self, title: str, label: str, fn, on_done=None, on_error=None, max_value: int = 0):
        """Run an import/export task in a background thread with a progress dialog.

        `fn` may accept a keyword argument `progress` (callable: progress(value:int, maximum:int, text:str)).
        """
        progress = QProgressDialog(label, "Cancel", 0, max_value, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()

        class _IOWorker(QObject):
            finished = Signal(object)
            failed = Signal(str)
            progress = Signal(int, int, str)

        class _Bridge(QObject):
            done = Signal(object)
            fail = Signal(str)
            prog = Signal(int, int, str)

        thread = QThread(self)
        worker = _IOWorker()
        bridge = _Bridge(self)

        # store refs
        if not hasattr(self, '_io_jobs'):
            self._io_jobs = []
        job = {'thread': thread, 'worker': worker, 'bridge': bridge, 'progress': progress}
        self._io_jobs.append(job)

        cancelled = {'flag': False}

        def on_cancel():
            cancelled['flag'] = True

        progress.canceled.connect(on_cancel)

        def run():
            try:
                def progress_cb(value=0, maximum=0, text=''):
                    try:
                        worker.progress.emit(int(value), int(maximum), str(text))
                    except Exception:
                        pass
                    if cancelled['flag']:
                        raise RuntimeError('Cancelled by user.')

                try:
                    result = fn(progress=progress_cb)
                except TypeError:
                    # fn doesn't accept progress kwarg
                    result = fn()
                if not isinstance(result, dict):
                    result = {'result': result}
                worker.finished.emit(result)
            except Exception as e:
                worker.failed.emit(str(e))

        worker.run = run  # type: ignore[attr-defined]
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        def cleanup():
            try:
                thread.quit()
            except Exception:
                pass
            try:
                if job in self._io_jobs:
                    self._io_jobs.remove(job)
            except Exception:
                pass

        def handle_prog(value, maximum, text):
            try:
                if maximum != progress.maximum():
                    progress.setMaximum(int(maximum))
                progress.setValue(int(value))
                if text:
                    progress.setLabelText(str(text))
                QApplication.processEvents()
            except Exception:
                pass

        def handle_done(result):
            cleanup()
            try:
                progress.setMaximum(max(progress.maximum(), 1))
                progress.setValue(progress.maximum())
            except Exception:
                pass
            try:
                progress.close()
            except Exception:
                pass
            try:
                if on_done:
                    on_done(result)
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        def handle_failed(msg):
            cleanup()
            try:
                progress.close()
            except Exception:
                pass
            try:
                if on_error:
                    on_error(msg)
                else:
                    notifications.warning(self, "Operation failed", str(msg))
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        worker.finished.connect(bridge.done)
        worker.failed.connect(bridge.fail)
        worker.progress.connect(bridge.prog)
        # Quit the thread even if the dialog (and bridge) is destroyed first.
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        bridge.done.connect(handle_done)
        bridge.fail.connect(handle_failed)
        bridge.prog.connect(handle_prog)
        thread._medview_keepalive = worker  # worker must outlive the dialog
        from ..background import retain_thread
        retain_thread(thread)  # keep the QThread referenced if the dialog closes first
        thread.start()

    def _run_ai_call(self, fn, on_done=None, on_error=None):
        # Run blocking HTTP/service calls in a background thread.
        # IMPORTANT: GUI updates must happen on the GUI thread, so we bridge worker
        # signals through a GUI-owned QObject.
        class _Bridge(QObject):
            done = Signal(object)
            fail = Signal(str)

        thread = QThread(self)
        worker = _AIWorker(fn)
        worker.moveToThread(thread)
        bridge = _Bridge(self)
        self._ai_thread = thread
        self._ai_worker = worker
        self._ai_bridge = bridge  # keep alive

        thread.started.connect(worker.run)

        def cleanup():
            try:
                thread.quit()
            except Exception:
                pass

        def handle_done(result):
            cleanup()
            try:
                if on_done:
                    on_done(result)
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        def handle_failed(msg):
            cleanup()
            try:
                if on_error:
                    on_error(msg)
                else:
                    self._ai_log_msg(f"AI error: {msg}")
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        # worker (worker thread) -> bridge (GUI thread) via queued signal connection
        worker.finished.connect(bridge.done)
        worker.failed.connect(bridge.fail)
        # Quit the thread even if the dialog (and bridge) is destroyed first.
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        bridge.done.connect(handle_done)
        bridge.fail.connect(handle_failed)
        thread._medview_keepalive = worker  # worker must outlive the dialog
        from ..background import retain_thread
        retain_thread(thread)  # keep the QThread referenced if the dialog closes first
        thread.start()

    def _cleanup_ai_temp_dir(self, job_id: str | None = None) -> None:
        """Delete the AI export temp dir for ``job_id`` (or all when None)."""
        try:
            dirs = getattr(self, '_ai_temp_dirs', None)
            if not dirs:
                return
            if job_id is None:
                ids = list(dirs.keys())
            else:
                ids = [str(job_id)] if str(job_id) in dirs else []
            for jid in ids:
                _remove_temp_dir(dirs.pop(jid, None))
        except Exception:
            pass

    def shutdown_background(self, timeout_ms: int = 3000) -> None:
        """Stop or detach background threads before the dialog is destroyed."""
        try:
            self.stop_all_cine()
        except Exception:
            pass
        from ..background import stop_thread
        t = getattr(self, '_ai_thread', None)
        if t is not None:
            stop_thread(t, timeout_ms=timeout_ms)
            self._ai_thread = None
        for job in list(getattr(self, '_io_jobs', []) or []):
            try:
                stop_thread(job.get('thread'), timeout_ms=timeout_ms)
            except Exception:
                pass
        try:
            self._io_jobs = []
        except Exception:
            pass
        try:
            if hasattr(self, '_ai_ready_timer') and self._ai_ready_timer.isActive():
                self._ai_ready_timer.stop()
        except Exception:
            pass
        # Remove any AI export temp copies (patient data) still on disk.
        try:
            self._cleanup_ai_temp_dir(None)
        except Exception:
            pass

    def closeEvent(self, event):
        self.stop_all_cine()
        try:
            self.shutdown_background()
        except Exception:
            pass
        try:
            self._cleanup_ai_temp_dir(None)
        except Exception:
            pass
        super().closeEvent(event)

    def _ai_start_service(self):
        try:
            self._ai_ensure_client()
            ok = self._ai_service_manager.start_service()
            if ok:
                # Service may already be reachable (started manually / already running).
                if self._ai_service_manager._is_service_reachable():
                    self._ai_log_msg("AI service is reachable. Refreshing status/models...")
                    self._ai_refresh()
                else:
                    self._ai_log_msg("AI service start requested. Waiting for service to become ready...")
                    self.ai_status_label.setText("Service: starting...")
                    self._ai_start_readiness_poll()
        except Exception as e:
            self._ai_log_msg(f"Failed to start AI service: {e}")

    def _ai_start_readiness_poll(self):
        # Poll health endpoint until ready (service may take a few seconds to start).
        self._ai_ready_attempts = 0
        if not hasattr(self, '_ai_ready_timer'):
            self._ai_ready_timer = QTimer(self)
            self._ai_ready_timer.setInterval(1000)
            self._ai_ready_timer.timeout.connect(self._ai_poll_readiness)
        self._ai_ready_timer.start()

    def _ai_poll_readiness(self):
        self._ai_ready_attempts = getattr(self, '_ai_ready_attempts', 0) + 1
        if self._ai_ready_attempts > 30:
            if hasattr(self, '_ai_ready_timer'):
                self._ai_ready_timer.stop()
            self._ai_log_msg("AI service did not become ready within 30 seconds. Check the log above for errors.")
            self.ai_status_label.setText("Service: not ready (timeout). Check logs / start manually.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception:
            return

        def work():
            return client.health()

        def done(_result):
            if hasattr(self, '_ai_ready_timer'):
                self._ai_ready_timer.stop()
            self._ai_log_msg("AI service is ready.")
            self._ai_refresh()

        def failed(_msg):
            # keep polling
            if self._ai_ready_attempts % 5 == 0:
                self._ai_log_msg(f"Waiting for AI service... ({self._ai_ready_attempts}s)")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_stop_service(self):
        try:
            if hasattr(self, '_ai_ready_timer'):
                self._ai_ready_timer.stop()
            if self._ai_service_manager is None:
                self._ai_log_msg("AI service not running.")
                return
            self._ai_service_manager.stop_service()
        except Exception as e:
            self._ai_log_msg(f"Failed to stop AI service: {e}")

    def _on_ai_model_changed(self, _index: int = -1):
        # Clear stale result when switching models so old mask is not imported by mistake.
        try:
            new_model = self.ai_model_combo.currentData()
        except Exception:
            new_model = None
        old_model = getattr(self, '_ai_job_model_id', None)
        if new_model != old_model:
            self._ai_last_result = None
            try:
                self.btn_ai_import.setEnabled(False)
            except Exception:
                pass
            # Keep job id/progress if a job is currently running; just note the selection change.
            if not getattr(self, '_ai_poll_timer', None) or not self._ai_poll_timer.isActive():
                try:
                    self.ai_job_label.setText(f"Model selected: {new_model or '-'} (no active job)")
                except Exception:
                    pass

    def _ai_refresh(self):
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(f"AI client error: {e}")
            return

        def work():
            health = client.health()
            system = client.system()
            models = client.list_models()
            return {"health": health, "system": system, "models": models}

        def done(result):
            health = result.get("health", {})
            system = result.get("system", {})
            models = result.get("models", {}).get("models", [])
            gpu = system.get("gpu", {})
            py = system.get("python_executable", "")
            torch_v = system.get("torch_version", "")
            monai_v = system.get("monai_version", "")
            engine_v = system.get("engine_version", "")
            status = (
                f"Service: {health.get('status', 'ok')} | device={gpu.get('selected_device')} | "
                f"cuda={gpu.get('cuda_available')} | torch={torch_v or 'no'} | monai={monai_v or 'no'} | models={len(models)}"
            )
            self.ai_status_label.setText(status)
            self.ai_model_combo.clear()
            for m in models:
                label = f"{m.get('name')} [{m.get('id')}]"
                if not m.get('installed', False):
                    label += " (not installed)"
                if m.get('loaded', False):
                    label += " (loaded)"
                self.ai_model_combo.addItem(label, m.get('id'))
            self._ai_log_msg(status)
            if py:
                self._ai_log_msg(f"AI service Python: {py}")
            models_dir = system.get('models_dir','')
            if models_dir:
                self._ai_log_msg(f"Models dir: {models_dir}")
            if engine_v:
                self._ai_log_msg(f"AI engine: {engine_v}")
            else:
                self._ai_log_msg("AI engine: (old service code detected - restart service with updated code)")
            if not gpu.get('cuda_available', False):
                self._ai_log_msg("CUDA is not available in the AI service environment. If you have an NVIDIA GPU, install the CUDA PyTorch wheel in .venv-ai and restart the service.")

        def failed(msg):
            self.ai_status_label.setText("Service: not connected")
            self._ai_log_msg(f"AI service not reachable: {msg}")
            self._ai_log_msg("Tip: click 'Start Service' (uses .venv-ai if present), or run manually: python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_load_selected_model(self):
        model_id = self.ai_model_combo.currentData()
        if not model_id:
            self._ai_log_msg("No model selected.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        self._ai_log_msg(f"Loading model {model_id}...")
        def work():
            return client.load_model(model_id)
        def done(result):
            self._ai_log_msg(f"Model load: {result}")
            self._ai_refresh()
        def failed(msg):
            self._ai_log_msg(f"Model load failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_install_selected_model(self):
        model_id = self.ai_model_combo.currentData()
        if not model_id:
            self._ai_log_msg("No model selected.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        self._ai_log_msg(f"Installing/downloading bundle for {model_id} (this may take several minutes)...")
        def work():
            return client.install_model(model_id)
        def done(result):
            self._ai_log_msg(f"Model install: {result}")
            self._ai_refresh()
        def failed(msg):
            self._ai_log_msg(f"Model install failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_run_segmentation(self):
        if self.volume is None:
            notifications.information(self, "No volume", "Load a multi-slice series before running AI segmentation.")
            return
        model_id = self.ai_model_combo.currentData()
        if not model_id:
            # allow pipeline test fallback
            model_id = "pipeline_test_threshold"
        device = self.ai_device_combo.currentText() if hasattr(self, 'ai_device_combo') else "auto"

        try:
            client = self._ai_ensure_client()
        except Exception as e:
            notifications.warning(self, "AI service", str(e))
            return

        # Snapshot data on GUI thread; do export+submit in background worker.
        volume = np.asarray(self.volume)
        images = list(self.images) if self.images is not None else []
        geometry = getattr(self, 'geometry', None)

        self._ai_log_msg(f"Preparing volume for AI (model={model_id})...")
        self.ai_progress.setRange(0, 0)  # indeterminate while exporting/submitting
        self.btn_ai_run.setEnabled(False)
        self.btn_ai_import.setEnabled(False)
        self._ai_last_result = None
        self._ai_last_result_model_id = None
        self._ai_last_result_job_id = None

        def work():
            from ..ai.volume_export import export_volume_for_ai
            import tempfile
            out_dir = Path(tempfile.mkdtemp(prefix="medview_ai_"))
            try:
                export = export_volume_for_ai(volume, images, geometry, out_dir)
                payload = {
                    "model_id": model_id,
                    "input_path": export["input_path"],
                    "geometry": export["geometry"],
                    "device": device,
                    "parameters": {},
                }
                result = client.submit_job(payload)
            except Exception:
                # Export/submit failed: the temp copy of the volume must not linger.
                _remove_temp_dir(out_dir)
                raise
            return {"submit": result, "temp_dir": str(out_dir)}

        def done(result):
            self.ai_progress.setRange(0, 100)
            self.ai_progress.setValue(0)
            submitted = result.get("submit", result) if isinstance(result, dict) else result
            temp_dir = result.get("temp_dir") if isinstance(result, dict) else None
            job_id = submitted.get("job_id")
            if temp_dir and job_id:
                # Remember the export dir for cleanup when the job finishes.
                self._ai_temp_dirs[str(job_id)] = str(temp_dir)
            elif temp_dir:
                _remove_temp_dir(temp_dir)
            self._ai_job_id = job_id
            self._ai_job_model_id = model_id
            self._ai_last_result = None
            try:
                self.btn_ai_import.setEnabled(False)
            except Exception:
                pass
            self.ai_job_label.setText(f"Job: {job_id} (queued) | model={model_id}")
            self._ai_log_msg(f"Job submitted: {job_id} (model={model_id})")
            # Keep Run disabled until job completes/fails/cancels.
            self._ai_poll_timer.start()

        def failed(msg):
            self.ai_progress.setRange(0, 100)
            self.ai_progress.setValue(0)
            self.btn_ai_run.setEnabled(True)
            self._ai_log_msg(f"Job submission failed: {msg}")
            notifications.warning(self, "AI job failed", msg)

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _poll_ai_job(self):
        job_id = getattr(self, '_ai_job_id', None)
        if not job_id:
            self._ai_poll_timer.stop()
            return
        if getattr(self, '_ai_poll_inflight', False):
            return
        try:
            client = self._ai_ensure_client()
        except Exception:
            return
        self._ai_poll_inflight = True

        def work():
            return client.get_job(job_id)

        def done(job):
            self._ai_poll_inflight = False
            # Ignore stale poll responses from an old job.
            if getattr(self, '_ai_job_id', None) != job_id:
                return
            status = job.get("status")
            progress = float(job.get("progress", 0.0) or 0.0)
            msg = job.get("message", "")
            self.ai_progress.setValue(int(progress * 100))
            model_id = getattr(self, '_ai_job_model_id', None)
            self.ai_job_label.setText(f"Job: {job_id} | {status} | {int(progress*100)}% | model={model_id or '-'} | {msg}")
            if status in {"completed", "failed", "cancelled"}:
                self._ai_poll_timer.stop()
                self.btn_ai_run.setEnabled(True)
                # Job is terminal: the service no longer needs the exported input
                # volume, so the temp copy (patient data) is deleted now.
                self._cleanup_ai_temp_dir(job_id)
                if status == "completed":
                    self.ai_progress.setValue(100)
                    self._ai_log_msg(f"Job completed: {job_id} (model={model_id or '-'})")
                    self._ai_fetch_result(job_id)
                else:
                    self._ai_log_msg(f"Job {status}: {job.get('error') or msg}")
                    if status == "failed":
                        notifications.warning(self, "AI job failed", str(job.get("error") or msg))

        def failed(msg):
            self._ai_poll_inflight = False
            self._ai_log_msg(f"Job poll error: {msg}")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_fetch_result(self, job_id: str):
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return

        def work():
            return client.get_result(job_id)

        def done(result):
            # Ignore stale results from an older job.
            if getattr(self, '_ai_job_id', None) != job_id:
                self._ai_log_msg(f"Ignoring stale result for old job {job_id}")
                return
            self._ai_last_result = result
            self._ai_last_result_job_id = job_id
            self._ai_last_result_model_id = getattr(self, '_ai_job_model_id', None)
            mask_path = result.get("mask_path")
            if mask_path:
                self.btn_ai_import.setEnabled(True)
                self._ai_log_msg(f"Result ready: {mask_path} (model={self._ai_last_result_model_id or '-'})")
                self.ai_job_label.setText(f"Job: {job_id} | completed | result ready | model={self._ai_last_result_model_id or '-'}")
            else:
                self._ai_log_msg("Job completed but no mask path returned.")

        def failed(msg):
            self._ai_log_msg(f"Result fetch failed: {msg}")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_cancel_job(self):
        job_id = getattr(self, '_ai_job_id', None)
        if not job_id:
            self._ai_log_msg("No active AI job.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        def work():
            return client.cancel_job(job_id)
        def done(result):
            self._ai_log_msg(f"Cancel requested: {result}")
        def failed(msg):
            self._ai_log_msg(f"Cancel failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_import_result(self):
        result = getattr(self, '_ai_last_result', None)
        if not result:
            notifications.information(self, "No AI result", "No AI result to import yet.")
            return
        mask_path = result.get("mask_path")
        if not mask_path or not Path(mask_path).exists():
            notifications.warning(self, "Missing mask", f"Mask file not found:\n{mask_path}")
            return
        try:
            # Load mask (npz/nii)
            p = Path(mask_path)
            if p.suffix.lower() == ".npz":
                # allow_pickle=False: the AI service writes plain numeric arrays;
                # object arrays would be a pickle carrier and are not expected.
                try:
                    data = np.load(str(p), allow_pickle=False)
                except ValueError as e:
                    raise ValueError(
                        f"Mask file {p.name} contains pickled/object data and was refused for safety: {e}"
                    ) from e
                mask = np.asarray(data["volume"] if "volume" in data else data[data.files[0]])
            else:
                # try SimpleITK or nibabel
                mask = None
                try:
                    import SimpleITK as sitk
                    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
                except Exception:
                    pass
                if mask is None:
                    try:
                        import nibabel as nib
                        arr = np.asarray(nib.load(str(p)).get_fdata())
                        mask = np.transpose(arr, (2,1,0)) if arr.ndim == 3 else arr
                    except Exception as e:
                        raise RuntimeError(f"Cannot load mask file: {e}") from e
            mask = np.asarray(mask)
            if mask.ndim != 3:
                raise ValueError(f"Expected 3D mask, got {mask.shape}")
            if self.volume is not None and mask.shape != self.volume.shape:
                raise ValueError(f"Mask shape {mask.shape} does not match volume shape {self.volume.shape}.")
            # Confirm import (do not silently overwrite)
            existing = int((self.mask > 0).sum()) if self.mask is not None else 0
            result_model = getattr(self, '_ai_last_result_model_id', None) or result.get('model_id') or ''
            result_job = getattr(self, '_ai_last_result_job_id', None) or ''
            msg = "Import AI mask into the current segmentation mask?"
            if result_model:
                msg = f"Import AI mask from model '{result_model}' into the current segmentation mask?"
            if existing > 0:
                msg += f"\n\nCurrent mask has {existing} labeled voxels. Replace it with the AI result?"
            if result_job:
                msg += f"\n\nJob: {result_job}"
            res = notifications.question(self, "Import AI mask", msg,
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                       QMessageBox.StandardButton.No)
            if res != QMessageBox.StandardButton.Yes:
                return
            self._push_history()
            # Preserve label values (multi-organ AI outputs); fall back to binary.
            labels = np.unique(mask)
            labels = labels[labels != 0]
            if len(labels) == 0:
                self.mask = np.zeros_like(mask, dtype=np.uint8)
            elif len(labels) == 1 and int(labels[0]) == 1:
                self.mask = (mask > 0).astype(np.uint8)
            else:
                # Keep label ids (cap to uint8 for current model)
                self.mask = np.clip(np.rint(mask), 0, 255).astype(np.uint8)
            # sync to model (handle multi-label properly)
            try:
                unique_nonzero = [int(v) for v in np.unique(self.mask) if int(v) != 0]
                if self.seg_model is not None and len(unique_nonzero) > 1:
                    self.seg_model.labels[:] = self.mask.astype(self.seg_model.labels.dtype)
                    for vi in unique_nonzero:
                        if vi not in self.seg_model.segments:
                            from ..segmentation_model import SegmentDef
                            palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                                       '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                            color = palette[(vi - 1) % len(palette)]
                            self.seg_model.segments[vi] = SegmentDef(label=vi, name=f"Segment {vi}", color=color)
                    self.seg_model.active_label = unique_nonzero[0]
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                    except Exception:
                        pass
                    self.mask = self.seg_model.active_mask().astype(np.uint8)
                elif self.seg_model is not None and len(unique_nonzero) == 1:
                    val = unique_nonzero[0]
                    if val != 1 and val not in self.seg_model.segments:
                        from ..segmentation_model import SegmentDef
                        palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff', '#ffaa44', '#88ff00',
                                   '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
                        color = palette[(val - 1) % len(palette)]
                        self.seg_model.segments[val] = SegmentDef(label=val, name=f"Segment {val}", color=color)
                    if val != 1:
                        self.seg_model.active_label = val
                        try:
                            self._sync_segment_combo()
                            self._sync_segment_style_fields()
                        except Exception:
                            pass
                    self.mask = (self.mask > 0).astype(np.uint8)
                    self._sync_mask_to_model()
                else:
                    self._sync_mask_to_model()
            except Exception:
                try:
                    self._sync_mask_to_model()
                except Exception:
                    pass
            # Record provenance: imported AI masks are AUTOMATIC output from the
            # named model/job (exported as such in DICOM SEG, never as MANUAL).
            try:
                self._mark_all_present_segments_ai(
                    job_id=str(result_job or result.get('job_id') or ''),
                    model_id=str(result_model or ''),
                    model_hash=str(result.get('model_hash') or ''),
                )
            except Exception:
                pass
            # Make overlay visible.
            try:
                if hasattr(self, 'opacity_slider') and self.opacity_slider.value() < 15:
                    self.opacity_slider.setValue(35)
            except Exception:
                pass
            # Jump to a slice that contains the imported mask.
            try:
                nvox = int((self.mask > 0).sum())
                if nvox > 0:
                    zs, ys, xs = np.where(self.mask > 0)
                    zc, yc, xc = int(np.median(zs)), int(np.median(ys)), int(np.median(xs))
                    self.axial.slider.setValue(zc)
                    self.coronal.slider.setValue(yc)
                    self.sagittal.slider.setValue(xc)
            except Exception:
                pass
            self._refresh_all()
            self._update_stats()
            self.maskChanged.emit(self.mask)
            nvox = int((self.mask > 0).sum())
            if nvox == 0:
                self._ai_log_msg("AI mask imported but it is EMPTY (0 voxels). Check model/output/logs.")
                notifications.warning(self, "Empty mask", "The AI result was imported but contains 0 labeled voxels. No overlay will be visible.\n\nPossible causes: wrong model for this image, model not installed/loaded, or the inference failed to produce a segmentation.")
            else:
                lbls = [int(v) for v in np.unique(self.mask) if int(v) != 0]
                self._ai_log_msg(f"AI mask imported ({nvox} voxels, labels={lbls}). View jumped to mask centroid. You can edit/refine it manually.")
                self.status.setText(f"AI mask imported: {nvox} voxels (labels {lbls})")
        except Exception as e:
            notifications.warning(self, "Import failed", str(e))
            self._ai_log_msg(f"Import failed: {e}")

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
