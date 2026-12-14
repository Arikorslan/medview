"""Measurement and ROI graphics items for the DICOM viewport.

Coordinates are in image/scene pixels (the pixmap is placed at 0,0).
Items support move and handle-based editing.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QPen, QFont, QPainter, QBrush
from PySide6.QtWidgets import QGraphicsItem, QGraphicsTextItem


def _fmt_distance(px_dist: float, spacing_row: Optional[float], spacing_col: Optional[float], dx: float, dy: float) -> str:
    """Format a distance. If spacing is available, show mm as primary."""
    if spacing_row and spacing_col:
        mm = math.sqrt((dx * spacing_col) ** 2 + (dy * spacing_row) ** 2)
        return f"{mm:.2f} mm ({px_dist:.1f} px)"
    return f"{px_dist:.1f} px"


def _distance_mm(p1: QPointF, p2: QPointF, spacing_row: Optional[float], spacing_col: Optional[float]) -> tuple[float, float]:
    dx = p2.x() - p1.x()
    dy = p2.y() - p1.y()
    px = math.sqrt(dx * dx + dy * dy)
    if spacing_row and spacing_col:
        mm = math.sqrt((dx * spacing_col) ** 2 + (dy * spacing_row) ** 2)
    else:
        mm = px
    return px, mm


class _Label(QGraphicsTextItem):
    """Small label that stays readable regardless of view zoom."""

    def __init__(self, text: str, color: QColor, parent=None):
        super().__init__(text, parent)
        self.setDefaultTextColor(color)
        font = QFont("Menlo")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        font.setBold(True)
        self.setFont(font)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._plain = text
        self._color = color
        self.set_text(text)

    def set_text(self, text: str) -> None:
        self._plain = text
        c = self._color
        self.setHtml(
            f"<div style='background-color: rgba(0,0,0,170); color: {c.name()}; "
            f"padding: 2px 4px; font-family: Menlo, Consolas, monospace; font-size: 11px;'>"
            f"{_escape_html(text)}</div>"
        )


def _escape_html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


class Handle:
    def __init__(self, name: str, pos: QPointF):
        self.name = name
        self.pos = QPointF(pos)


class EditableMeasurementItem(QGraphicsItem):
    """Base class for editable measurements."""

    handle_radius = 5.0
    hit_tolerance = 8.0

    def __init__(self):
        super().__init__()
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(100)
        self._handles: list[Handle] = []
        self.label: Optional[_Label] = None

    def attach_label(self, scene) -> None:
        """Attach label to scene if not already attached."""
        label = getattr(self, 'label', None)
        if label is None:
            return
        if label.scene() is None:
            scene.addItem(label)
        label.setVisible(self.isVisible())

    def handles(self) -> list[Handle]:
        return self._handles

    def set_handle(self, name: str, pos: QPointF) -> None:
        for h in self._handles:
            if h.name == name:
                self.prepareGeometryChange()
                h.pos = QPointF(pos)
                self._sync_from_handles()
                return

    def hit_handle(self, scene_pos: QPointF) -> Optional[str]:
        # scene_pos is in item local coords (same as scene coords for our items)
        best = None
        best_dist = self.hit_tolerance
        for h in self._handles:
            d = math.hypot(scene_pos.x() - h.pos.x(), scene_pos.y() - h.pos.y())
            if d <= best_dist:
                best_dist = d
                best = h.name
        return best

    def move_item(self, delta: QPointF) -> None:
        self.prepareGeometryChange()
        for h in self._handles:
            h.pos = h.pos + delta
        self._sync_from_handles()

    def _sync_from_handles(self) -> None:
        """Update internal geometry from handle positions."""
        self.update_label()
        self.update()

    def update_label(self) -> None:
        pass

    def _draw_handles(self, painter: QPainter) -> None:
        if not self.isSelected():
            return
        pen = QPen(QColor(255, 255, 255), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(255, 200, 80, 220)))
        r = self.handle_radius
        for h in self._handles:
            painter.drawRect(QRectF(h.pos.x() - r, h.pos.y() - r, r * 2, r * 2))


class LengthMeasurementItem(EditableMeasurementItem):
    """Two-point distance measurement."""

    def __init__(self, p1: QPointF, p2: QPointF, spacing_row: Optional[float] = None, spacing_col: Optional[float] = None):
        super().__init__()
        self.p1 = QPointF(p1)
        self.p2 = QPointF(p2)
        self.spacing_row = spacing_row
        self.spacing_col = spacing_col
        self.color = QColor(255, 220, 80)
        self._handles = [Handle("p1", self.p1), Handle("p2", self.p2)]
        self.label = _Label("", self.color, self)
        self.update_label()

    def set_end(self, p2: QPointF) -> None:
        self.set_handle("p2", p2)

    def _sync_from_handles(self) -> None:
        self.p1 = QPointF(self._handles[0].pos)
        self.p2 = QPointF(self._handles[1].pos)
        self.update_label()
        self.update()

    def update_label(self) -> None:
        dx = self.p2.x() - self.p1.x()
        dy = self.p2.y() - self.p1.y()
        px = math.sqrt(dx * dx + dy * dy)
        text = _fmt_distance(px, self.spacing_row, self.spacing_col, dx, dy)
        self.label.set_text(text)
        mid = (self.p1 + self.p2) / 2.0
        self.label.setPos(mid.x() + 6, mid.y() + 6)

    def boundingRect(self) -> QRectF:
        r = QRectF(self.p1, self.p2).normalized()
        return r.adjusted(-20, -20, 160, 50)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        pen = QPen(QColor(255, 80, 80) if self.isSelected() else self.color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawLine(self.p1, self.p2)
        self._draw_tick(painter, self.p1, self.p2)
        self._draw_tick(painter, self.p2, self.p1)
        self._draw_handles(painter)

    def _draw_tick(self, painter: QPainter, center: QPointF, other: QPointF) -> None:
        line_len = math.hypot(center.x() - other.x(), center.y() - other.y())
        if line_len < 1e-3:
            return
        dx = (center.x() - other.x()) / line_len
        dy = (center.y() - other.y()) / line_len
        px = -dy
        py = dx
        size = 5.0
        painter.drawLine(
            QPointF(center.x() - px * size, center.y() - py * size),
            QPointF(center.x() + px * size, center.y() + py * size),
        )


class AngleMeasurementItem(EditableMeasurementItem):
    """Three-point angle measurement (vertex is p2)."""

    def __init__(self, p1: QPointF, p2: QPointF, p3: QPointF):
        super().__init__()
        self.p1 = QPointF(p1)
        self.p2 = QPointF(p2)  # vertex
        self.p3 = QPointF(p3)
        self.color = QColor(120, 220, 255)
        self._handles = [Handle("p1", self.p1), Handle("p2", self.p2), Handle("p3", self.p3)]
        self.label = _Label("", self.color, self)
        self.update_label()

    def set_end(self, p3: QPointF) -> None:
        self.set_handle("p3", p3)

    def _sync_from_handles(self) -> None:
        self.p1 = QPointF(self._handles[0].pos)
        self.p2 = QPointF(self._handles[1].pos)
        self.p3 = QPointF(self._handles[2].pos)
        self.update_label()
        self.update()

    def _angle_deg(self) -> float:
        v1x, v1y = self.p1.x() - self.p2.x(), self.p1.y() - self.p2.y()
        v2x, v2y = self.p3.x() - self.p2.x(), self.p3.y() - self.p2.y()
        n1 = math.sqrt(v1x * v1x + v1y * v1y)
        n2 = math.sqrt(v2x * v2x + v2y * v2y)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        dot = (v1x * v2x + v1y * v2y) / (n1 * n2)
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(math.acos(dot))

    def update_label(self) -> None:
        ang = self._angle_deg()
        self.label.set_text(f"{ang:.1f}°")
        self.label.setPos(self.p2.x() + 8, self.p2.y() + 8)

    def boundingRect(self) -> QRectF:
        xs = [self.p1.x(), self.p2.x(), self.p3.x()]
        ys = [self.p1.y(), self.p2.y(), self.p3.y()]
        r = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        return r.adjusted(-40, -40, 160, 60)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        pen = QPen(QColor(255, 80, 80) if self.isSelected() else self.color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawLine(self.p2, self.p1)
        painter.drawLine(self.p2, self.p3)

        # Arc
        a1 = math.degrees(math.atan2(-(self.p1.y() - self.p2.y()), self.p1.x() - self.p2.x()))
        a2 = math.degrees(math.atan2(-(self.p3.y() - self.p2.y()), self.p3.x() - self.p2.x()))
        span = a2 - a1
        while span <= -180:
            span += 360
        while span > 180:
            span -= 360
        radius = 25.0
        rect = QRectF(self.p2.x() - radius, self.p2.y() - radius, radius * 2, radius * 2)
        painter.drawArc(rect, int(a1 * 16), int(span * 16))
        self._draw_handles(painter)


class RectROIItem(EditableMeasurementItem):
    """Rectangle ROI with pixel statistics."""

    def __init__(self, p1: QPointF, p2: QPointF, modality_pixels: Optional[np.ndarray] = None,
                 rows: int = 0, cols: int = 0,
                 spacing_row: Optional[float] = None, spacing_col: Optional[float] = None,
                 value_label: str = "Val"):
        super().__init__()
        self.p1 = QPointF(p1)
        self.p2 = QPointF(p2)
        self.modality_pixels = modality_pixels
        self.rows = rows
        self.cols = cols
        self.spacing_row = spacing_row
        self.spacing_col = spacing_col
        self.value_label = value_label
        self.color = QColor(120, 255, 160)
        self._make_handles()
        self.label = _Label("", self.color, self)
        self.update_label()

    def _make_handles(self) -> None:
        r = QRectF(self.p1, self.p2).normalized()
        self._handles = [
            Handle("tl", r.topLeft()),
            Handle("tr", r.topRight()),
            Handle("br", r.bottomRight()),
            Handle("bl", r.bottomLeft()),
        ]

    def set_end(self, p2: QPointF) -> None:
        self.p2 = QPointF(p2)
        self._make_handles()
        self.update_label()
        self.update()

    def _rect(self) -> QRectF:
        return QRectF(self.p1, self.p2).normalized()

    def _sync_from_handles(self) -> None:
        # Determine rect from handles (handles may have moved independently)
        # Keep opposite corner logic simple: use handle positions by name
        by = {h.name: h.pos for h in self._handles}
        tl = by.get("tl", self.p1)
        tr = by.get("tr", self.p2)
        br = by.get("br", self.p2)
        bl = by.get("bl", self.p1)
        xs = [tl.x(), tr.x(), br.x(), bl.x()]
        ys = [tl.y(), tr.y(), br.y(), bl.y()]
        self.p1 = QPointF(min(xs), min(ys))
        self.p2 = QPointF(max(xs), max(ys))
        # Rebuild handles to stay consistent
        self._make_handles()
        self.update_label()
        self.update()

    def set_handle(self, name: str, pos: QPointF) -> None:
        # Corner drag: move that corner and adjust adjacent corners
        r = self._rect()
        tl, tr, br, bl = r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()
        if name == "tl":
            tl = QPointF(pos)
            tr = QPointF(tr.x(), pos.y())
            bl = QPointF(pos.x(), bl.y())
        elif name == "tr":
            tr = QPointF(pos)
            tl = QPointF(tl.x(), pos.y())
            br = QPointF(pos.x(), br.y())
        elif name == "br":
            br = QPointF(pos)
            tr = QPointF(pos.x(), tr.y())
            bl = QPointF(bl.x(), pos.y())
        elif name == "bl":
            bl = QPointF(pos)
            tl = QPointF(pos.x(), tl.y())
            br = QPointF(br.x(), pos.y())
        self.p1 = QPointF(min(tl.x(), br.x()), min(tl.y(), br.y()))
        self.p2 = QPointF(max(tl.x(), br.x()), max(tl.y(), br.y()))
        self._make_handles()
        self.update_label()
        self.update()

    def move_item(self, delta: QPointF) -> None:
        self.prepareGeometryChange()
        self.p1 = self.p1 + delta
        self.p2 = self.p2 + delta
        self._make_handles()
        self.update_label()
        self.update()

    def update_label(self) -> None:
        r = self._rect()
        text = self._stats_text(r)
        self.label.set_text(text)
        self.label.setPos(r.left(), max(0, r.top() - 22))

    def _stats_text(self, r: QRectF) -> str:
        x0 = max(0, int(math.floor(r.left())))
        y0 = max(0, int(math.floor(r.top())))
        x1 = min(self.cols, int(math.ceil(r.right())))
        y1 = min(self.rows, int(math.ceil(r.bottom())))
        w = max(0, x1 - x0)
        h = max(0, y1 - y0)
        lines = [f"Rect {w}x{h} px"]
        if self.spacing_row and self.spacing_col:
            area_mm2 = (w * self.spacing_col) * (h * self.spacing_row)
            lines.append(f"Area: {area_mm2:.1f} mm²")
        if self.modality_pixels is not None and w > 0 and h > 0 and y1 <= self.rows and x1 <= self.cols:
            roi = self.modality_pixels[y0:y1, x0:x1]
            if roi.size > 0:
                mean = float(np.mean(roi))
                mn = float(np.min(roi))
                mx = float(np.max(roi))
                std = float(np.std(roi))
                lines.append(f"{self.value_label} mean:{mean:.1f} min:{mn:.0f} max:{mx:.0f} std:{std:.1f}")
        return "\n".join(lines)

    def boundingRect(self) -> QRectF:
        return self._rect().adjusted(-10, -40, 280, 30)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        pen = QPen(QColor(255, 80, 80) if self.isSelected() else self.color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(120, 255, 160, 30)))
        painter.drawRect(self._rect())
        self._draw_handles(painter)


class EllipseROIItem(EditableMeasurementItem):
    """Ellipse ROI with pixel statistics."""

    def __init__(self, p1: QPointF, p2: QPointF, modality_pixels: Optional[np.ndarray] = None,
                 rows: int = 0, cols: int = 0,
                 spacing_row: Optional[float] = None, spacing_col: Optional[float] = None,
                 value_label: str = "Val"):
        super().__init__()
        self.p1 = QPointF(p1)
        self.p2 = QPointF(p2)
        self.modality_pixels = modality_pixels
        self.rows = rows
        self.cols = cols
        self.spacing_row = spacing_row
        self.spacing_col = spacing_col
        self.value_label = value_label
        self.color = QColor(255, 170, 90)
        self._make_handles()
        self.label = _Label("", self.color, self)
        self.update_label()

    def _make_handles(self) -> None:
        r = QRectF(self.p1, self.p2).normalized()
        self._handles = [
            Handle("tl", r.topLeft()),
            Handle("tr", r.topRight()),
            Handle("br", r.bottomRight()),
            Handle("bl", r.bottomLeft()),
            Handle("top", QPointF(r.center().x(), r.top())),
            Handle("right", QPointF(r.right(), r.center().y())),
            Handle("bottom", QPointF(r.center().x(), r.bottom())),
            Handle("left", QPointF(r.left(), r.center().y())),
        ]

    def set_end(self, p2: QPointF) -> None:
        self.p2 = QPointF(p2)
        self._make_handles()
        self.update_label()
        self.update()

    def _rect(self) -> QRectF:
        return QRectF(self.p1, self.p2).normalized()

    def set_handle(self, name: str, pos: QPointF) -> None:
        r = self._rect()
        left, top, right, bottom = r.left(), r.top(), r.right(), r.bottom()
        if name == "tl":
            left, top = pos.x(), pos.y()
        elif name == "tr":
            right, top = pos.x(), pos.y()
        elif name == "br":
            right, bottom = pos.x(), pos.y()
        elif name == "bl":
            left, bottom = pos.x(), pos.y()
        elif name == "top":
            top = pos.y()
        elif name == "right":
            right = pos.x()
        elif name == "bottom":
            bottom = pos.y()
        elif name == "left":
            left = pos.x()
        self.p1 = QPointF(min(left, right), min(top, bottom))
        self.p2 = QPointF(max(left, right), max(top, bottom))
        self._make_handles()
        self.update_label()
        self.update()

    def move_item(self, delta: QPointF) -> None:
        self.prepareGeometryChange()
        self.p1 = self.p1 + delta
        self.p2 = self.p2 + delta
        self._make_handles()
        self.update_label()
        self.update()

    def update_label(self) -> None:
        r = self._rect()
        text = self._stats_text(r)
        self.label.set_text(text)
        self.label.setPos(r.left(), max(0, r.top() - 22))

    def _stats_text(self, r: QRectF) -> str:
        w = r.width()
        h = r.height()
        lines = [f"Ellipse {w:.0f}x{h:.0f} px"]
        if self.spacing_row and self.spacing_col:
            area_mm2 = math.pi * (w * self.spacing_col / 2.0) * (h * self.spacing_row / 2.0)
            lines.append(f"Area: {area_mm2:.1f} mm²")
        if self.modality_pixels is not None and w > 1 and h > 1:
            x0 = max(0, int(math.floor(r.left())))
            y0 = max(0, int(math.floor(r.top())))
            x1 = min(self.cols, int(math.ceil(r.right())))
            y1 = min(self.rows, int(math.ceil(r.bottom())))
            if x1 > x0 and y1 > y0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                cx = r.center().x()
                cy = r.center().y()
                rx = max(1.0, w / 2.0)
                ry = max(1.0, h / 2.0)
                mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                roi_vals = self.modality_pixels[y0:y1, x0:x1][mask]
                if roi_vals.size > 0:
                    mean = float(np.mean(roi_vals))
                    mn = float(np.min(roi_vals))
                    mx = float(np.max(roi_vals))
                    std = float(np.std(roi_vals))
                    lines.append(f"{self.value_label} mean:{mean:.1f} min:{mn:.0f} max:{mx:.0f} std:{std:.1f}")
        return "\n".join(lines)

    def boundingRect(self) -> QRectF:
        return self._rect().adjusted(-10, -40, 300, 30)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        pen = QPen(QColor(255, 80, 80) if self.isSelected() else self.color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(255, 170, 90, 30)))
        painter.drawEllipse(self._rect())
        self._draw_handles(painter)
