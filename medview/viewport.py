"""2D DICOM viewport (QGraphicsView).

Supports:
- Display of an 8-bit QImage (from the DICOM pixel pipeline)
- Mouse window/level (left drag in W/L mode)
- Pan (right/middle drag, or Pan mode)
- Zoom (mouse wheel with Ctrl, or Zoom mode drag)
- Slice scrolling via wheel (when enabled by main window)
- Measurement tools: length, angle, rectangle ROI, ellipse ROI
- Flip/rotate
- Overlays: patient/modality (TL), W/L (TR), zoom/size (BL), cursor HU/value (BR)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QLineF
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
    QMouseEvent,
    QPaintEvent,
    QKeyEvent,
    QImage,
    QTransform,
)
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QFrame,
    QGraphicsItem,
)

from .dicom_loader import DicomImage, apply_window_level, format_dicom_date, numpy_to_qimage
from .measurements import LengthMeasurementItem, AngleMeasurementItem, RectROIItem, EllipseROIItem


@dataclass
class ViewportState:
    window_center: float = 40.0
    window_width: float = 400.0
    invert: bool = False
    zoom: float = 1.0


MEASUREMENT_TOOLS = {"length", "angle", "rect", "ellipse"}


class DicomViewport(QGraphicsView):
    """Interactive viewport for a single DICOM image."""

    windowLevelChanged = Signal(float, float)  # wc, ww
    cursorMoved = Signal(int, int, float, float)  # x, y, modality_value, raw_value
    zoomChanged = Signal(float)
    sliceScrollRequested = Signal(int)  # +1 or -1
    measurementChanged = Signal()  # measurements added/removed

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self._image: Optional[DicomImage] = None
        self._qimage = None
        self._display_array = None  # keep numpy buffer alive
        self._state = ViewportState()
        self._tool = "wl"  # wl | pan | zoom | length | angle | rect | ellipse

        # Interaction state
        self._dragging = False
        self._drag_mode: Optional[str] = None
        self._last_mouse_pos = QPointF()
        self._drag_start_wc = 0.0
        self._drag_start_ww = 0.0

        # Cursor info
        self._cursor_x: Optional[int] = None
        self._cursor_y: Optional[int] = None
        self._cursor_mod: Optional[float] = None
        self._cursor_raw: Optional[float] = None

        # Measurements
        self._measurements: list[QGraphicsItem] = []
        self._active_measurement: Optional[QGraphicsItem] = None
        self._measurement_start: Optional[QPointF] = None
        self._angle_first_point: Optional[QPointF] = None
        self._angle_vertex: Optional[QPointF] = None
        self._angle_stage: int = 0  # 0=none, 1=placed first, 2=placed vertex
        self._measurements_visible = True
        self._editing_measurement = None
        self._editing_handle = None
        self._edit_last_scene_pos: Optional[QPointF] = None
        self._drawing = False

        # Display transform (applied to pixel data)
        self._rotation = 0  # 0, 90, 180, 270 degrees clockwise
        self._flip_h = False
        self._flip_v = False

        # Behavior
        self._wheel_scrolls_slices = True
        self._overlays_visible = True

        # View config
        self.setBackgroundBrush(QColor(0, 0, 0))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Overlay font
        self._overlay_font = QFont("Menlo")
        self._overlay_font.setStyleHint(QFont.StyleHint.Monospace)
        self._overlay_font.setPointSize(10)

    # ---------- Public API ----------

    @property
    def image(self) -> Optional[DicomImage]:
        return self._image

    @property
    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        self._cancel_active_measurement()
        self._editing_measurement = None
        self._editing_handle = None
        self._edit_last_scene_pos = None
        self._tool = tool
        if tool == "pan":
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        elif tool == "select":
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        elif tool in MEASUREMENT_TOOLS:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        elif tool == "zoom":
            self.viewport().setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def set_wheel_scrolls_slices(self, enabled: bool) -> None:
        self._wheel_scrolls_slices = enabled

    def set_image(self, image: DicomImage, reset_view: bool = True) -> None:
        same_geometry = (
            self._image is not None
            and self._image.rows == image.rows
            and self._image.cols == image.cols
        )
        self._image = image
        if reset_view:
            self._state.window_center = image.window_center
            self._state.window_width = image.window_width
            self._state.invert = False
            self._rotation = 0
            self._flip_h = False
            self._flip_v = False
            self.clear_measurements()
        elif not same_geometry:
            # Different image dimensions: measurements no longer align.
            self.clear_measurements()
            self._rotation = 0
            self._flip_h = False
            self._flip_v = False
        self._render_image()
        if reset_view:
            self.fit_to_image()
        self.windowLevelChanged.emit(self._state.window_center, self._state.window_width)
        self.zoomChanged.emit(self.current_zoom())

    def clear_image(self) -> None:
        self._image = None
        self._qimage = None
        self._display_array = None
        self._pixmap_item.setPixmap(QPixmap())
        self._scene.setSceneRect(QRectF())
        self.clear_measurements()
        self.viewport().update()

    def set_window_level(self, center: float, width: float) -> None:
        if not self._image:
            return
        self._state.window_center = float(center)
        self._state.window_width = max(1.0, float(width))
        self._render_image()
        self.windowLevelChanged.emit(self._state.window_center, self._state.window_width)

    def set_invert(self, invert: bool) -> None:
        if self._state.invert == invert:
            return
        self._state.invert = invert
        self._render_image()

    def toggle_invert(self) -> bool:
        self.set_invert(not self._state.invert)
        return self._state.invert

    def reset_view(self) -> None:
        if not self._image:
            return
        self._state.window_center = self._image.window_center
        self._state.window_width = self._image.window_width
        self._state.invert = False
        self._render_image()
        self.fit_to_image()
        self.windowLevelChanged.emit(self._state.window_center, self._state.window_width)
        self.zoomChanged.emit(self.current_zoom())

    def fit_to_image(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomChanged.emit(self.current_zoom())

    def zoom_1_to_1(self) -> None:
        self.resetTransform()
        self.zoomChanged.emit(self.current_zoom())

    def zoom_in(self) -> None:
        self.scale(1.2, 1.2)
        self.zoomChanged.emit(self.current_zoom())

    def zoom_out(self) -> None:
        self.scale(1 / 1.2, 1 / 1.2)
        self.zoomChanged.emit(self.current_zoom())

    def current_zoom(self) -> float:
        return float(self.transform().m11())

    # ---------- Transform (flip/rotate) ----------

    def rotate_cw(self) -> None:
        self._rotation = (self._rotation + 90) % 360
        self._after_transform_change()

    def rotate_ccw(self) -> None:
        self._rotation = (self._rotation - 90) % 360
        self._after_transform_change()

    def flip_horizontal(self) -> None:
        self._flip_h = not self._flip_h
        self._after_transform_change()

    def flip_vertical(self) -> None:
        self._flip_v = not self._flip_v
        self._after_transform_change()

    def _after_transform_change(self) -> None:
        # Measurements are in display coords; simplest to clear them on transform.
        self.clear_measurements()
        self._render_image()
        self.fit_to_image()
        self.viewport().update()

    def _apply_display_transform(self, arr: np.ndarray) -> np.ndarray:
        out = arr
        # Flip first, then rotate (consistent order)
        if self._flip_v:
            out = np.flipud(out)
        if self._flip_h:
            out = np.fliplr(out)
        if self._rotation:
            k = (self._rotation // 90) % 4  # clockwise 90deg steps
            out = np.rot90(out, k=-k)
        return np.ascontiguousarray(out)

    def _display_to_source(self, x: int, y: int) -> tuple[int, int]:
        """Map display (transformed) coords to original modality_pixels coords."""
        if not self._image:
            return x, y
        rows = self._image.rows
        cols = self._image.cols
        # Current display dimensions
        disp_rows, disp_cols = self._display_shape()

        dx, dy = x, y
        # Inverse rotation
        k = (self._rotation // 90) % 4
        if k == 0:
            sx, sy = dx, dy
            src_cols, src_rows = cols, rows
        elif k == 1:
            # clockwise 90: display (r,c) came from source (rows-1-c, r)
            # inverse: source_x = dy, source_y = src_rows-1-dx
            # Work in (x=col,y=row)
            sx = dy
            sy = rows - 1 - dx
            src_cols, src_rows = rows, cols
        elif k == 2:
            sx = cols - 1 - dx
            sy = rows - 1 - dy
            src_cols, src_rows = cols, rows
        elif k == 3:
            sx = cols - 1 - dy
            sy = dx
            src_cols, src_rows = rows, cols
        else:
            sx, sy = dx, dy

        # Inverse flip (applied after flip in forward, so inverse flip is same)
        # Forward: flip_v then flip_h then rotate. Inverse: unrotate then unflip_h then unflip_v.
        # But our sx,sy are already unrotated. Now undo flips.
        # We need the dimensions before rotation but after flips = original dims.
        if self._flip_h:
            sx = cols - 1 - sx
        if self._flip_v:
            sy = rows - 1 - sy

        return int(sx), int(sy)

    def _display_shape(self) -> tuple[int, int]:
        if not self._image:
            return (0, 0)
        rows, cols = self._image.rows, self._image.cols
        if self._rotation % 180 != 0:
            return (cols, rows)
        return (rows, cols)

    # ---------- Measurements ----------

    def clear_measurements(self) -> None:
        self._cancel_active_measurement()
        for item in self._measurements:
            try:
                if hasattr(item, 'label') and item.label.scene() is not None:
                    item.label.scene().removeItem(item.label)
            except Exception:
                pass
            try:
                if item.scene() is not None:
                    self._scene.removeItem(item)
            except Exception:
                pass
        self._measurements.clear()
        self.measurementChanged.emit()
        self.viewport().update()

    def delete_selected_measurements(self) -> None:
        selected = [it for it in self._measurements if it.isSelected()]
        if not selected:
            # If none selected, delete last
            if self._measurements:
                selected = [self._measurements[-1]]
        for it in selected:
            if it in self._measurements:
                self._measurements.remove(it)
            try:
                if hasattr(it, 'label') and it.label.scene() is not None:
                    it.label.scene().removeItem(it.label)
            except Exception:
                pass
            try:
                if it.scene() is not None:
                    self._scene.removeItem(it)
            except Exception:
                pass
        self.measurementChanged.emit()
        self.viewport().update()

    def set_measurements_visible(self, visible: bool) -> None:
        self._measurements_visible = visible
        for it in self._measurements:
            it.setVisible(visible)
            if hasattr(it, 'label'):
                it.label.setVisible(visible)
        # also hide active measurement label
        if self._active_measurement is not None and hasattr(self._active_measurement, 'label'):
            self._active_measurement.label.setVisible(visible)
        self.viewport().update()

    def measurements_visible(self) -> bool:
        return self._measurements_visible

    def measurement_count(self) -> int:
        return len(self._measurements)

    def measurement_summary(self) -> str:
        if not self._measurements:
            return "No measurements.\nUse a measurement tool to draw on the image."
        lines = [f"Measurements: {len(self._measurements)}"]
        target = None
        for it in self._measurements:
            if it.isSelected():
                target = it
                break
        if target is None:
            target = self._measurements[-1]
            lines.append("(showing last measurement)")
        label = getattr(target, "label", None)
        if label is not None and hasattr(label, "_plain"):
            lines.append("")
            lines.append(label._plain)
        return "\n".join(lines)

    def _cancel_active_measurement(self) -> None:
        if self._active_measurement is not None:
            try:
                if hasattr(self._active_measurement, 'label') and self._active_measurement.label.scene() is not None:
                    self._active_measurement.label.scene().removeItem(self._active_measurement.label)
            except Exception:
                pass
            try:
                if self._active_measurement.scene() is not None:
                    self._scene.removeItem(self._active_measurement)
            except Exception:
                pass
            self._active_measurement = None
        self._measurement_start = None
        self._angle_first_point = None
        self._angle_vertex = None
        self._angle_stage = 0
        self._drawing = False

    def _hit_test_measurement(self, scene_pos: QPointF):
        # Return (measurement, handle_name_or_'body') or (None, None)
        for m in reversed(self._measurements):
            if not m.isVisible():
                continue
            if hasattr(m, "hit_handle"):
                h = m.hit_handle(scene_pos)
                if h:
                    return m, h
        for m in reversed(self._measurements):
            if not m.isVisible():
                continue
            try:
                local = m.mapFromScene(scene_pos)
                if m.shape().contains(local):
                    return m, "body"
            except Exception:
                pass
            # Fallback: bounding rect
            try:
                if m.boundingRect().contains(m.mapFromScene(scene_pos)):
                    # only for filled/area items or near line
                    return m, "body"
            except Exception:
                pass
        return None, None

    def _add_finished_measurement(self, item: QGraphicsItem) -> None:
        item.setVisible(self._measurements_visible)
        # Ensure label is attached and visible
        if hasattr(item, 'attach_label'):
            item.attach_label(self._scene)
        if hasattr(item, 'label'):
            item.label.setVisible(self._measurements_visible)
        self._measurements.append(item)
        # Auto-select finished measurement so user can move/resize immediately
        for m in self._measurements:
            m.setSelected(False)
        item.setSelected(True)
        self._active_measurement = None
        self._measurement_start = None
        self._drawing = False
        self.measurementChanged.emit()

    def _scene_pos_from_event(self, event: QMouseEvent) -> QPointF:
        return self._pixmap_item.mapFromScene(self.mapToScene(event.position().toPoint()))

    def _value_label(self) -> str:
        if self._image and self._image.modality.upper() == "CT":
            return "HU"
        return "Val"

    def _start_or_update_measurement(self, event: QMouseEvent) -> bool:
        """Handle left-click in measurement mode. Returns True if handled."""
        if not self._image or self._tool not in MEASUREMENT_TOOLS:
            return False

        pos = self._scene_pos_from_event(event)
        # Clamp to image bounds (display bounds)
        disp_rows, disp_cols = self._display_shape()
        pos.setX(max(0.0, min(float(disp_cols - 1), pos.x())))
        pos.setY(max(0.0, min(float(disp_rows - 1), pos.y())))

        spacing_row = self._image.pixel_spacing[0] if self._image.pixel_spacing else None
        spacing_col = self._image.pixel_spacing[1] if self._image.pixel_spacing else None
        # Swap spacing when rotated 90/270 so measurements remain calibrated.
        if self._rotation % 180 != 0 and spacing_row is not None and spacing_col is not None:
            spacing_row, spacing_col = spacing_col, spacing_row

        if self._tool == "length":
            if self._active_measurement is None:
                item = LengthMeasurementItem(pos, pos, spacing_row, spacing_col)
                self._scene.addItem(item)
                item.attach_label(self._scene)
                self._active_measurement = item
                self._measurement_start = pos
                self._drawing = True
            else:
                # Finish
                assert isinstance(self._active_measurement, LengthMeasurementItem)
                self._active_measurement.set_end(pos)
                self._add_finished_measurement(self._active_measurement)
            return True

        if self._tool == "angle":
            if self._angle_stage == 0:
                self._angle_first_point = pos
                self._angle_stage = 1
                # Show a temporary line from first point
                item = LengthMeasurementItem(pos, pos, None, None)
                item.color = QColor(120, 220, 255)
                self._scene.addItem(item)
                item.attach_label(self._scene)
                item.label.set_text("Select vertex")
                self._active_measurement = item
                self._drawing = True
            elif self._angle_stage == 1:
                self._angle_vertex = pos
                # Replace temp line with angle item preview
                if self._active_measurement is not None:
                    try:
                        if hasattr(self._active_measurement, 'label') and self._active_measurement.label.scene() is not None:
                            self._active_measurement.label.scene().removeItem(self._active_measurement.label)
                    except Exception:
                        pass
                    try:
                        if self._active_measurement.scene() is not None:
                            self._scene.removeItem(self._active_measurement)
                    except Exception:
                        pass
                item = AngleMeasurementItem(self._angle_first_point, self._angle_vertex, pos)
                self._scene.addItem(item)
                item.attach_label(self._scene)
                self._active_measurement = item
                self._angle_stage = 2
            elif self._angle_stage == 2:
                assert isinstance(self._active_measurement, AngleMeasurementItem)
                self._active_measurement.set_end(pos)
                self._add_finished_measurement(self._active_measurement)
                self._angle_stage = 0
                self._angle_first_point = None
                self._angle_vertex = None
            return True

        if self._tool in ("rect", "ellipse"):
            if self._active_measurement is None:
                arr = self._displayed_modality_array()
                rows, cols = arr.shape if arr is not None else (disp_rows, disp_cols)
                if self._tool == "rect":
                    item = RectROIItem(pos, pos, arr, rows, cols, spacing_row, spacing_col, self._value_label())
                else:
                    item = EllipseROIItem(pos, pos, arr, rows, cols, spacing_row, spacing_col, self._value_label())
                self._scene.addItem(item)
                item.attach_label(self._scene)
                self._active_measurement = item
                self._measurement_start = pos
                self._drawing = True
            else:
                # Finish
                self._active_measurement.set_end(pos)  # type: ignore[attr-defined]
                self._add_finished_measurement(self._active_measurement)
            return True

        return False

    def _update_active_measurement(self, event: QMouseEvent) -> None:
        if self._active_measurement is None or not self._image:
            return
        pos = self._scene_pos_from_event(event)
        disp_rows, disp_cols = self._display_shape()
        pos.setX(max(0.0, min(float(disp_cols - 1), pos.x())))
        pos.setY(max(0.0, min(float(disp_rows - 1), pos.y())))

        if self._tool == "length" and isinstance(self._active_measurement, LengthMeasurementItem):
            self._active_measurement.set_end(pos)
        elif self._tool == "angle":
            if self._angle_stage == 1 and isinstance(self._active_measurement, LengthMeasurementItem):
                # preview line to vertex
                self._active_measurement.set_end(pos)
                self._active_measurement.label.set_text("Select vertex")
            elif self._angle_stage == 2 and isinstance(self._active_measurement, AngleMeasurementItem):
                self._active_measurement.set_end(pos)
        elif self._tool in ("rect", "ellipse"):
            self._active_measurement.set_end(pos)  # type: ignore[attr-defined]

    def _displayed_modality_array(self) -> Optional[np.ndarray]:
        """Return the modality pixel array in display coordinates (for ROI stats)."""
        if not self._image or self._image.modality_pixels is None:
            return None
        arr = self._image.modality_pixels
        if arr.ndim != 2:
            return None
        return self._apply_display_transform(arr)

    # ---------- Export ----------

    def export_png(self, path: str, include_overlays: bool = True) -> None:
        """Export the current viewport view as a PNG."""
        if not self._image:
            raise ValueError("No image loaded")
        if include_overlays:
            pixmap = self.viewport().grab()
            pixmap.save(path, "PNG")
        else:
            # Export just the image pixmap (rendered)
            pm = self._pixmap_item.pixmap()
            if pm.isNull():
                raise ValueError("No image to export")
            pm.save(path, "PNG")

    # ---------- Internal ----------

    def _render_image(self) -> None:
        if not self._image:
            return
        arr = apply_window_level(
            self._image,
            self._state.window_center,
            self._state.window_width,
            invert=self._state.invert,
        )
        # Apply display transforms
        arr = self._apply_display_transform(arr)
        # Keep a reference to the numpy buffer
        self._display_array = arr
        self._qimage = numpy_to_qimage(arr)
        self._pixmap_item.setPixmap(QPixmap.fromImage(self._qimage))
        self._scene.setSceneRect(QRectF(self._pixmap_item.boundingRect()))
        self.viewport().update()

    def _image_coords_from_pos(self, pos) -> tuple[Optional[int], Optional[int]]:
        if not self._image or self._pixmap_item.pixmap().isNull():
            return None, None
        # PySide6 mapToScene may not accept QPointF in some builds; normalize to QPoint.
        if hasattr(pos, 'toPoint'):
            pos = pos.toPoint()
        try:
            scene_pt = self.mapToScene(pos)
        except TypeError:
            # Fallback for QPointF
            scene_pt = self.mapToScene(int(pos.x()), int(pos.y()))
        try:
            item_pt = self._pixmap_item.mapFromScene(scene_pt)
        except TypeError:
            item_pt = self._pixmap_item.mapFromScene(scene_pt.x(), scene_pt.y())
        x = int(item_pt.x())
        y = int(item_pt.y())
        disp_rows, disp_cols = self._display_shape()
        if 0 <= x < disp_cols and 0 <= y < disp_rows:
            return x, y
        return None, None

    def _update_cursor_info(self, pos) -> None:
        x, y = self._image_coords_from_pos(pos)
        self._cursor_x, self._cursor_y = x, y
        self._cursor_mod = None
        self._cursor_raw = None
        if x is not None and y is not None and self._image is not None:
            # Map to source coordinates for value lookup
            sx, sy = self._display_to_source(x, y)
            sx = max(0, min(self._image.cols - 1, sx))
            sy = max(0, min(self._image.rows - 1, sy))
            try:
                self._cursor_mod = float(self._image.modality_pixels[sy, sx])
            except Exception:
                self._cursor_mod = None
            try:
                slope = self._image.slope if self._image.slope != 0 else 1.0
                if self._cursor_mod is not None:
                    self._cursor_raw = (self._cursor_mod - self._image.intercept) / slope
            except Exception:
                self._cursor_raw = None
            if self._cursor_mod is not None:
                self.cursorMoved.emit(
                    x,
                    y,
                    float(self._cursor_mod),
                    float(self._cursor_raw) if self._cursor_raw is not None else float("nan"),
                )
        self.viewport().update()

    # ---------- Qt events ----------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._image:
            super().mousePressEvent(event)
            return

        # Select/move/edit measurements (also allow grabbing existing measurements in other tools
        # when not in the middle of drawing a new one).
        if event.button() == Qt.MouseButton.LeftButton:
            in_active_draw = self._drawing and self._active_measurement is not None
            can_try_select = (self._tool == "select") or (self._tool in MEASUREMENT_TOOLS and not in_active_draw)
            if can_try_select:
                scene_pos = self._scene_pos_from_event(event)
                item, handle = self._hit_test_measurement(scene_pos)
                if item is not None:
                    # select + start drag/resize
                    for m in self._measurements:
                        m.setSelected(False)
                    item.setSelected(True)
                    self._editing_measurement = item
                    self._editing_handle = handle
                    self._edit_last_scene_pos = scene_pos
                    self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor if handle == "body" else Qt.CursorShape.SizeAllCursor)
                    self.measurementChanged.emit()
                    event.accept()
                    return
                else:
                    # clicked empty space
                    if self._tool == "select":
                        for m in self._measurements:
                            m.setSelected(False)
                        self._editing_measurement = None
                        self._editing_handle = None
                        self._edit_last_scene_pos = None
                        self.measurementChanged.emit()
                        event.accept()
                        return
                    # measurement tool: deselect then fall through to start drawing
                    for m in self._measurements:
                        m.setSelected(False)
                    self.measurementChanged.emit()

        # Measurement tools: left click places points
        if event.button() == Qt.MouseButton.LeftButton and self._tool in MEASUREMENT_TOOLS:
            self._start_or_update_measurement(event)
            event.accept()
            return

        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._dragging = True
            self._last_mouse_pos = event.position()
            self._drag_start_wc = self._state.window_center
            self._drag_start_ww = self._state.window_width

            if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) or self._tool == "pan":
                self._drag_mode = "pan"
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            elif self._tool == "zoom":
                self._drag_mode = "zoom"
            elif self._tool == "wl":
                self._drag_mode = "wl"
            else:
                # For measurement/select tools, right/middle still pans
                self._drag_mode = "pan"
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._update_cursor_info(event.position())

        # Update active measurement preview
        if self._active_measurement is not None and self._drawing:
            self._update_active_measurement(event)

        # Edit measurement (select tool)
        if self._editing_measurement is not None and self._edit_last_scene_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            scene_pos = self._scene_pos_from_event(event)
            delta = scene_pos - self._edit_last_scene_pos
            self._edit_last_scene_pos = scene_pos
            if self._editing_handle and self._editing_handle != "body":
                if hasattr(self._editing_measurement, "set_handle"):
                    self._editing_measurement.set_handle(self._editing_handle, scene_pos)
            else:
                if hasattr(self._editing_measurement, "move_item"):
                    self._editing_measurement.move_item(delta)
            self.measurementChanged.emit()
            self.viewport().update()
            event.accept()
            return

        if not self._dragging or not self._image:
            super().mouseMoveEvent(event)
            return

        pos = event.position()
        delta = pos - self._last_mouse_pos
        dx = delta.x()
        dy = delta.y()

        if self._drag_mode == "pan":
            self._last_mouse_pos = pos
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            h_before, v_before = hbar.value(), vbar.value()
            hbar.setValue(hbar.value() - int(dx))
            vbar.setValue(vbar.value() - int(dy))
            # If scrollbars didn't move (e.g. image fits in view), pan by translating the view.
            if hbar.value() == h_before and vbar.value() == v_before and (abs(dx) > 0 or abs(dy) > 0):
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
                self.translate(dx, dy)
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            event.accept()
            return

        if self._drag_mode == "zoom":
            self._last_mouse_pos = pos
            factor = 1.0 + (dy * -0.01)
            factor = max(0.9, min(1.1, factor))
            self.scale(factor, factor)
            self.zoomChanged.emit(self.current_zoom())
            event.accept()
            return

        if self._drag_mode == "wl":
            self._last_mouse_pos = pos
            sensitivity = max(0.1, self._image.window_width / 256.0)
            range_based = max(1.0, (self._image.max_value - self._image.min_value) / 512.0)
            sens = max(sensitivity, range_based * 0.25)

            new_ww = max(1.0, self._state.window_width + dx * sens)
            new_wc = self._state.window_center - dy * sens
            self._state.window_width = new_ww
            self._state.window_center = new_wc
            self._render_image()
            self.windowLevelChanged.emit(self._state.window_center, self._state.window_width)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._editing_measurement is not None and event.button() == Qt.MouseButton.LeftButton:
            self._editing_measurement = None
            self._editing_handle = None
            self._edit_last_scene_pos = None
            if self._tool == "select":
                self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().update()
            event.accept()
            return
        if self._dragging:
            self._dragging = False
            self._drag_mode = None
            # restore cursor for tool
            if self._tool == "pan":
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            elif self._tool == "select":
                self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            elif self._tool in MEASUREMENT_TOOLS:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            elif self._tool == "zoom":
                self.viewport().setCursor(Qt.CursorShape.SizeVerCursor)
            else:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._tool not in MEASUREMENT_TOOLS:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._image:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return

        # Ctrl+wheel = zoom. Plain wheel = slice scroll (if enabled), otherwise zoom.
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) or not self._wheel_scrolls_slices:
            factor = 1.15 if delta > 0 else (1 / 1.15)
            self.scale(factor, factor)
            self.zoomChanged.emit(self.current_zoom())
            event.accept()
            return

        # Slice scroll
        step = -1 if delta > 0 else 1  # wheel up = previous slice (common convention)
        self.sliceScrollRequested.emit(step)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected_measurements()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_active_measurement()
            self.viewport().update()
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:
        self._cursor_x = None
        self._cursor_y = None
        self._cursor_mod = None
        self._cursor_raw = None
        self.viewport().update()
        super().leaveEvent(event)

    # ---------- Overlays ----------

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not self._image or not self._overlays_visible:
            return

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(self._overlay_font)

        margin = 10
        line_h = 16
        w = self.viewport().width()
        h = self.viewport().height()

        def draw_block(lines: list[tuple[str, QColor]], x: int, y: int, align_right: bool = False):
            for i, (text, color) in enumerate(lines):
                painter.setPen(QPen(color))
                metrics = painter.fontMetrics()
                tw = metrics.horizontalAdvance(text)
                tx = x - tw if align_right else x
                ty = y + (i + 1) * line_h
                # shadow
                painter.setPen(QPen(QColor(0, 0, 0, 200)))
                painter.drawText(tx + 1, ty + 1, text)
                painter.setPen(QPen(color))
                painter.drawText(tx, ty, text)

        img = self._image
        # Top-left: patient / modality / description
        tl_lines: list[tuple[str, QColor]] = []
        name = (img.patient_name or "ANONYMIZED").upper()
        tl_lines.append((name, QColor(242, 196, 109)))
        mod_line = "  ".join([p for p in [img.modality, img.series_description or img.study_description] if p])
        if mod_line:
            tl_lines.append((mod_line, QColor(242, 196, 109)))
        if img.study_date:
            tl_lines.append((format_dicom_date(img.study_date), QColor(210, 190, 140)))
        draw_block(tl_lines, margin, margin)

        # Top-right: W/L
        tr_lines = [
            (f"WC: {self._state.window_center:.0f}", QColor(158, 226, 143)),
            (f"WW: {self._state.window_width:.0f}", QColor(158, 226, 143)),
        ]
        if self._state.invert:
            tr_lines.append(("INV", QColor(255, 200, 120)))
        if self._rotation:
            tr_lines.append((f"Rot: {self._rotation}°", QColor(200, 200, 160)))
        if self._flip_h or self._flip_v:
            flips = []
            if self._flip_h:
                flips.append("H")
            if self._flip_v:
                flips.append("V")
            tr_lines.append((f"Flip: {''.join(flips)}", QColor(200, 200, 160)))
        draw_block(tr_lines, w - margin, margin, align_right=True)

        # Bottom-left: zoom / size / spacing
        disp_rows, disp_cols = self._display_shape()
        bl_lines = [
            (f"Zoom: {self.current_zoom() * 100:.0f}%", QColor(143, 208, 240)),
            (f"{disp_cols} x {disp_rows}", QColor(143, 208, 240)),
        ]
        if img.pixel_spacing:
            sr, sc = img.pixel_spacing[0], img.pixel_spacing[1]
            if self._rotation % 180 != 0:
                sr, sc = sc, sr
            bl_lines.append((f"Px: {sr:.3f}\\{sc:.3f} mm", QColor(143, 208, 240)))
        if self._measurements:
            bl_lines.append((f"Measurements: {len(self._measurements)}", QColor(180, 220, 180)))
        bl_y_start = h - margin - len(bl_lines) * line_h - 4
        draw_block(bl_lines, margin, bl_y_start)

        # Bottom-right: cursor
        br_lines: list[tuple[str, QColor]] = []
        if self._cursor_x is not None and self._cursor_y is not None and self._cursor_mod is not None:
            label = "HU" if img.modality.upper() == "CT" else "Val"
            br_lines.append((f"X:{self._cursor_x} Y:{self._cursor_y}", QColor(216, 230, 200)))
            br_lines.append((f"{label}: {self._cursor_mod:.0f}", QColor(216, 230, 200)))
        br_y_start = h - margin - len(br_lines) * line_h - 4
        if br_lines:
            draw_block(br_lines, w - margin, br_y_start, align_right=True)

        # Orientation labels (L/R/A/P/S/I)
        try:
            from .dicom_loader import orientation_labels
            orient = orientation_labels(img.dataset)
        except Exception:
            orient = None
        if orient:
            painter.setFont(self._overlay_font)
            for key, (tx, ty) in {
                "left": (margin, h // 2),
                "right": (w - margin - painter.fontMetrics().horizontalAdvance(orient["right"]), h // 2),
                "top": ((w - painter.fontMetrics().horizontalAdvance(orient["top"])) // 2, margin + line_h),
                "bottom": ((w - painter.fontMetrics().horizontalAdvance(orient["bottom"])) // 2, h - margin - 4),
            }.items():
                t = orient[key]
                painter.setPen(QPen(QColor(0, 0, 0, 200)))
                painter.drawText(tx + 1, ty + 1, t)
                painter.setPen(QPen(QColor(120, 220, 255)))
                painter.drawText(tx, ty, t)

        # Tool hint
        tool_hints = {
            "select": "Select/Move: drag measurements to move, drag handles to resize/edit",
            "wl": "W/L: drag to adjust window/level",
            "pan": "Pan: drag to move image",
            "zoom": "Zoom: drag or Ctrl+wheel",
            "length": "Length: click two points to measure distance",
            "angle": "Angle: click three points (arm, vertex, arm)",
            "rect": "ROI Rect: click two corners for rectangle stats",
            "ellipse": "ROI Ellipse: click two corners for ellipse stats",
        }
        hint = tool_hints.get(self._tool)
        if hint:
            painter.setPen(QPen(QColor(180, 195, 210, 180)))
            painter.drawText(margin, h - margin + 2, hint)

        painter.end()

    def set_overlays_visible(self, visible: bool) -> None:
        self._overlays_visible = visible
        self.viewport().update()

    def overlays_visible(self) -> bool:
        return self._overlays_visible
