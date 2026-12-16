"""Adjust-size popup for slice views (width / height / aspect ratio).

Opened from a view's right-click menu. Two sliders set independent width and
height scale factors (percent of the fitted size), so an image whose aspect
ratio looks wrong in a derived view (e.g. a non-original MPR plane with
unreliable slice spacing, or a rescaled segmentation slice) can be stretched
or squashed back to the right proportions in real time.

The popup is non-modal and non-blocking (plain QWidget window, no nested event
loop) so it cannot freeze the UI the way blocking dialogs can.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QPoint, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

MIN_PERCENT = 25
MAX_PERCENT = 400
DEFAULT_PERCENT = 100


def _clamp_factor(value: float) -> float:
    try:
        v = float(value)
    except Exception:
        return 1.0
    if v != v:  # NaN
        return 1.0
    lo = MIN_PERCENT / 100.0
    hi = MAX_PERCENT / 100.0
    return max(lo, min(hi, v))


def _display_size(view):
    """Current on-screen image size (w, h) for a view, or None."""
    rect = getattr(view, "_display_rect", None)
    try:
        if rect is not None and len(rect) == 4:
            w, h = int(rect[2]), int(rect[3])
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    return None


def _apply_to_view(view, sx: float, sy: float) -> None:
    """Set width/height scale factors on a view and repaint it."""
    fn = getattr(view, "set_view_size_scale", None)
    if callable(fn):
        fn(sx, sy)
        return
    # Fallback for view classes without the helper.
    view._size_w = _clamp_factor(sx)
    view._size_h = _clamp_factor(sy)
    try:
        view._update_scaled()
    except Exception:
        pass


class ViewSizePopup(QWidget):
    """Small tool window with width and height sliders for one view."""

    def __init__(self, view, parent=None):
        super().__init__(
            parent if parent is not None else view.window(),
            Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint,
        )
        self.setObjectName("viewSizePopup")
        self.setWindowTitle("Adjust Size")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._view = view
        self._updating = False
        # Coalesce rapid slider changes into ~30 fps repaints so dragging the
        # sliders on a large image stays responsive.
        self._apply_timer = QTimer(self)
        self._apply_timer.setSingleShot(True)
        self._apply_timer.setInterval(30)
        self._apply_timer.timeout.connect(self._apply_now)
        self.setStyleSheet(
            "QWidget#viewSizePopup { background-color: #22262d; border: 1px solid #6b7686; }"
            "QLabel { color: #e6eaef; font-size: 11px; background: transparent; border: none; }"
            "QCheckBox { color: #e6eaef; font-size: 11px; background: transparent; border: none; }"
            "QSlider::groove:horizontal { height: 4px; background: #5e6875; border-radius: 2px; border: none; }"
            "QSlider::handle:horizontal { background: #f3f7fb; border: 2px solid #7fb2e8; width: 10px; margin: -5px 0; border-radius: 6px; }"
            "QPushButton { background: #3d4450; color: #e6eaef; border: 1px solid #6a7585; border-radius: 3px; padding: 3px 8px; font-size: 11px; }"
            "QPushButton:hover { background: #4a5260; border-color: #8ab7e6; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(5)

        # Header row: title + close button
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Adjust Size")
        title.setStyleSheet("color: #ffffff; font-weight: 700; font-size: 11px; border: none;")
        header.addWidget(title)
        header.addStretch(1)
        self.btn_close = QPushButton("\u2715")
        self.btn_close.setFixedSize(18, 18)
        self.btn_close.setToolTip("Close (Esc)")
        self.btn_close.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #c9d1dc; padding: 0; font-size: 11px; }"
            "QPushButton:hover { color: #ffffff; }"
        )
        self.btn_close.clicked.connect(self.close)
        header.addWidget(self.btn_close)
        root.addLayout(header)

        # Width slider row
        w_row = QHBoxLayout()
        w_row.setContentsMargins(0, 0, 0, 0)
        w_lbl = QLabel("Width")
        w_lbl.setFixedWidth(38)
        w_row.addWidget(w_lbl)
        self.width_slider = QSlider(Qt.Orientation.Horizontal)
        self.width_slider.setRange(MIN_PERCENT, MAX_PERCENT)
        self.width_slider.setValue(DEFAULT_PERCENT)
        self.width_slider.setFixedWidth(170)
        self.width_slider.setToolTip("Stretch or shrink the image horizontally")
        w_row.addWidget(self.width_slider, 1)
        self.width_value = QLabel(f"{DEFAULT_PERCENT}%")
        self.width_value.setFixedWidth(38)
        self.width_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        w_row.addWidget(self.width_value)
        root.addLayout(w_row)

        # Height slider row
        h_row = QHBoxLayout()
        h_row.setContentsMargins(0, 0, 0, 0)
        h_lbl = QLabel("Height")
        h_lbl.setFixedWidth(38)
        h_row.addWidget(h_lbl)
        self.height_slider = QSlider(Qt.Orientation.Horizontal)
        self.height_slider.setRange(MIN_PERCENT, MAX_PERCENT)
        self.height_slider.setValue(DEFAULT_PERCENT)
        self.height_slider.setFixedWidth(170)
        self.height_slider.setToolTip("Stretch or shrink the image vertically")
        h_row.addWidget(self.height_slider, 1)
        self.height_value = QLabel(f"{DEFAULT_PERCENT}%")
        self.height_value.setFixedWidth(38)
        self.height_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        h_row.addWidget(self.height_value)
        root.addLayout(h_row)

        # Aspect options
        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        self.chk_lock_aspect = QCheckBox("Keep aspect (move both together)")
        self.chk_lock_aspect.setChecked(False)
        self.chk_lock_aspect.setToolTip(
            "When ticked, the width and height sliders move together so the "
            "current aspect ratio is preserved. Untick to adjust width and "
            "height independently and fix a distorted aspect ratio."
        )
        opt_row.addWidget(self.chk_lock_aspect)
        root.addLayout(opt_row)

        # Readout + reset
        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        self.size_info = QLabel("")
        self.size_info.setStyleSheet("color: #aeb9c6; border: none;")
        foot.addWidget(self.size_info, 1)
        self.btn_reset = QPushButton("Reset 100%")
        self.btn_reset.setToolTip("Back to the fitted (default) size")
        self.btn_reset.clicked.connect(self.reset)
        foot.addWidget(self.btn_reset)
        root.addLayout(foot)

        self.width_slider.valueChanged.connect(self._on_width_changed)
        self.height_slider.valueChanged.connect(self._on_height_changed)
        self.sync_from_view()

    # ------------------------------------------------------------------ state
    def sync_from_view(self) -> None:
        """Load the view's current scale factors into the sliders."""
        self._last_applied = None
        self._updating = True
        try:
            sw = _clamp_factor(getattr(self._view, "_size_w", 1.0))
            sh = _clamp_factor(getattr(self._view, "_size_h", 1.0))
            self.width_slider.setValue(int(round(sw * 100)))
            self.height_slider.setValue(int(round(sh * 100)))
            self.width_value.setText(f"{int(round(sw * 100))}%")
            self.height_value.setText(f"{int(round(sh * 100))}%")
        finally:
            self._updating = False
        self._update_info()

    def reset(self) -> None:
        self._updating = True
        try:
            self.width_slider.setValue(DEFAULT_PERCENT)
            self.height_slider.setValue(DEFAULT_PERCENT)
            self.width_value.setText(f"{DEFAULT_PERCENT}%")
            self.height_value.setText(f"{DEFAULT_PERCENT}%")
        finally:
            self._updating = False
        self._apply_timer.stop()
        self._apply_now()

    def _scaled_partner(self, moved_value: int, old_moved: int, partner: int) -> int:
        """Partner slider value that keeps the current width:height ratio."""
        try:
            if old_moved <= 0:
                return partner
            partner_new = int(round(partner * (float(moved_value) / float(old_moved))))
        except Exception:
            return partner
        return max(MIN_PERCENT, min(MAX_PERCENT, partner_new))

    def _on_width_changed(self, value: int) -> None:
        if self._updating:
            return
        old_w = self._percent_shown(self.width_value)
        self.width_value.setText(f"{int(value)}%")
        if self.chk_lock_aspect.isChecked():
            h_new = self._scaled_partner(int(value), old_w, int(self.height_slider.value()))
            self._updating = True
            try:
                self.height_slider.setValue(h_new)
                self.height_value.setText(f"{h_new}%")
            finally:
                self._updating = False
        self._apply()

    def _on_height_changed(self, value: int) -> None:
        if self._updating:
            return
        old_h = self._percent_shown(self.height_value)
        self.height_value.setText(f"{int(value)}%")
        if self.chk_lock_aspect.isChecked():
            w_new = self._scaled_partner(int(value), old_h, int(self.width_slider.value()))
            self._updating = True
            try:
                self.width_slider.setValue(w_new)
                self.width_value.setText(f"{w_new}%")
            finally:
                self._updating = False
        self._apply()

    @staticmethod
    def _percent_shown(label) -> int:
        try:
            return int(str(label.text()).rstrip("%"))
        except Exception:
            return DEFAULT_PERCENT

    def _apply(self) -> None:
        # First change repaints immediately (responsive); rapid subsequent
        # changes are coalesced by the timer.
        if not self._apply_timer.isActive():
            self._apply_now()
            self._apply_timer.start()
        else:
            self._apply_timer.start()

    def _apply_now(self) -> None:
        sx = self.width_slider.value() / 100.0
        sy = self.height_slider.value() / 100.0
        if getattr(self, "_last_applied", None) == (sx, sy):
            self._update_info()
            return
        self._last_applied = (sx, sy)
        _apply_to_view(self._view, sx, sy)
        self._update_info()

    def flush(self) -> None:
        """Apply pending slider changes immediately."""
        self._apply_timer.stop()
        self._last_applied = None
        self._apply_now()

    def _update_info(self) -> None:
        size = _display_size(self._view)
        if size is None:
            self.size_info.setText("")
            return
        w, h = size
        ratio = (w / h) if h else 0.0
        self.size_info.setText(f"Shown {w} \u00d7 {h} px  ({ratio:.2f} : 1)")

    # ------------------------------------------------------------------ events
    def mousePressEvent(self, event):
        # Frameless window: drag anywhere on the background to move the popup.
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if getattr(self, "_drag_offset", None) is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        # Apply any queued change so the view matches the sliders on close, and
        # leave it as the user sized it (sliders reopen via sync_from_view()).
        try:
            self.flush()
        except Exception:
            pass
        super().closeEvent(event)


def position_popup_near(popup: QWidget, anchor: QPoint | None, fallback_view: QWidget | None = None) -> None:
    """Place the popup near the cursor / view corner, kept on the screen."""
    pos = anchor
    if pos is None and fallback_view is not None:
        try:
            pos = fallback_view.mapToGlobal(QPoint(max(0, fallback_view.width() - 260), 8))
        except Exception:
            pos = None
    if pos is None:
        return
    x = int(pos.x()) + 8
    y = int(pos.y()) + 8
    try:
        from PySide6.QtGui import QGuiApplication
        screen = QGuiApplication.screenAt(QPoint(int(pos.x()), int(pos.y())))
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            w = popup.sizeHint().width()
            h = popup.sizeHint().height()
            if x + w > geo.right():
                x = max(geo.left(), geo.right() - w)
            if y + h > geo.bottom():
                y = max(geo.top(), geo.bottom() - h)
    except Exception:
        pass
    popup.move(x, y)


def show_view_size_popup(view, anchor: QPoint | None = None) -> ViewSizePopup | None:
    """Open (or re-focus) the adjust-size popup for a view.

    Non-blocking: shows the tool window and returns immediately.
    """
    if view is None:
        return None
    try:
        popup = getattr(view, "_size_popup", None)
        if popup is None:
            popup = ViewSizePopup(view)
            view._size_popup = popup
            try:
                # Close the popup with its view.
                view.destroyed.connect(lambda *_a, p=popup: p.close())
            except Exception:
                pass
        popup.sync_from_view()
        popup.adjustSize()
        position_popup_near(popup, anchor, view)
        popup.show()
        popup.raise_()
        return popup
    except Exception:
        return None
