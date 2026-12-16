"""Animated startup splash screen for MedView.

A frameless splash shown while the application imports its heavy UI modules and
builds the main window. The heavy import runs on a worker thread so the splash
animation stays smooth on the GUI thread.

The splash follows the application's own light/dark theme: flat surfaces, the
same panel/status-bar colours and the same accent blue as the main window.
The animation is a cine sweep through real axial brain CT slices, drawn inside
a black viewport panel with the viewer's usual corner overlays.
"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import (
    QAbstractAnimation, QEasingCurve, QPointF, QPropertyAnimation, QRectF,
    Qt, QTimer,
)
from PySide6.QtGui import (
    QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap,
)
from PySide6.QtWidgets import QApplication, QWidget

_WIDTH = 660
_HEIGHT = 400
_RADIUS = 10

_RESOURCES = Path(__file__).resolve().parent / "resources"
_ATLAS_NAME = "splash_brain_ct.png"
_ATLAS_COLS = 8
_ATLAS_FRAMES = 32

# Colours lifted from the main window's stylesheets so the splash matches the
# application it is loading into.
_THEMES = {
    "light": {
        "bg": "#f5f7fa",
        "border": "#ccd7e3",
        "title": "#1f2a33",
        "subtitle": "#5f6f82",
        "message": "#415266",
        "percent": "#5f6f82",
        "divider": "#d3dbe5",
        "track": "#e3eaf2",
        "track_border": "#c8d5e3",
        "fill": "#4a90e2",
        "viewport_border": "#c8d5e3",
        "footer_bg": "#e7f3ee",
        "footer_border": "#b9d8ca",
        "footer_text": "#1f3b2f",
    },
    "dark": {
        "bg": "#2f333b",
        "border": "#596373",
        "title": "#e4e8ee",
        "subtitle": "#9aa3af",
        "message": "#c9d2dc",
        "percent": "#9aa3af",
        "divider": "#4a525d",
        "track": "#24282f",
        "track_border": "#596373",
        "fill": "#55789d",
        "viewport_border": "#596373",
        "footer_bg": "#3f6a5b",
        "footer_border": "#6fa48d",
        "footer_text": "#f2fbf8",
    },
}


class SplashScreen(QWidget):
    """Frameless theme-matched splash with an animated axial CT cine."""

    def __init__(self, icon_path=None, version: str = '', parent=None, theme: str = "light"):
        super().__init__(parent)
        flags = (
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setFixedSize(_WIDTH, _HEIGHT)
        self.setWindowTitle('MedView')

        self._version = str(version or '')
        self._theme_name = "dark" if str(theme).lower() == "dark" else "light"
        self._theme = {k: QColor(v) for k, v in _THEMES[self._theme_name].items()}
        self._icon = QPixmap(str(icon_path)) if icon_path else QPixmap()
        self._phase = 0.0          # animation clock (seconds)
        self._value = 0.03         # displayed progress (0..1)
        self._target = 0.05        # progress target; display eases toward it
        self._message = 'Starting'
        self._closing = False
        self._fade_anim: QPropertyAnimation | None = None

        # Panel layout (computed once; the window is fixed size).
        self._footer_h = 26.0
        self._panel = QRectF(22.0, 55.0, 264.0, 264.0)
        self._frame_side = int(self._panel.width() - 20.0)
        # Right column: wordmark block on top, progress block underneath,
        # together vertically centred on the CT panel.
        self._col_x = self._panel.right() + 26.0
        self._col_w = _WIDTH - self._col_x - 24.0
        self._block_h = 86.0 + 20.0 + 44.0   # branding block + gap + progress block
        self._top_y = self._panel.center().y() - self._block_h / 2.0
        self._bar_y = self._top_y + 86.0 + 20.0

        # Pre-scaled CT frames for the cine animation.
        self._frames: list[QImage] = []
        self._load_frames()

        # Cached monospace overlay font, matching the viewer viewport.
        self._overlay_font = QFont("Menlo")
        self._overlay_font.setStyleHint(QFont.StyleHint.Monospace)
        self._overlay_font.setPixelSize(10)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 fps
        self._timer.timeout.connect(self._tick)
        self._center_on_screen()

    # --------------------------------------------------------------- public API
    @property
    def progress(self) -> float:
        return self._value

    def set_theme(self, theme: str) -> None:
        name = "dark" if str(theme).lower() == "dark" else "light"
        if name != self._theme_name:
            self._theme_name = name
            self._theme = {k: QColor(v) for k, v in _THEMES[name].items()}
            self.update()

    def set_progress(self, target: float, message: str | None = None) -> None:
        """Set the progress target (0..1); the bar eases toward it smoothly."""
        try:
            self._target = max(0.0, min(1.0, float(target)))
        except Exception:
            pass
        if message is not None:
            self._message = str(message)

    @staticmethod
    def _fade_supported() -> bool:
        try:
            name = QApplication.platformName().lower()
        except Exception:
            return True
        return name not in ('offscreen', 'minimal', 'minimalegl')

    def finish(self) -> None:
        """Fade out and close once the main window is ready."""
        if self._closing:
            return
        self._closing = True
        self._target = 1.0
        self._timer.stop()
        try:
            self._value = 1.0
            self.update()
        except Exception:
            pass
        if not self._fade_supported():
            self.close()
            self.deleteLater()
            return
        anim = QPropertyAnimation(self, b'windowOpacity', self)
        anim.setDuration(260)
        anim.setStartValue(float(self.windowOpacity()))
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(self._close_after_fade)
        anim.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
        self._fade_anim = anim

    def _close_after_fade(self) -> None:
        self.close()
        self.deleteLater()

    # --------------------------------------------------------------- internals
    def _load_frames(self) -> None:
        """Slice the bundled brain-CT atlas into pre-scaled cine frames."""
        atlas_path = _RESOURCES / _ATLAS_NAME
        try:
            atlas = QImage(str(atlas_path))
            if atlas.isNull():
                return
            cell = atlas.height() // max(1, math.ceil(_ATLAS_FRAMES / _ATLAS_COLS))
            side = min(cell, atlas.width() // _ATLAS_COLS)
            if side <= 0:
                return
            side = min(side, cell)
            for i in range(_ATLAS_FRAMES):
                row, col = divmod(i, _ATLAS_COLS)
                x = col * side
                y = row * cell
                if x + side > atlas.width() or y + side > atlas.height():
                    break
                frame = atlas.copy(x, y, side, side)
                frame = frame.scaled(
                    self._frame_side, self._frame_side,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self._frames.append(frame)
        except Exception:
            self._frames = []

    def _slice_index(self) -> int:
        n = len(self._frames)
        if n <= 1:
            return 0
        # Ping-pong sweep: skull base -> vertex -> back, with eased ends.
        sweep = 5.0
        t = (self._phase % (2.0 * sweep)) / sweep
        frac = t if t <= 1.0 else 2.0 - t
        frac = 0.5 - 0.5 * math.cos(math.pi * frac)
        return int(round(frac * (n - 1)))

    def _center_on_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.move(geo.center().x() - self.width() // 2,
                  geo.center().y() - self.height() // 2)

    def _tick(self) -> None:
        self._phase += 0.016
        # Exponential easing toward the target; keeps creeping motion smooth.
        self._value += (self._target - self._value) * 0.055
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._center_on_screen()
        if not self._timer.isActive():
            self._timer.start()
        # Soft fade-in where the platform supports window opacity.
        if self._fade_supported():
            try:
                anim = QPropertyAnimation(self, b'windowOpacity', self)
                anim.setDuration(220)
                anim.setStartValue(0.0)
                anim.setEndValue(1.0)
                anim.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
                self._fade_in = anim
            except Exception:
                pass

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        t = self._theme
        w, h = self.width(), self.height()

        # Rounded window shape.
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), _RADIUS, _RADIUS)
        painter.setClipPath(shape)

        # Flat application surface.
        painter.fillRect(self.rect(), t['bg'])

        self._paint_status_bar(painter, w, h)
        self._paint_viewport(painter)
        self._paint_branding(painter, w)
        self._paint_progress(painter, w)

        # Window border.
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(t['border'], 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), _RADIUS, _RADIUS)
        painter.end()

    def _paint_status_bar(self, painter: QPainter, w: int, h: int) -> None:
        """Footer strip echoing the main window's green QStatusBar."""
        t = self._theme
        fh = self._footer_h
        top = h - fh
        painter.fillRect(QRectF(0.0, top, w, fh), t['footer_bg'])
        painter.setPen(QPen(t['footer_border'], 1.0))
        painter.drawLine(QPointF(0.0, top + 0.5), QPointF(w, top + 0.5))
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(t['footer_text'])
        painter.drawText(QRectF(14.0, top + 1.0, w - 28.0, fh - 2.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         'Research prototype  ·  Not for clinical use')
        if self._version:
            painter.drawText(QRectF(14.0, top + 1.0, w - 28.0, fh - 2.0),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f'v{self._version}')

    def _paint_viewport(self, painter: QPainter) -> None:
        """Black viewer panel with the animated axial brain CT slice."""
        t = self._theme
        panel = self._panel
        path = QPainterPath()
        path.addRoundedRect(panel, 6.0, 6.0)
        painter.save()
        painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
        painter.fillRect(panel, QColor('#000000'))

        idx = self._slice_index()
        n = len(self._frames)
        if n > 0:
            frame = self._frames[idx]
            ix = panel.left() + (panel.width() - frame.width()) / 2.0
            iy = panel.top() + (panel.height() - frame.height()) / 2.0
            painter.drawImage(QPointF(ix, iy), frame)
        else:
            # Minimal fallback when the atlas resource is unavailable.
            cx = panel.center().x()
            cy = panel.center().y()
            painter.setPen(QPen(QColor(120, 220, 255, 140), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), 84.0, 100.0)
            painter.drawLine(QPointF(cx, cy - 116.0), QPointF(cx, cy + 116.0))

        self._paint_overlays(painter, panel, idx, n)
        painter.restore()

        painter.setPen(QPen(t['viewport_border'], 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(panel.adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)

    def _paint_overlays(self, painter: QPainter, panel: QRectF, idx: int, n: int) -> None:
        """Viewport-style corner overlays (same colours/font as the viewer)."""
        painter.setFont(self._overlay_font)
        metrics = QFontMetricsF(self._overlay_font)
        line_h = metrics.height() + 1.0
        m = 8.0

        def draw_block(lines, x, y, align_right=False):
            for i, (text, color) in enumerate(lines):
                tw = metrics.horizontalAdvance(text)
                tx = x - tw if align_right else x
                ty = y + (i + 1) * line_h
                painter.setPen(QPen(QColor(0, 0, 0, 200)))
                painter.drawText(QPointF(tx + 1.0, ty + 1.0), text)
                painter.setPen(QPen(color))
                painter.drawText(QPointF(tx, ty), text)

        draw_block(
            [("CT  BRAIN", QColor(242, 196, 109)),
             ("AXIAL", QColor(210, 190, 140))],
            panel.left() + m, panel.top() + m,
        )
        draw_block(
            [("WC: 40", QColor(158, 226, 143)),
             ("WW: 80", QColor(158, 226, 143))],
            panel.right() - m, panel.top() + m, align_right=True,
        )
        bottom_lines = [("0.98 mm", QColor(143, 208, 240))]
        if n > 0:
            bottom_lines.insert(0, (f"SLICE {idx + 1} / {n}", QColor(143, 208, 240)))
        bottom_y = panel.bottom() - m - len(bottom_lines) * line_h - 2.0
        draw_block(bottom_lines, panel.left() + m, bottom_y)

        # Orientation letters, like the 2D viewport. A/P sit above the corner
        # text blocks so they never collide with the slice counter.
        orient_color = QColor(120, 220, 255)
        cy = panel.center().y() - line_h / 2.0
        for text, tx, ty in (
            ("A", panel.center().x() - metrics.horizontalAdvance("A") / 2.0, panel.top() + m),
            ("P", panel.center().x() - metrics.horizontalAdvance("P") / 2.0,
             panel.bottom() - m - len(bottom_lines) * line_h - line_h - 4.0),
        ):
            painter.setPen(QPen(QColor(0, 0, 0, 200)))
            painter.drawText(QPointF(tx + 1.0, ty + line_h + 1.0), text)
            painter.setPen(QPen(orient_color))
            painter.drawText(QPointF(tx, ty + line_h), text)
        for text, tx in (("R", panel.left() + m), ("L", panel.right() - m - metrics.horizontalAdvance("L"))):
            painter.setPen(QPen(QColor(0, 0, 0, 200)))
            painter.drawText(QPointF(tx + 1.0, cy + line_h + 1.0), text)
            painter.setPen(QPen(orient_color))
            painter.drawText(QPointF(tx, cy + line_h), text)

    def _paint_branding(self, painter: QPainter, w: int) -> None:
        t = self._theme
        col_x = self._col_x
        col_w = self._col_w
        top_y = self._top_y

        tx0 = col_x
        if not self._icon.isNull():
            icon = self._icon.scaled(
                46, 46,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(int(col_x), int(top_y), icon)
            tx0 = col_x + 58.0

        title_font = QFont(self.font())
        title_font.setPixelSize(34)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(t['title'])
        painter.drawText(QRectF(tx0, top_y - 3.0, w - tx0 - 16.0, 52.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         'MedView')

        sub_font = QFont(self.font())
        sub_font.setPixelSize(12)
        painter.setFont(sub_font)
        painter.setPen(t['subtitle'])
        painter.drawText(QRectF(col_x, top_y + 52.0, col_w, 20.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         'DICOM Viewer  &  Analysis')

        div_y = top_y + 86.0
        painter.setPen(QPen(t['divider'], 1.0))
        painter.drawLine(QPointF(col_x, div_y), QPointF(col_x + col_w, div_y))

    def _paint_progress(self, painter: QPainter, w: int) -> None:
        t = self._theme
        col_x = self._col_x
        col_w = self._col_w
        bar_y = self._bar_y
        bar_h = 6.0

        track = QRectF(col_x, bar_y, col_w, bar_h)
        track_path = QPainterPath()
        track_path.addRoundedRect(track, bar_h / 2.0, bar_h / 2.0)
        painter.fillPath(track_path, t['track'])
        painter.setPen(QPen(t['track_border'], 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(track.adjusted(0.5, 0.5, -0.5, -0.5), bar_h / 2.0, bar_h / 2.0)

        value = max(0.0, min(1.0, self._value))
        if value > 0.01:
            fw = max(bar_h, col_w * value)
            fill_path = QPainterPath()
            fill_path.addRoundedRect(QRectF(col_x, bar_y, fw, bar_h), bar_h / 2.0, bar_h / 2.0)
            painter.fillPath(fill_path, t['fill'])

        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(t['message'])
        dots = '.' * (1 + int(self._phase * 2.2) % 3)
        painter.drawText(QRectF(col_x, bar_y + 14.0, col_w - 54.0, 18.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         f'{self._message}{dots}')
        painter.setPen(t['percent'])
        painter.drawText(QRectF(col_x + col_w - 50.0, bar_y + 14.0, 50.0, 18.0),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                         f'{int(round(value * 100))}%')
