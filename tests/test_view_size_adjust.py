"""Tests for the right-click "Adjust Size" control in MPR and segmentation views.

Derived (non-original) views such as oblique MPR or rescaled segmentation
slices can display with a distorted aspect ratio. Each slice view now offers a
right-click "Adjust Size…" action that opens a non-blocking popup with width
and height sliders (25–400 %, optional aspect lock) to stretch the image live.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _run_offscreen(tmp_path: Path, code: str) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_view_size_scale_changes_display_rect_for_all_view_classes(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from medview.widgets.mpr_workstation import MPRViewport
from medview.widgets.segmentation_dialog import _MaskSliceView
from medview.widgets.mpr_dialog import _SliceView
from medview.widgets.slicer3d_window import _InteractiveSliceView

app = QApplication([])
img = QImage(300, 120, QImage.Format.Format_RGB32)
img.fill(QColor(90, 110, 130))

def w_of(view):
    return view._display_rect[2]

def h_of(view):
    return view._display_rect[3]

views = []
v1 = MPRViewport("Axial", QColor(0, 220, 255), "axial"); v1.resize(600, 400); v1.show(); app.processEvents()
v1.set_image(img, (0.5, 0.5)); app.processEvents(); views.append(v1)
v2 = _MaskSliceView("Axial (Z)", QColor(0, 220, 255)); v2.resize(600, 400); v2.show(); app.processEvents()
v2.set_image(img, 10, 10, "Axial"); app.processEvents(); views.append(v2)
v3 = _SliceView("Axial", QColor(0, 220, 255)); v3.resize(600, 400); v3.show(); app.processEvents()
v3.set_image(img, 10, 10, "info"); app.processEvents(); views.append(v3)
v4 = _InteractiveSliceView("Axial (Z)", QColor(0, 220, 255), "axial"); v4.resize(600, 400); v4.show(); app.processEvents()
v4.set_image(img, 10, 10, "info"); app.processEvents(); views.append(v4)

for v in views:
    base_w, base_h = w_of(v), h_of(v)
    assert base_w > 50 and base_h > 50, (type(v).__name__, v._display_rect)
    # Wider by 50 %
    v.set_view_size_scale(1.5, 1.0); app.processEvents()
    assert abs(w_of(v) - round(base_w * 1.5)) <= 2, (type(v).__name__, base_w, w_of(v))
    assert abs(h_of(v) - base_h) <= 2, (type(v).__name__, base_h, h_of(v))
    # Taller by 25 % on top of it
    v.set_view_size_scale(1.5, 1.25); app.processEvents()
    assert abs(h_of(v) - round(base_h * 1.25)) <= 2, (type(v).__name__, base_h, h_of(v))
    # Reset returns exactly to the fitted size
    v.reset_view_size(); app.processEvents()
    assert abs(w_of(v) - base_w) <= 1 and abs(h_of(v) - base_h) <= 1, (type(v).__name__, v._display_rect)
    assert v._size_w == 1.0 and v._size_h == 1.0

print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_size_popup_sliders_aspect_lock_and_reset(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtCore import QPoint
from medview.widgets.mpr_workstation import MPRViewport
from medview.widgets.view_size_popup import show_view_size_popup, MIN_PERCENT, MAX_PERCENT, DEFAULT_PERCENT

app = QApplication([])
img = QImage(320, 160, QImage.Format.Format_RGB32)
img.fill(QColor(90, 110, 130))
v = MPRViewport("Oblique", QColor(255, 140, 200), "oblique")
v.resize(640, 480); v.show(); app.processEvents()
v.set_image(img, (0.5, 0.5)); app.processEvents()
base_w, base_h = v._display_rect[2], v._display_rect[3]

p = show_view_size_popup(v, QPoint(100, 100))
assert p is not None and p.isVisible()
assert p.width_slider.value() == DEFAULT_PERCENT and p.height_slider.value() == DEFAULT_PERCENT
assert p.width_slider.minimum() == MIN_PERCENT and p.width_slider.maximum() == MAX_PERCENT

# Non-blocking: show_view_size_popup returns while the popup is still open.
assert p.isVisible()

# Width slider stretches width only and updates the view.
p.width_slider.setValue(150); p.flush(); app.processEvents()
assert abs(v._size_w - 1.5) < 1e-6 and abs(v._size_h - 1.0) < 1e-6
assert abs(v._display_rect[2] - round(base_w * 1.5)) <= 2
assert "px" in p.size_info.text() and ":" in p.size_info.text()

# Height slider is independent while aspect lock is off.
p.height_slider.setValue(75); p.flush(); app.processEvents()
assert abs(v._size_h - 0.75) < 1e-6
assert abs(v._display_rect[3] - round(base_h * 0.75)) <= 2

# Aspect lock: moving one slider scales the partner proportionally from the
# current width:height pair (1.5 : 0.75 -> moving width to 200% gives 100%).
p.chk_lock_aspect.setChecked(True)
p.width_slider.setValue(200); p.flush(); app.processEvents()
assert p.height_slider.value() == 100, p.height_slider.value()
assert abs(v._size_w - 2.0) < 1e-6 and abs(v._size_h - 1.0) < 1e-6

# Reset returns everything to 100 % and the fitted size.
p.reset(); app.processEvents()
assert p.width_slider.value() == 100 and p.height_slider.value() == 100
assert v._size_w == 1.0 and v._size_h == 1.0
assert abs(v._display_rect[2] - base_w) <= 1 and abs(v._display_rect[3] - base_h) <= 1
p.close(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_right_click_context_menus_offer_adjust_size(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtCore import QPoint
from medview.widgets.mpr_workstation import MPRViewport
from medview.widgets.segmentation_dialog import _MaskSliceView

app = QApplication([])
img = QImage(320, 160, QImage.Format.Format_RGB32)
img.fill(QColor(90, 110, 130))

# MPR view: menu contains Adjust Size… and Reset Size (100%).
v = MPRViewport("Oblique", QColor(255, 140, 200), "oblique")
v.resize(640, 480); v.show(); app.processEvents()
v.set_image(img, (0.5, 0.5)); app.processEvents()
v._ctx_global_pos = QPoint(200, 200)
v._show_context_menu(); app.processEvents()
assert v._context_menu_open
texts = [a.text() for a in v._context_menu.actions()]
assert "Adjust Size\u2026" in texts, texts
assert "Reset Size (100%)" in texts, texts
# Reset action is disabled at 100 %.
actions = {a.text(): a for a in v._context_menu.actions()}
assert not actions["Reset Size (100%)"].isEnabled()
# Triggering Adjust Size opens the popup for this view.
actions["Adjust Size\u2026"].trigger(); app.processEvents()
assert getattr(v, "_size_popup", None) is not None and v._size_popup.isVisible()
v._size_popup.width_slider.setValue(130); v._size_popup.flush(); app.processEvents()
v._size_popup.close()
v._context_menu.close(); app.processEvents()

# Menu now offers an enabled reset, which restores 100 %.
v._context_menu_open = False; v._context_menu_last_close = 0.0
v._show_context_menu(); app.processEvents()
actions = {a.text(): a for a in v._context_menu.actions()}
assert actions["Reset Size (100%)"].isEnabled()
actions["Reset Size (100%)"].trigger(); app.processEvents()
assert v._size_w == 1.0 and v._size_h == 1.0
v._context_menu.close(); app.processEvents()

# Segmentation view: existing transform menu gains the same entries.
s = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
s.resize(640, 480); s.show(); app.processEvents()
s._plane = "axial"
s.set_image(img, 10, 10, "Axial slice 1/10"); app.processEvents()
s._ctx_global_pos = QPoint(200, 200)
s._show_context_menu(QPoint(200, 200), None); app.processEvents()
texts = [a.text() for a in s._context_menu.actions() if a.text()]
assert "Rotate 90\u00b0 CW" in texts, texts          # existing actions kept
assert "Adjust Size\u2026" in texts, texts
assert "Reset Size (100%)" in texts, texts
actions = {a.text(): a for a in s._context_menu.actions()}
actions["Adjust Size\u2026"].trigger(); app.processEvents()
assert getattr(s, "_size_popup", None) is not None and s._size_popup.isVisible()
s._size_popup.height_slider.setValue(140); s._size_popup.flush(); app.processEvents()
assert abs(s._size_h - 1.4) < 1e-6
s._size_popup.reset(); app.processEvents()
assert s._size_w == 1.0 and s._size_h == 1.0
s._size_popup.close(); s._context_menu.close(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_edge_click_mapping_stays_correct_after_stretch(tmp_path):
    """Pixel picking/crosshair mapping must follow the stretched display rect."""
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtCore import QPoint
from medview.widgets.segmentation_dialog import _MaskSliceView

app = QApplication([])
img = QImage(200, 100, QImage.Format.Format_RGB32)
img.fill(QColor(50, 50, 50))
s = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
s.resize(600, 400); s.show(); app.processEvents()
s._plane = "axial"
s.set_image(img, 10, 10, "Axial"); app.processEvents()
s.set_view_size_scale(1.5, 1.0); app.processEvents()
xoff, yoff, dw, dh = s._display_rect
# Centre of displayed image maps to the centre of the source image.
cx, cy = xoff + dw // 2, yoff + dh // 2

class _Ev:
    def position(self):
        class _P:
            def __init__(self, x, y): self._x, self._y = x, y
            def toPoint(self):
                class _Pt:
                    def __init__(self, x, y): self._x, self._y = x, y
                    def x(self): return self._x
                    def y(self): return self._y
                return _Pt(self._x, self._y)
        return _P(cx, cy)

pt = s._image_point(_Ev())
assert pt is not None, pt
assert abs(pt[0] - 100) <= 2 and abs(pt[1] - 50) <= 2, pt
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout
