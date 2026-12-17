"""Tests for the right-click "Adjust Size" control in MPR and segmentation views.

Derived (non-original) views such as oblique MPR or rescaled segmentation
slices can display with a distorted aspect ratio. Each slice view now offers a
right-click "Adjust Size…" action that opens a non-blocking popup with width
and height sliders (25–400 %, optional aspect lock) to stretch the image live.
Rotation regressions cover the confirmation choice, scale-preserving turns,
flips, preference persistence, and keeping non-uniform sizing manual.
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


def test_composited_mask_stays_registered_at_different_pane_sizes(tmp_path):
    """Base pixels and mask overlay must share the same display transform."""
    code = r'''
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QColor
from medview.widgets.segmentation_dialog import SegmentationDialog, _MaskSliceView

app = QApplication([])

class _RenderHarness:
    _compose_multi = SegmentationDialog._compose_multi
    _mask_contour = SegmentationDialog._mask_contour
    mask = None
    seg_model = None
    _invert = False
    _wc = 0.0
    _ww = 255.0
    def _overlay_mode(self): return "Fill only"
    def _active_overlay_rgb(self): return (255, 0, 255)

# Distinct volume matrices and axial/coronal/sagittal pane aspect ratios
# exercise each voxel-to-slice orientation without assuming fixed dimensions.
cases = [
    ((7, 63, 127), ((640, 360), (360, 640), (820, 420))),
    ((9, 111, 59), ((360, 640), (820, 420), (540, 360))),
    ((5, 47, 203), ((820, 420), (540, 360), (360, 640))),
]
for shape_zyx, pane_sizes in cases:
    zdim, ydim, xdim = shape_zyx
    volume = np.full(shape_zyx, 100.0, dtype=np.float32)
    mask = np.zeros(shape_zyx, dtype=np.uint8)
    z0, z1 = max(1, zdim // 3), max(2, (2 * zdim) // 3)
    y0, y1 = ydim // 3, max(ydim // 3 + 2, (2 * ydim) // 3)
    x0, x1 = xdim // 3, max(xdim // 3 + 2, (2 * xdim) // 3)
    mask[z0:z1, y0:y1, x0:x1] = 1

    y_index = (y0 + y1 - 1) // 2
    x_index = (x0 + x1 - 1) // 2
    slices = [
        ("axial", (z0 + z1 - 1) // 2, volume[(z0 + z1 - 1) // 2],
         mask[(z0 + z1 - 1) // 2], pane_sizes[0]),
        ("coronal", y_index, volume[::-1, y_index, :],
         mask[::-1, y_index, :], pane_sizes[1]),
        ("sagittal", x_index, volume[::-1, :, x_index],
         mask[::-1, :, x_index], pane_sizes[2]),
    ]

    harness = _RenderHarness()
    harness.mask = mask
    for axis, index, base_slice, mask_slice, pane_size in slices:
        composed = harness._compose_multi(base_slice, index, axis, 1.0)
        height, width = base_slice.shape
        assert composed.width() == width and composed.height() == height
        ys, xs = np.where(mask_slice > 0)
        assert len(xs) > 0, (shape_zyx, axis)
        source_x = (float(xs.min()) + float(xs.max())) / 2.0
        source_y = (float(ys.min()) + float(ys.max())) / 2.0

        view = _MaskSliceView(axis, QColor(0, 220, 255))
        view.resize(*pane_size)
        view.show()
        view.set_image(composed)
        app.processEvents()

        # Manual aspect adjustment and pane resizing must transform the full
        # image+mask composite together, not scale the mask independently.
        for factors in ((1.0, 1.0), (1.35, 0.8)):
            view.set_view_size_scale(*factors)
            app.processEvents()
            xoff, yoff, disp_w, disp_h = view._display_rect
            pixmap = view.image_label.pixmap()
            assert pixmap is not None and not pixmap.isNull()
            displayed = pixmap.toImage()

            dx = int(round(xoff + (source_x + 0.5) * disp_w / width))
            dy = int(round(yoff + (source_y + 0.5) * disp_h / height))
            inside = displayed.pixelColor(dx, dy)
            assert inside.red() > 180 and inside.blue() > 180 and inside.green() < 80, (shape_zyx, axis, pane_size, factors, dx, dy, inside.name())

            bg_x = max(1, int(round(xoff + 0.1 * disp_w)))
            bg_y = max(1, int(round(yoff + 0.1 * disp_h)))
            background = displayed.pixelColor(bg_x, bg_y)
            assert abs(background.red() - background.green()) <= 3, (shape_zyx, axis, pane_size, factors, bg_x, bg_y, background.name())

        view.close()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_segmentation_rotation_prompt_scale_and_manual_size(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtGui import QImage, QColor, QPixmap
from medview.widgets.segmentation_dialog import (
    _MaskSliceView,
    ROTATION_BEHAVIOR_ASK,
)

app = QApplication([])
img = QImage(600, 300, QImage.Format.Format_RGB32)
img.fill(QColor(90, 110, 130))
view = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
view.resize(800, 600); view.show(); app.processEvents()
view.set_image(img, 10, 10, "Axial slice"); app.processEvents()
view._dialog = type("Prefs", (), {"_rotation_behavior": ROTATION_BEHAVIOR_ASK})()

# The default Ask choice presents the Yes/No decision. No applies the agreed
# physical-proportion and same-displayed-scale behavior.
prompt_calls = []
def answer_no(parent, title, text, buttons, default):
    prompt_calls.append((title, text, buttons, default))
    return QMessageBox.StandardButton.No
QMessageBox.question = staticmethod(answer_no)
base_scale = view._display_rect[2] / view._transformed_image_size[0]
assert view._size_w == 1.0 and view._size_h == 1.0
assert view._apply_view_transform(rotate_delta=90)
assert len(prompt_calls) == 1
assert "Maintain the current image dimensions and aspect ratio?" in prompt_calls[0][1]
assert "physical voxel proportions" in prompt_calls[0][1]
assert prompt_calls[0][3] == QMessageBox.StandardButton.No
assert view._transformed_image_size == (300, 600)
rotated_scale = view._display_rect[2] / view._transformed_image_size[0]
assert abs(rotated_scale - base_scale) < 0.02, (base_scale, rotated_scale)
assert view._zoom_factor > 1.0

# Flips do not prompt, do not change the fitted scale, and do not resize the
# image. They do toggle the requested transform state.
rect_before_flip = view._display_rect
zoom_before_flip = view._zoom_factor
assert view._apply_view_transform(flip_h=True)
assert view._view_flip_h is True
assert view._display_rect == rect_before_flip
assert view._zoom_factor == zoom_before_flip
assert view._apply_view_transform(flip_v=True)
assert view._view_flip_v is True
assert view._display_rect == rect_before_flip
assert len(prompt_calls) == 1

# Verify the flip transforms move source pixels to their expected corners.
probe_img = QImage(2, 2, QImage.Format.Format_RGB32)
probe_img.setPixelColor(0, 0, QColor("red"))
probe_img.setPixelColor(1, 0, QColor("green"))
probe_img.setPixelColor(0, 1, QColor("blue"))
probe_img.setPixelColor(1, 1, QColor("yellow"))
probe_view = _MaskSliceView("Flip probe", QColor(0, 220, 255))
probe_pixmap = QPixmap.fromImage(probe_img)
for flip_h, flip_v, expected in (
    (False, False, "#ff0000"),
    (True, False, "#008000"),
    (False, True, "#0000ff"),
    (True, True, "#ffff00"),
):
    probe_view._view_flip_h = flip_h
    probe_view._view_flip_v = flip_v
    transformed, _, _ = probe_view._transformed_pixmap_and_crosshair(probe_pixmap)
    assert transformed.toImage().pixelColor(0, 0).name() == expected
probe_view.close()

# The physical-scale setting can be used without a prompt and must not drift
# over a complete set of quarter-turns.
view._dialog._rotation_behavior = "physical"
for _ in range(3):
    assert view._apply_view_transform(rotate_delta=90)
    current_scale = view._display_rect[2] / view._transformed_image_size[0]
    assert abs(current_scale - base_scale) < 0.02, (base_scale, current_scale)
assert view._view_rotation == 0
assert len(prompt_calls) == 1

# Width/height distortion is absent until explicitly requested through the
# manual size API, then the chosen factors are retained on the view.
rect_before_manual = view._display_rect
view.set_view_size_scale(1.5, 0.75); app.processEvents()
assert abs(view._size_w - 1.5) < 1e-6 and abs(view._size_h - 0.75) < 1e-6
assert abs(view._display_rect[2] - round(rect_before_manual[2] * 1.5)) <= 2
assert abs(view._display_rect[3] - round(rect_before_manual[3] * 0.75)) <= 2

# Yes is the alternate behavior: keep the current sizing factors/zoom without
# applying the automatic physical-scale correction.
zoom_before_yes = view._zoom_factor
size_before_yes = (view._size_w, view._size_h)
view._dialog._rotation_behavior = ROTATION_BEHAVIOR_ASK
def answer_yes(parent, title, text, buttons, default):
    return QMessageBox.StandardButton.Yes
QMessageBox.question = staticmethod(answer_yes)
assert view._apply_view_transform(rotate_delta=-90)
assert view._zoom_factor == zoom_before_yes
assert (view._size_w, view._size_h) == size_before_yes
assert view._image_size == (600, 300)
view.close(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_rotation_settings_are_persisted_and_exposed_in_settings_panel(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings
from medview.main_window import MainWindow

app = QApplication([])
settings = QSettings("MedView", "MedView")
settings.clear(); settings.sync()

window = MainWindow()
assert window.rotation_behavior_combo.currentData() == "ask"
window.rotation_behavior_combo.setCurrentIndex(
    window.rotation_behavior_combo.findData("physical")
)
assert window._rotation_behavior == "physical"
assert settings.value("segmentation/rotation_behavior") == "physical"
window.close(); app.processEvents()

reopened = MainWindow()
assert reopened.rotation_behavior_combo.currentData() == "physical"
assert reopened._rotation_behavior == "physical"
reopened.close(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout
