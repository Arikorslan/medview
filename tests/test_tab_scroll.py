"""Offscreen regression test: tab-bar scroll arrows render in both themes."""
import os
from pathlib import Path
import subprocess
import sys


def test_tab_scroll_arrows_visible_in_both_themes(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtCore import QPoint
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QTabBar, QToolButton
from medview.main_window import MainWindow
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview.widgets.mpr_workstation import MPRWorkstation

app = QApplication([])


def scroll_button_contrast(window, bar):
    shot = window.grab().toImage()
    checked = 0
    for btn in bar.findChildren(QToolButton):
        if not btn.isVisible() or not btn.objectName().startswith("Scroll"):
            continue
        g = btn.mapTo(window, QPoint(0, 0))
        sub = shot.copy(g.x(), g.y(), btn.width(), btn.height())
        lightness = sorted(sub.pixelColor(x, y).lightness()
                           for y in range(sub.height()) for x in range(sub.width()))
        # A painted chevron means the button is not one flat background colour.
        assert lightness[-1] - lightness[0] > 40, (bar, btn.objectName())
        assert not btn.icon().isNull()
        checked += 1
    return checked


def check(window, set_theme):
    # Force overflow so this test checks arrows independently of default panel width.
    for bar in window.findChildren(QTabBar):
        if bar.isVisible():
            bar.setMaximumWidth(140)
    app.processEvents()
    seen = 0
    for theme in ("dark", "light", "dark"):
        set_theme(theme)
        app.processEvents()
        for bar in window.findChildren(QTabBar):
            seen += scroll_button_contrast(window, bar)
    assert seen > 0, window


win = MainWindow()
win.resize(1400, 850)
win.show()
win.rail_btn_browse.click()  # Compact layout starts with the browser collapsed.
app.processEvents()
check(win, lambda t: (setattr(win, "_theme", t), win._apply_style()))
win.close()

seg = SegmentationDialog([])
seg.resize(1200, 800)
seg.show()
seg.btn_toggle_left.click()
seg.btn_toggle_right.click()
app.processEvents()
check(seg, seg.apply_theme)
seg.close()

mpr = MPRWorkstation([])
mpr.resize(1300, 800)
mpr.show()
mpr.btn_toggle_panel.click()
app.processEvents()
check(mpr, mpr.apply_theme)
mpr.close()
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=90)
