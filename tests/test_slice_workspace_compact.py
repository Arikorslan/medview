"""Compact slice workspaces keep navigation and controls accessible."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_compact_layout_and_panel_menus(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from medview.main_window import MainWindow
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview.widgets.mpr_workstation import MPRWorkstation
app = QApplication([])
main = MainWindow()
main.resize(1600, 900)
main.show()
app.processEvents()
assert main.browser_dock.isHidden()
assert not main.center_tabs.tabBar().isVisible()
assert main.center_tabs.count() == 3
assert all("3D" not in main.center_tabs.tabText(i) for i in range(main.center_tabs.count()))
assert len(main.application_menu_button.menu().actions()) >= 5
assert len(main.measure_menu_button.menu().actions()) == 4
assert main.application_menu_button.toolTip()
assert main.viewport.width() * main.viewport.height() / (main.width() * main.height()) > 0.85
main.rail_btn_browse.click()
app.processEvents()
assert main.browser_dock.isVisible()
main.rail_btn_browse.click()
main.rail_btn_seg.click()
assert main.center_tabs.currentIndex() == 2

seg = SegmentationDialog([], standalone=False)
seg.resize(1500, 800)
seg.show()
app.processEvents()
assert seg._left_panel.isHidden() and seg._right_panel.isHidden()
assert seg._view_layout.width() * seg._view_layout.height() / (seg.width() * seg.height()) > 0.90
for button in (seg.btn_toggle_left, seg.btn_toggle_right, seg.btn_undo, seg.btn_redo):
    assert button.toolTip() and button.accessibleName() and not button.icon().isNull()
seg.btn_toggle_left.click()
seg.btn_toggle_right.click()
app.processEvents()
assert seg._left_panel.isVisible() and seg._right_panel.isVisible()
seg.btn_toggle_left.click()
seg.btn_toggle_right.click()

mpr = MPRWorkstation([], standalone=False)
mpr.resize(1024, 768)
mpr.show()
app.processEvents()
assert mpr.width() <= 1024
assert mpr._right_panel.isHidden()
assert not mpr.wl_menu_button.icon().isNull()
assert len(mpr.preset_menu_button.menu().actions()) == 4
mpr.btn_toggle_panel.click()
app.processEvents()
assert mpr._right_panel.isVisible()
mpr.btn_toggle_panel.click()
# The dropdown drives the same existing preset button and signal wiring.
hits = []
mpr.btn_preset_brain.clicked.connect(lambda: hits.append(True))
mpr.preset_menu_button.menu().actions()[0].trigger()
assert hits == [True]
seg.shutdown_background()
mpr.shutdown_background()
main.close(); seg.close(); mpr.close()
app.processEvents()
print('OK')
'''
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'ai_service')]))
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-5000:]
    assert 'OK' in result.stdout
