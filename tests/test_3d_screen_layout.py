"""Small-screen regression for the four-panel 3D window (CPU/offscreen)."""
import os
import subprocess
import sys
from pathlib import Path


def test_slicer_fits_available_screen_and_keeps_controls_accessible():
    script = r'''
from PySide6.QtWidgets import QApplication, QScrollArea
import medview.widgets.volume_view as volume
volume._VTK_OK = False
from medview.widgets.slicer3d_window import Slicer3DWindow
app = QApplication([])
w = Slicer3DWindow([])
w.show()
app.processEvents()
app.processEvents()
screen = w.screen().availableGeometry()
assert w.width() <= screen.width() and w.height() <= screen.height()
assert w.minimumSizeHint().height() <= 600
areas = w.findChildren(QScrollArea)
assert len(areas) >= 5
assert any(area.horizontalScrollBar().maximum() > 0 for area in areas)
assert w.btn_load_organs.parent() is not None
assert w.btn_open_threejs.parent() is not None
w.close()
app.processEvents()
'''
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    root = Path(__file__).resolve().parents[1]
    env['PYTHONPATH'] = os.pathsep.join((str(root), str(root / 'ai_service'), env.get('PYTHONPATH', '')))
    subprocess.run([sys.executable, '-c', script], cwd=root, env=env, check=True, timeout=40)
