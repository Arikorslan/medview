"""Exercise real Qt splitter dragging and maximize/restore in both workspaces."""
import os
from pathlib import Path
import subprocess
import sys


def test_viewports_drag_and_restore_offscreen(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from medview.widgets.mpr_workstation import MPRWorkstation
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
for kind in (MPRWorkstation, SegmentationDialog):
    w = kind([])
    w.resize(1600, 1000)
    w.show()
    app.processEvents()
    layout = w._view_layout
    def drag(splitter, delta):
        handle = splitter.handle(1)
        point = handle.rect().center()
        before = splitter.sizes()
        QTest.mousePress(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        QTest.mouseMove(handle, point + delta, 10)
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point + delta)
        app.processEvents()
        assert splitter.sizes() != before, (kind, before, splitter.sizes())
    drag(layout.rows[0], QPoint(70, 0))
    drag(layout.vertical, QPoint(0, 70))
    if len(layout.rows[1].sizes()) == 2:
        drag(layout.rows[1], QPoint(70, 0))
    sizes = (layout.vertical.sizes(), [r.sizes() for r in layout.rows])
    for view in (w.axial, w.coronal, w.sagittal):
        w._toggle_maximize(view)
        app.processEvents()
        assert view.isVisible()
        assert all(not v.isVisible() for v in (w.axial, w.coronal, w.sagittal) if v is not view)
        w._toggle_maximize(view)
        app.processEvents()
        assert w.axial.isVisible() and w.coronal.isVisible() and w.sagittal.isVisible()
        assert layout.vertical.sizes() == sizes[0], (layout.vertical.sizes(), sizes)
        assert [r.sizes() for r in layout.rows] == sizes[1]
    w.close()
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=40)
