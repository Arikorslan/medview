"""Offscreen checks for fused pane labels and in-image annotations."""
import os
from pathlib import Path
import subprocess
import sys


def test_overlay_labels_slider_and_clickthrough_offscreen(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from medview.widgets.mpr_workstation import MPRWorkstation
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
img = QImage(320, 240, QImage.Format.Format_RGB32)
img.fill(QColor(120, 120, 120))

YELLOW = 'color: #ffea00'
WHITE = 'color: #ffffff'

for kind in (MPRWorkstation, SegmentationDialog):
    w = kind([])
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    for view in (w.axial, w.coronal, w.sagittal):
        if kind is MPRWorkstation:
            view.set_image(img, None, info='Slice 3/10', pos_text='Z=3')
        else:
            view.set_image(img, None, None, info='Axial slice 3/10')
    app.processEvents()
    for theme in ('dark', 'light'):
        w.apply_theme(theme)
        app.processEvents()
        for view in (w.axial, w.coronal, w.sagittal):
            view._overlay._place()
            assert YELLOW in view.title_label.styleSheet()
            for name in ('hint_label', 'pos_label', 'info_label'):
                label = getattr(view, name, None)
                if label is not None:
                    assert WHITE in label.styleSheet(), (kind, theme, name)
            for name in ('title_label', 'hint_label', 'info_label'):
                label = getattr(view, name)
                top_left = label.mapTo(view.image_label, QPoint(0, 0))
                rect = label.geometry()
                assert top_left.x() >= 0 and top_left.y() >= 0
                assert top_left.x() + rect.width() <= view.image_label.width(), (kind, name)
                assert top_left.y() + rect.height() <= view.image_label.height(), (kind, name)

    # Handler transparency: overlay must not steal image clicks.
    v = w.axial
    assert v._overlay.overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    if kind is SegmentationDialog:
        hits = []
        v.seedPicked.connect(lambda x, y: hits.append((x, y)))
        point = QPoint(v.image_label.width() // 2, v.image_label.height() // 2)
        QTest.mousePress(v.image_label, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        QTest.mouseRelease(v.image_label, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        app.processEvents()
        assert hits, 'seed click was intercepted'
        # Slider stays usable inside the image frame.
        assert v.slider.parent() is v.image_label
        assert v.image_label.rect().contains(v.slider.geometry())
        v.slider.setRange(0, 50)
        v.slider.setValue(0)
        app.processEvents()
        mid = QPoint(8, v.slider.height() // 2)
        QTest.mousePress(v.slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, mid)
        QTest.mouseMove(v.slider, QPoint(70, mid.y()))
        QTest.mouseRelease(v.slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(70, mid.y()))
        app.processEvents()
        assert v.slider.value() > 0, 'slider drag had no effect'
    w.close()
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=60)
