"""Regressions for segment naming, hover identity, and mask-clearing controls."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def test_segment_dropdown_and_hover_names_use_imported_labels(tmp_path):
    code = r'''
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.segmentation_model import SegmentDef, SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 6, 8)
dialog.volume = np.zeros(shape, dtype=np.float32)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.segments = {
    1: SegmentDef(label=1, name="liver"),
    4: SegmentDef(
        label=4,
        name="lung_lower_lobe_left",
        provenance={"model_id": "totalsegmentator_total"},
    ),
}
dialog.seg_model.labels[2, 3, 5] = 4
dialog._sync_segment_combo()
texts = [dialog.segment_combo.itemText(i) for i in range(dialog.segment_combo.count())]
assert any("Liver" in text and "ID 1" in text for text in texts), texts
assert any("Lung Lower Lobe Left" in text and "ID 4" in text for text in texts), texts

# Hover labels are opt-in, and the same patient voxel maps correctly from all
# three displayed planes, including the superior-to-inferior display flip.
assert not dialog.chk_show_segment_tooltips.isChecked()
assert dialog._segment_name_tooltip(dialog.axial, (5, 3)) is None
assert dialog._view_layout.vertical.toolTip() == "Drag the divider to resize the views"
assert "QToolTip" in app.styleSheet()
assert "color: #f8fafc" in app.styleSheet()
dialog.chk_show_segment_tooltips.setChecked(True)
assert all(
    splitter.toolTip() == ""
    and all(
        splitter.handle(index).toolTip() == ""
        for index in range(1, splitter.count())
    )
    for splitter in (dialog._view_layout.vertical, *dialog._view_layout.rows)
)
for view, size, index in (
    (dialog.axial, (8, 6), 2),
    (dialog.coronal, (8, 4), 3),
    (dialog.sagittal, (6, 4), 5),
):
    view._image_size = size
    view.slider.setRange(0, shape[0] - 1 if view is dialog.axial else (shape[1] - 1 if view is dialog.coronal else shape[2] - 1))
    view.slider.setValue(index)

assert "Lung Lower Lobe Left" in dialog._segment_name_tooltip(dialog.axial, (5, 3))
assert "Lung Lower Lobe Left" in dialog._segment_name_tooltip(dialog.coronal, (5, 1))
assert "Lung Lower Lobe Left" in dialog._segment_name_tooltip(dialog.sagittal, (3, 1))
assert "TotalSegmentator" in dialog._hover_tooltip_for_view(dialog.axial, (5, 3))
dialog.chk_show_segment_tooltips.setChecked(False)
assert dialog._segment_name_tooltip(dialog.axial, (5, 3)) is None
assert all(
    splitter.toolTip() == "Drag the divider to resize the views"
    and all(
        splitter.handle(index).toolTip() == "Drag the divider to resize the views"
        for index in range(1, splitter.count())
    )
    for splitter in (dialog._view_layout.vertical, *dialog._view_layout.rows)
)
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_cached_volume_is_installed_once_and_retains_initial_mask(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
shape = (4, 6, 8)
volume = np.zeros(shape, dtype=np.float32)
images = [
    SimpleNamespace(
        window_center=40.0,
        window_width=400.0,
        modality="CT",
        series_description="cached test",
        photometric="MONOCHROME2",
        voi_lut_function="LINEAR",
        dataset=None,
    )
    for _ in range(shape[0])
]
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=VolumeGeometry(shape=shape),
    spacing_row=1.0,
    spacing_col=1.0,
    spacing_slice=1.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=0.0,
    max_value=0.0,
)
initial_mask = np.zeros(shape, dtype=np.uint8)
initial_mask[1, 2, 3] = 1

refreshes = []
real_refresh = SegmentationDialog._refresh_all
def count_refresh(self, *args, **kwargs):
    refreshes.append(self)
    return real_refresh(self, *args, **kwargs)
SegmentationDialog._refresh_all = count_refresh

dialog = SegmentationDialog(
    [], standalone=False, defer_volume_build=True,
    prepared_volume=prepared, initial_mask=initial_mask,
)
assert dialog.volume is volume
assert dialog._prepared_volume is prepared
assert dialog.mask is initial_mask
assert refreshes == [dialog], refreshes
assert dialog._volume_prepare_task is None
dialog.shutdown_background()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_clear_current_and_all_masks_preserve_segment_definitions_and_are_undoable(tmp_path):
    code = r'''
import time
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.segmentation_model import SegmentDef, SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (3, 4, 5)
dialog.volume = np.zeros(shape, dtype=np.float32)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.segments[2] = SegmentDef(label=2, name="Spleen")
dialog.seg_model.labels[0, 1, 1] = 1
dialog.seg_model.labels[1, 2, 2] = 2
dialog.seg_model.labels[2, 3, 4] = 2
dialog.seg_model.active_label = 1
dialog.mask = (dialog.seg_model.labels == 1).astype(np.uint8)
dialog._sync_segment_combo()

def wait_for_tasks():
    deadline = time.time() + 30
    while time.time() < deadline:
        app.processEvents()
        tasks = list(getattr(dialog, "_background_tasks", []))
        if not tasks:
            app.processEvents()
            return
        time.sleep(0.003)
    raise AssertionError("background segmentation task did not finish")

dialog._clear_current_mask()
wait_for_tasks()
assert not np.any(dialog.seg_model.labels == 1)
assert np.count_nonzero(dialog.seg_model.labels == 2) == 2
assert not np.any(dialog.mask)
assert set(dialog.seg_model.segments) == {1, 2}
assert len(dialog._history) == 1

dialog._clear_all_masks(confirm=False)
wait_for_tasks()
assert not np.any(dialog.seg_model.labels)
assert not np.any(dialog.mask)
assert set(dialog.seg_model.segments) == {1, 2}
assert len(dialog._history) == 2

dialog._undo_mask()
wait_for_tasks()
assert not np.any(dialog.seg_model.labels == 1)
assert np.count_nonzero(dialog.seg_model.labels == 2) == 2

dialog._undo_mask()
wait_for_tasks()
assert np.count_nonzero(dialog.seg_model.labels == 1) == 1
assert np.count_nonzero(dialog.seg_model.labels == 2) == 2

dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code, timeout=240)
    assert result.returncode == 0, result.stderr[-5000:]
    assert "OK" in result.stdout
