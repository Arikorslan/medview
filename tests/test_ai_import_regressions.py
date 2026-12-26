from __future__ import annotations

from pathlib import Path

from test_medical_grade_fixes import _FAKE_SERIES_CODE, _run_offscreen


def test_imported_local_ai_mask_colors_only_its_voxels_in_the_slice_overlay(tmp_path: Path):
    code = _FAKE_SERIES_CODE + r'''
import numpy as np
from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from medview import notifications

dlg = make_dialog(make_series(n=8))
notifications.question = lambda *args, **kwargs: QMessageBox.StandardButton.Yes
notifications.warning = lambda *args, **kwargs: None
notifications.information = lambda *args, **kwargs: None

mask = np.zeros(dlg.volume.shape, dtype=np.uint8)
mask[3, 20:22, 30:33] = 1
result_path = Path("%s") / "localized_spleen_mask.npz"
np.savez_compressed(result_path, volume=mask)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "spleen"}}
dlg._ai_last_result_model_id = "spleen_ct_segmentation"
dlg._ai_last_result_job_id = "localized-job"
dlg._ai_import_result()
assert np.argwhere(dlg.mask[3]).tolist() == [
    [20, 30], [20, 31], [20, 32], [21, 30], [21, 31], [21, 32]
]

base = np.full((64, 64), 40, dtype=np.float32)
rendered = dlg._compose(base, dlg.mask[3], 1.0)
colored = set()
for y in range(64):
    for x in range(64):
        color = rendered.pixelColor(x, y)
        if not (color.red() == color.green() == color.blue()):
            colored.add((x, y))
expected = {(x, y) for y in range(20, 22) for x in range(30, 33)}
assert colored == expected, (len(colored), sorted(colored)[:20])
dlg.close()
app.processEvents()
print("OK")
''' % str(tmp_path).replace("\\", "\\\\")
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_ai_import_undo_restores_all_labels_and_keeps_unaffected_provenance_manual(tmp_path: Path):
    code = _FAKE_SERIES_CODE + r'''
import numpy as np
from PySide6.QtWidgets import QMessageBox
from medview import notifications

dlg = make_dialog(make_series(n=8))
# Existing two-segment manual state, including metadata that must survive undo.
dlg.seg_model.labels[:] = 0
dlg.seg_model.labels[0, 1:3, 1:3] = 1
seg2 = dlg.seg_model.add_segment(name="Manual segment two")
assert seg2.label == 2
seg2.algorithm_type = "MANUAL"
seg2.provenance = {"source": "hand-drawn"}
dlg.seg_model.labels[1, 10:12, 10:12] = 2
dlg.seg_model.active_label = 1
dlg.mask = dlg.seg_model.active_mask().astype(np.uint8)
original_labels = dlg.seg_model.labels.copy()
original_segments = {
    label: (seg.name, seg.algorithm_type, dict(seg.provenance))
    for label, seg in dlg.seg_model.segments.items()
}

notifications.question = lambda *args, **kwargs: QMessageBox.StandardButton.Yes
notifications.warning = lambda *args, **kwargs: None
notifications.information = lambda *args, **kwargs: None

result_path = Path("%s") / "multi_mask.npz"
ai_mask = np.zeros(dlg.volume.shape, dtype=np.uint8)
ai_mask[2, 20:22, 20:22] = 1
ai_mask[3, 30:32, 30:32] = 2
np.savez_compressed(result_path, volume=ai_mask)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "AI one", "2": "AI two"}}
dlg._ai_last_result_model_id = "audit-model"
dlg._ai_last_result_job_id = "audit-job"
dlg._ai_import_result()
assert set(np.unique(dlg.seg_model.labels)) == {0, 1, 2, 3, 4}
assert dlg.seg_model.segments[1].algorithm_type == "MANUAL"
assert dlg.seg_model.segments[2].algorithm_type == "MANUAL"
assert dlg.seg_model.segments[3].algorithm_type == "AUTOMATIC"
assert dlg.seg_model.segments[4].algorithm_type == "AUTOMATIC"

imported_labels = dlg.seg_model.labels.copy()
imported_segments = {
    label: (seg.name, seg.algorithm_type, dict(seg.provenance))
    for label, seg in dlg.seg_model.segments.items()
}
dlg._undo_mask()
assert np.array_equal(dlg.seg_model.labels, original_labels), "Undo must restore the entire pre-import label volume"
for label, expected in original_segments.items():
    seg = dlg.seg_model.segments[label]
    assert (seg.name, seg.algorithm_type, dict(seg.provenance)) == expected

dlg._redo_mask()
assert np.array_equal(dlg.seg_model.labels, imported_labels), "Redo must restore all imported labels"
for label, expected in imported_segments.items():
    seg = dlg.seg_model.segments[label]
    assert (seg.name, seg.algorithm_type, dict(seg.provenance)) == expected
# Return to the original state before the next independent import scenario.
dlg._undo_mask()
assert np.array_equal(dlg.seg_model.labels, original_labels)

# A binary class-1 result is added to the empty default segment. An unrelated
# existing segment and its manual provenance must not be relabeled as AI.
dlg.seg_model.labels[:] = 0
dlg.seg_model.labels[1, 10:12, 10:12] = 2
dlg.seg_model.active_label = 1
dlg.seg_model.segments[2].algorithm_type = "MANUAL"
dlg.seg_model.segments[2].provenance = {"source": "hand-drawn"}
dlg.mask = dlg.seg_model.active_mask().astype(np.uint8)
binary_mask = np.zeros(dlg.volume.shape, dtype=np.uint8)
binary_mask[4, 22:24, 22:24] = 1
np.savez_compressed(result_path, volume=binary_mask)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "AI organ"}}
dlg._ai_import_result()
assert dlg.seg_model.segments[1].algorithm_type == "AUTOMATIC"
assert dlg.seg_model.segments[2].algorithm_type == "MANUAL"
assert dlg.seg_model.segments[2].provenance == {"source": "hand-drawn"}
assert int(np.count_nonzero(dlg.seg_model.labels == 2)) == 4

# Reject fractional masks rather than silently rounding labels into a new SEG.
previous = dlg.seg_model.labels.copy()
fractional = np.zeros(dlg.volume.shape, dtype=np.float32)
fractional[3, 4:6, 4:6] = 0.7
np.savez_compressed(result_path, volume=fractional)
errors = []
notifications.warning = lambda *args, **kwargs: errors.append(str(args[-1]))
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {}}
dlg._ai_import_result()
assert np.array_equal(dlg.seg_model.labels, previous)
assert errors and "non-integer" in errors[-1].lower(), errors

dlg.close()
app.processEvents()
print("OK")
''' % str(tmp_path).replace("\\", "\\\\")
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_sequential_ai_imports_add_segments_and_preserve_existing_overlap(tmp_path: Path):
    code = _FAKE_SERIES_CODE + r'''
import numpy as np
from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from medview import notifications

dlg = make_dialog(make_series(n=8))
choice = QMessageBox.StandardButton.Yes
notifications.question = lambda *args, **kwargs: choice
notifications.warning = lambda *args, **kwargs: None
notifications.information = lambda *args, **kwargs: None

result_path = Path("%s") / "task_mask.npz"
vessel = np.zeros(dlg.volume.shape, dtype=np.uint8)
vessel[2, 10:12, 10:12] = 1
np.savez_compressed(result_path, volume=vessel)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "Renal artery"}}
dlg._ai_last_result_model_id = "vesselfm"
dlg._ai_last_result_job_id = "vessel-job"
dlg._ai_import_result()
assert np.all(dlg.seg_model.labels[2, 10:12, 10:12] == 1)

spleen = np.zeros(dlg.volume.shape, dtype=np.uint8)
spleen[2, 10, 10] = 1
spleen[4, 20:22, 20:22] = 1
np.savez_compressed(result_path, volume=spleen)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "Spleen"}}
dlg._ai_last_result_model_id = "spleen-model"
dlg._ai_last_result_job_id = "spleen-job"
dlg._ai_import_result()
assert dlg.seg_model.labels[2, 10, 10] == 1, "Existing vessel label wins overlapping voxels"
assert dlg.seg_model.labels[4, 20, 20] == 2, "Second task receives a distinct label ID"
assert dlg.seg_model.segments[1].name == "Renal artery"
assert dlg.seg_model.segments[2].name == "Spleen"
assert dlg.seg_model.segments[1].provenance["model_id"] == "vesselfm"
assert dlg.seg_model.segments[2].provenance["model_id"] == "spleen-model"
assert "preserved 1 overlapping voxels" in dlg.status.text()

choice = QMessageBox.StandardButton.No
replacement = np.zeros(dlg.volume.shape, dtype=np.uint8)
replacement[6, 30:32, 30:32] = 1
np.savez_compressed(result_path, volume=replacement)
dlg._ai_last_result = {"mask_path": str(result_path), "labels": {"1": "Replacement"}}
dlg._ai_last_result_model_id = "replacement-model"
dlg._ai_import_result()
assert set(np.unique(dlg.seg_model.labels)) == {0, 1}
assert np.all(dlg.seg_model.labels[6, 30:32, 30:32] == 1)

dlg.close()
app.processEvents()
print("OK")
''' % str(tmp_path).replace("\\", "\\\\")
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout
