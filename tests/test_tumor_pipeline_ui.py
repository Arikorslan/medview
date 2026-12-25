"""Tumor 3D pipeline hand-off after an AI import.

The renal-mass nnU-Net model is the first registry entry that declares a tumour
pipeline (``input_requirements.medview_pipeline == "renal_mass_tumor"``). These
tests pin the two behaviours that make it a pipeline rather than just another
model: the 3D offer fires only for that pipeline, and it renders the tumor label
rather than an arbitrary one.

Heavy work is stubbed - the point is the wiring, not marching cubes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r'''
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from medview.segmentation_model import SegmentDef, SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as sd

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 6, 8)
dialog.volume = np.zeros(shape, dtype=np.float32)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.segments = {
    1: SegmentDef(label=1, name="Kidney"),
    2: SegmentDef(label=2, name="Kidney tumor"),
    3: SegmentDef(label=3, name="Kidney cyst"),
}
dialog.geometry = object()

asked = []
sd.notifications.question = lambda *a, **k: (
    asked.append(a[1] if len(a) > 1 else "?"),
    QMessageBox.StandardButton.Yes,
)[1]
previews = []
dialog._open_threejs_preview = lambda **k: previews.append(k)

# No pipeline -> no prompt at all (ordinary organ models keep their flow).
dialog._ai_last_result_pipeline = ""
dialog._offer_tumor_3d([1, 2, 3])
assert not asked and not previews, (asked, previews)

# Declining must not render anything either.
dialog._ai_last_result_pipeline = "renal_mass_tumor"
sd.notifications.question = lambda *a, **k: QMessageBox.StandardButton.No
dialog._offer_tumor_3d([1, 2, 3])
assert not previews, previews

# Accepting renders the tumour label, not the kidney.
sd.notifications.question = lambda *a, **k: (
    asked.append(a[1] if len(a) > 1 else "?"),
    QMessageBox.StandardButton.Yes,
)[1]
dialog._offer_tumor_3d([1, 2, 3])
assert previews, "accepting the prompt did not open a 3D preview"
assert previews[-1] == {"segment_label": 2}, previews

# A single-label model (tumour only) also renders that label.
previews.clear()
dialog._offer_tumor_3d([2])
assert previews[-1] == {"segment_label": 2}, previews

# If nothing is named like a tumour, fall back to everything imported.
previews.clear()
dialog.seg_model.segments = {
    5: SegmentDef(label=5, name="Label 5"),
    6: SegmentDef(label=6, name="Label 6"),
}
dialog._offer_tumor_3d([5, 6])
assert previews[-1] == {"include_all": True}, previews

dialog.close()
app.processEvents()
'''


def test_tumor_3d_offer_is_gated_on_the_renal_pipeline():
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'ai_service'), env.get('PYTHONPATH', '')])
    result = subprocess.run(
        [sys.executable, '-c', SCRIPT], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_renal_model_exposes_a_tumour_pipeline_to_the_client():
    """The dialog keys off these registry fields, so they must survive the API."""
    sys.path.insert(0, str(ROOT))
    from ai_service.models.model_registry import ModelRegistry

    registry = ModelRegistry(Path('/tmp/never-used-tumor'), registry_path=Path('/tmp/never-used-tumor/r.json'))
    registry.load()
    record = registry.get('renal_masses_ct_nnunet_v2')
    assert record is not None
    assert record.input_requirements.get('medview_pipeline') == 'renal_mass_tumor'
    # The pipeline flag must be reachable through the wire-safe payload too.
    payload = record.to_dict()
    assert payload['input_requirements']['medview_pipeline'] == 'renal_mass_tumor'
