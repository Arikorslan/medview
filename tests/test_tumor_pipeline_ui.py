"""Tumor 3D pipeline hand-off after an AI import.

These tests pin that tumor model pipelines alone trigger the 3D offer and that
the tumor label (rather than an arbitrary label) is selected.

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

# The LiTS pipeline targets the liver-tumor segment.
previews.clear()
dialog._ai_last_result_pipeline = "lits_liver_tumor"
dialog._offer_tumor_3d([1, 2, 3])
assert previews[-1] == {"segment_label": 2}, previews

# SwinUNETR V4 shares the liver-tumor 3D rendering hand-off.
dialog.seg_model.segments = {
    1: SegmentDef(label=1, name="Liver"),
    2: SegmentDef(label=2, name="Liver tumor"),
}
dialog._ai_last_result_pipeline = "swinunetr_v4_liver_tumor"
dialog._offer_tumor_3d([1, 2])
assert previews[-1] == {"segment_label": 2}, previews

# A single-label model (tumour only) also renders that label.
previews.clear()
dialog._offer_tumor_3d([2])
assert previews[-1] == {"segment_label": 2}, previews

# Several R-Super tumor classes are offered together.
previews.clear()
dialog._ai_last_result_pipeline = "r_super_multiorgan_tumor"
dialog.seg_model.segments = {
    5: SegmentDef(label=5, name="Bladder lesion"),
    6: SegmentDef(label=6, name="Spleen lesion"),
}
dialog._offer_tumor_3d([5, 6])
assert previews[-1] == {"include_all": True}, previews

dialog.close()
app.processEvents()
'''


def test_tumor_3d_offer_is_gated_on_registered_tumor_pipelines():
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
    lits = registry.get('lits_liver_tumor_nnunet_v2')
    rsuper = registry.get('r_super_merlin_cancer')
    swinunetr = registry.get('swinunetr_v4_liver_tumor')
    assert lits is not None and lits.input_requirements['medview_pipeline'] == 'lits_liver_tumor'
    assert rsuper is not None and rsuper.input_requirements['medview_pipeline'] == 'r_super_multiorgan_tumor'
    assert swinunetr is not None and swinunetr.input_requirements['medview_pipeline'] == 'swinunetr_v4_liver_tumor'


def test_render_prompt_adds_or_replaces_existing_3d_surfaces():
    script = r'''
import sys
from types import ModuleType, SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from medview.segmentation_model import SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview import notifications
import medview.segmentation.mesh_reconstruction as mesh_reconstruction
import medview.segmentation.organ_reconstruction as organ_reconstruction
import medview.qt_tasks as qt_tasks

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (8, 8, 8)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.labels[2, 2:4, 2:4] = 1
dialog.geometry = object()
dialog._sync_threejs_crosshair = lambda: None

class ExistingPreview:
    def __init__(self):
        self._models_by_id = {"segment-2": {"name": "Renal artery"}}
        self.calls = []

    def load_glbs(self, assets, *, append=False):
        self.calls.append((assets, append))
        if not append:
            self._models_by_id.clear()
        for asset in assets:
            self._models_by_id[str(asset[1])] = {"name": str(asset[2])}

preview = ExistingPreview()
dialog._threejs_widget = preview
prompts = []
choice = QMessageBox.StandardButton.Yes
def ask(*args, **kwargs):
    prompts.append(args[2])
    return choice
notifications.question = ask

organ_reconstruction.grid_from_volume_geometry = lambda _geometry: SimpleNamespace(shape_zyx=shape)
mesh_reconstruction.preview_mesh_options = lambda _grid: None
mesh_reconstruction.build_preview_organ_glb = lambda *_args, **_kwargs: SimpleNamespace(
    glb_bytes=b"surface", face_count=12, watertight=True, metadata={}
)
fake_view = ModuleType("medview.segmentation.rendering.threejs_view")
fake_view.ThreeJSSurfacePane = object
sys.modules["medview.segmentation.rendering.threejs_view"] = fake_view
pending = {}
qt_tasks.run_background_task = lambda _owner, **kwargs: pending.update(kwargs) or object()

dialog._open_threejs_preview(segment_label=1)
assert prompts and "Add the new surface" in prompts[-1]
pending["on_done"](pending["fn"]())
assert preview.calls[-1][1] is True
assert set(preview._models_by_id) == {"segment-1", "segment-2"}

choice = QMessageBox.StandardButton.No
dialog._open_threejs_preview(segment_label=1)
pending["on_done"](pending["fn"]())
assert preview.calls[-1][1] is False
assert set(preview._models_by_id) == {"segment-1"}

dialog.close()
app.processEvents()
'''
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "ai_service"), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-3000:]
