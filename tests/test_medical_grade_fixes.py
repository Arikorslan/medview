"""Regression tests for the medical-grade defect fixes (roadmap §2).

Covers:
  2.1  Coronal/sagittal click-to-voxel conversion now goes through the same
       spacing scale factors as the seed-pick handlers (anisotropic series).
  2.2  Segmentation-workspace measurements are reported in patient millimetres
       (calibrated from spacing), not display pixels.
  2.3  Undo/redo history snapshots are stored compressed and trimmed under a
       memory budget instead of holding full-volume copies.
  2.4  DICOM SEG export records per-segment algorithm provenance
       (MANUAL / SEMIAUTOMATIC / AUTOMATIC); masks imported from the AI service
       are exported as AUTOMATIC, never as MANUAL.  Import carries the
       provenance back.  highdicom is a hard dependency.
  2.5  The AI geometry manifest carries no patient identifiers (fingerprints
       only), and the AI hand-off temp directories are cleaned up when the job
       ends and when the dialog closes.
  2.6  Irregular slice spacing is detected and surfaced in the segmentation
       workspace instead of being silently averaged.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 240, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout
    )


# Common script header: build a synthetic anisotropic series.
# 40 slices, 64x64 pixels, pixel spacing 0.5 mm, slice spacing 2.5 mm.
_FAKE_SERIES_CODE = r'''
import os, sys, time
from pathlib import Path
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from PySide6.QtWidgets import QApplication
app = QApplication([])
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview.dicom_loader import DicomImage

def make_series(n=40, z_step=2.5, irregular=None):
    images = []
    z = 0.0
    for i in range(n):
        ds = Dataset()
        ds.ImagePositionPatient = [0.0, 0.0, float(z)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.FrameOfReferenceUID = "1.2.3.999.2"
        im = DicomImage(
            path=Path(f"slice_{i:02d}.dcm"), dataset=ds,
            rows=64, cols=64, bits_allocated=16, bits_stored=12, pixel_representation=1,
            samples_per_pixel=1, photometric="MONOCHROME2", slope=1.0, intercept=0.0,
            window_center=40.0, window_width=400.0, pixel_spacing=(0.5, 0.5),
            slice_location=float(z), instance_number=i + 1, number_of_frames=1, frame_index=0,
            frame_meta={}, modality_pixels=np.full((64, 64), 40 + i, dtype=np.float32),
            min_value=0.0, max_value=100.0, pixels_loaded=True,
            patient_name="TEST^PATIENT", patient_id="PHI_PATIENT_123", modality="CT",
            study_description="test", series_description="test", study_date="",
            body_part_examined="", series_uid="1.2.3.999.1", study_uid="1.2.3.999",
            sop_instance_uid=f"1.2.3.999.1.{i}", transfer_syntax="1.2.840.10008.1.2.1", units="",
        )
        images.append(im)
        if irregular and i < len(irregular):
            z += float(irregular[i])
        elif not irregular:
            z += float(z_step)
    return images

def make_dialog(images):
    dlg = SegmentationDialog(images, parent=None, standalone=True)
    dlg.resize(1000, 700); dlg.show()
    for _ in range(25):
        app.processEvents(); time.sleep(0.005)
    return dlg
'''


# ---------------------------------------------------------------------------
# 2.1 + 2.2 — slice-label mapping and mm measurements
# ---------------------------------------------------------------------------

def test_anisotropic_click_to_voxel_and_mm_measurements(tmp_path):
    code = _FAKE_SERIES_CODE + r'''
dlg = make_dialog(make_series())
assert dlg.volume is not None and dlg.volume.shape == (40, 64, 64), dlg.volume.shape
# View images are stretched by spacing: coronal/sagittal are 64 x 200 px for
# 40 slices at 2.5 mm / 0.5 mm = 5x stretch.
assert dlg.coronal._image_size == (64, 200), dlg.coronal._image_size
assert dlg.sagittal._image_size == (64, 200), dlg.sagittal._image_size

# 2.1: a click at the middle of the displayed coronal view (y=100 of 200) must
# map to the middle of the volume (z ~ 19-20), not to z = 0 (raw clamping bug).
vox = dlg._image_point_to_voxel('coronal', 32, 100)
assert vox is not None and vox[0] in (19, 20), f"coronal click mapped to {vox}"
vy = dlg._image_point_to_voxel('sagittal', 32, 100)
assert vy is not None and vy[0] in (19, 20), f"sagittal click mapped to {vy}"
# Top of the coronal image (y=0) is the last slice (z=39); bottom (y=199) is z=0.
assert dlg._image_point_to_voxel('coronal', 32, 0)[0] == 39
assert dlg._image_point_to_voxel('coronal', 32, 199)[0] == 0
# Axial mapping unchanged: x/y are col/row indices directly.
va = dlg._image_point_to_voxel('axial', 32, 10)
assert va[1] == 10 and va[2] == 32, va

# 2.2: measurements are in patient millimetres.
slice_z = dlg.axial.slider.value()
m = {'type': 'length', 'plane': 'axial', 'slice': slice_z,
     'points': [(10.0, 10.0), (30.0, 40.0)], 'done': True}
# 20 px x 30 px at 0.5 mm/px -> sqrt(10^2 + 15^2) = 18.03 mm
txt = dlg._measurement_text(m)
assert "18.03 mm" in txt, txt
assert "px" in txt  # px shown only as secondary detail
assert "display-scaled" not in txt
# Compact label (drawn on the canvas) is mm-primary.
assert dlg._measurement_text(m, compact=True) == "18.0 mm"

# Coronal: y is stretched 5x (2.5 mm/slice). 100 view px = 20 slices = 50 mm.
mc = {'type': 'length', 'plane': 'coronal', 'slice': dlg.coronal.slider.value(),
      'points': [(10.0, 20.0), (10.0, 120.0)], 'done': True}
txtc = dlg._measurement_text(mc)
assert "50.00 mm" in txtc, txtc
# Coronal x is pixel-spaced (0.5 mm): 20 px -> 10 mm.
mc2 = {'type': 'length', 'plane': 'coronal', 'slice': dlg.coronal.slider.value(),
       'points': [(10.0, 20.0), (30.0, 20.0)], 'done': True}
assert "10.00 mm" in dlg._measurement_text(mc2), dlg._measurement_text(mc2)

# Rect/ellipse ROI dimensions in mm (and px as detail).
r = {'type': 'rect', 'plane': 'axial', 'slice': slice_z,
     'points': [(0.0, 0.0), (20.0, 10.0)], 'done': True}
tr = dlg._measurement_text(r)
assert "10.0" in tr and "5.0" in tr and "mm" in tr, tr
# Angle stays in degrees.
a = {'type': 'angle', 'plane': 'axial', 'slice': slice_z,
     'points': [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)], 'done': True}
assert "90.0" in dlg._measurement_text(a), dlg._measurement_text(a)

# _report_measurement keeps the mm text and records it on the measurement.
dlg._report_measurement(m)
assert m.get('text') == txt
print("OK")
dlg.close()
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


# ---------------------------------------------------------------------------
# 2.3 — compressed, budgeted undo history
# ---------------------------------------------------------------------------

def test_undo_history_compressed_and_budgeted(tmp_path):
    # Pure-python part: model-level history stores compressed snapshots.
    code = r'''
import sys
sys.path.insert(0, r"%s")
import numpy as np
from medview.segmentation_model import SegmentationModel
m = SegmentationModel((128, 128, 128))  # 2 MB per full label volume
m.labels[10:40, 10:40, 10:40] = 1
m.push_history()
assert isinstance(m._history[-1], dict) and ('z' in m._history[-1] or 'raw' in m._history[-1]), type(m._history[-1])
snap_bytes = len(m._history[-1].get('z', b'')) if 'z' in m._history[-1] else m._history[-1]['raw'].nbytes
assert snap_bytes < m.labels.nbytes, (snap_bytes, m.labels.nbytes)
before = m.labels.copy()
m.labels.fill(0)
assert m.undo() is True
assert np.array_equal(m.labels, before), "undo did not restore the label volume"
print("OK")
''' % str(ROOT)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout

    # Dialog-level: snapshots are compressed dicts, restore works, and the
    # memory budget evicts oldest snapshots first.
    code = _FAKE_SERIES_CODE + r'''
from medview.widgets.segmentation_dialog import _history_snapshot_nbytes, _unpack_history_array, _pack_history_array
dlg = make_dialog(make_series())
dlg.seg_model.labels[5:15, 5:20, 5:20] = 1
dlg.mask = (dlg.seg_model.labels == 1).astype(np.uint8)

# Snapshot payload is a packed dict (not a bare ndarray).
snap = dlg._history_snapshot()
assert isinstance(snap, dict) and isinstance(snap['mask'], dict), type(snap['mask'])

# Large masks are compressed (threshold 1 MB); sparse masks shrink by >4x.
big = np.zeros((300, 512, 512), dtype=np.uint8)
big[10:40, 100:200, 100:200] = 1  # 78.6 MB raw
packed = _pack_history_array(big)
assert 'z' in packed, "large mask snapshot was not compressed"
used = _history_snapshot_nbytes({'kind': 'mask', 'mask': packed})
assert used < big.nbytes // 4, (used, big.nbytes)
restored = _unpack_history_array(packed)
assert restored.shape == big.shape and np.array_equal(restored, big)
# Small arrays stay raw (no compression overhead for tiny slices).
small = _pack_history_array(np.ones((4, 4), dtype=np.uint8))
assert 'raw' in small

# Budget: with room for ~2 big snapshots, oldest are evicted, newest kept.
dlg._history_bytes_limit = 2 * used
stack = []
for i in range(6):
    b = np.zeros_like(big); b[i * 10] = 1
    stack.append({'kind': 'mask', 'mask': _pack_history_array(b), 'active_label': 1})
dlg._trim_history_stack(stack)
assert len(stack) == 2, len(stack)  # bounded by the budget
assert sum(_history_snapshot_nbytes(s) for s in stack) <= dlg._history_bytes_limit
# Step limit still applies.
dlg._history_bytes_limit = 512 * 1024 * 1024
stack2 = [dict(snap) for _ in range(45)]
dlg._trim_history_stack(stack2)
assert len(stack2) == dlg._history_limit, len(stack2)

# Undo/redo roundtrip on the dialog (natural 40x64x64 volume).
dlg._history.clear(); dlg._redo.clear()
dlg.mask = (dlg.seg_model.labels == 1).astype(np.uint8)
dlg._push_history()
before = dlg.mask.copy()
dlg.mask[2:4, 2:4, 2:4] = 1  # an edit after the snapshot
dlg._sync_mask_to_model()
dlg._undo_mask()
assert np.array_equal(dlg.mask, before), "undo did not restore the pre-edit mask"
assert dlg.mask.shape == dlg.volume.shape
print("OK")
dlg.close()
'''
    res = _run_offscreen(tmp_path, code, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


# ---------------------------------------------------------------------------
# 2.4 — DICOM SEG provenance
# ---------------------------------------------------------------------------

def test_dicom_seg_export_provenance_and_import_roundtrip(tmp_path):
    try:
        import highdicom  # noqa: F401
    except Exception:
        import pytest
        pytest.skip("highdicom not installed")

    code = r'''
import sys
sys.path.insert(0, r"%s")
import numpy as np
import pydicom
from pydicom.dataset import Dataset

def make_ct(i, z, uid_root="1.2.3.777"):
    ds = Dataset()
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SOPInstanceUID = f"{uid_root}.{i}"
    ds.Modality = "CT"
    ds.PatientID = "PHI_12345"
    ds.PatientName = "Doe^John"
    ds.StudyInstanceUID = "1.2.3.999"
    ds.SeriesInstanceUID = "1.2.3.999.1"
    ds.FrameOfReferenceUID = "1.2.3.999.2"
    ds.Rows = 32; ds.Columns = 32
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 2.5
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16; ds.BitsStored = 12; ds.HighBit = 11; ds.PixelRepresentation = 1
    ds.PixelData = np.full((32, 32), 40, dtype=np.int16).tobytes()
    return ds

src = [make_ct(i, i * 2.5) for i in range(10)]
labels = np.zeros((10, 32, 32), dtype=np.uint8)
labels[2:5, 5:15, 5:20] = 1
labels[6:8, 10:20, 10:20] = 2

from medview.segmentation.io.dicom_seg import (
    export_dicom_seg, import_dicom_seg, _normalize_segment_provenance,
)

# Normalization: unknown types never silently downgrade to MANUAL.
n = _normalize_segment_provenance({"algorithm_type": "whatever"})
assert n["algorithm_type"] == "SEMIAUTOMATIC", n
assert _normalize_segment_provenance(None)["algorithm_type"] == "MANUAL"
assert _normalize_segment_provenance("AUTOMATIC")["algorithm_type"] == "AUTOMATIC"

provenance = {
    1: {"algorithm_type": "AUTOMATIC", "name": "spleen_ct_segmentation", "version": "0.6.3",
        "source": "MedView AI service", "family": "ArtificialIntelligence",
        "job_id": "job-abc-123", "model_id": "spleen_ct_segmentation", "model_hash": "deadbeef"},
    2: {"algorithm_type": "MANUAL"},
}
out = export_dicom_seg(r"%s", labels, source_datasets=src,
                       label_map={1: "Spleen (AI)", 2: "Manual contour"}, provenance=provenance)
ds = pydicom.dcmread(out)
assert ds.SOPClassUID == "1.2.840.10008.5.1.4.1.1.66.4"  # Segmentation Storage
seq = list(ds.SegmentSequence)
assert len(seq) == 2, len(seq)
s1, s2 = seq[0], seq[1]
assert s1.SegmentAlgorithmType == "AUTOMATIC", s1.SegmentAlgorithmType
assert s2.SegmentAlgorithmType == "MANUAL", s2.SegmentAlgorithmType
assert s1.SegmentAlgorithmName == "spleen_ct_segmentation"
ident = s1.SegmentationAlgorithmIdentificationSequence[0]
assert ident.AlgorithmName == "spleen_ct_segmentation"
assert ident.AlgorithmVersion == "0.6.3"
assert ident.AlgorithmFamilyCodeSequence[0].CodeMeaning == "Artificial Intelligence"
params = str(getattr(ident, "AlgorithmParameters", ""))
assert "job_id=job-abc-123" in params and "model_hash=deadbeef" in params, params
# MANUAL segments have no algorithm identification sequence.
assert not hasattr(s2, "SegmentationAlgorithmIdentificationSequence")
# Derivations recorded on the instance.
dd = str(getattr(ds, "DerivationDescription", ""))
assert "AUTOMATIC" in dd and "spleen_ct_segmentation" in dd and "job-abc-123" in dd, dd
cd = str(getattr(ds, "ContentDescription", ""))
assert len(cd) <= 64 and "AUTOMATIC" in cd, cd

# Import roundtrip: segment names/types come back from the SEG.
res = import_dicom_seg(out)
segs = (res.get("meta") or {}).get("segments") or []
assert len(segs) == 2, segs
by_num = {int(s["segment_number"]): s for s in segs}
assert by_num[1]["segment_label"] == "Spleen (AI)"
assert by_num[1]["algorithm_type"] == "AUTOMATIC", by_num[1]
assert by_num[1]["algorithm_identification"]["name"] == "spleen_ct_segmentation"
assert by_num[2]["algorithm_type"] == "MANUAL"

# SEMIAUTOMATIC (tool-generated) segments get a morphological family by default.
labels3 = np.zeros((10, 32, 32), dtype=np.uint8)
labels3[1:3, 1:10, 1:10] = 1
out3 = export_dicom_seg(r"%s3.dcm", labels3, source_datasets=src,
                        label_map={1: "Threshold"}, provenance={1: {"algorithm_type": "SEMIAUTOMATIC", "name": "MedView Threshold"}})
ds3 = pydicom.dcmread(out3)
s3 = ds3.SegmentSequence[0]
assert s3.SegmentAlgorithmType == "SEMIAUTOMATIC"
assert s3.SegmentationAlgorithmIdentificationSequence[0].AlgorithmFamilyCodeSequence[0].CodeMeaning == "Morphological Operations", \
    s3.SegmentationAlgorithmIdentificationSequence[0].AlgorithmFamilyCodeSequence[0]
print("OK")
''' % (str(ROOT), str(tmp_path / "seg1.dcm"), str(tmp_path / "seg3.dcm"))
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_highdicom_is_a_hard_requirement():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    active = [ln.strip() for ln in req.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert any(ln.startswith("highdicom") for ln in active), active
    assert any(ln.startswith("pydicom>=3") for ln in active), active


# ---------------------------------------------------------------------------
# 2.5 — PHI-free manifest, temp cleanup
# ---------------------------------------------------------------------------

def test_ai_manifest_contains_no_patient_identifiers(tmp_path):
    code = r'''
import sys
sys.path.insert(0, r"%s")
import json
from pathlib import Path
import numpy as np
from medview.ai.volume_export import build_geometry_manifest, export_volume_for_ai

class FakeImage:
    modality = "CT"
    patient_id = "PATIENT-12345"
    patient_name = "Doe^John"
    study_uid = "1.2.840.113619.2.55.3.604688.1"
    series_uid = "1.2.840.113619.2.55.3.604688.2"
    sop_instance_uid = "1.2.840.113619.2.55.3.604688.3"
    slope = 1.0
    intercept = 0.0
    class D:
        FrameOfReferenceUID = "1.2.840.113619.2.55.3.604688.4"
    dataset = D()

class FakeGeom:
    spacing_slice = 2.0
    spacing_row = 1.0
    spacing_col = 1.0
    origin = (0.0, 0.0, 0.0)
    row_dir = (1.0, 0.0, 0.0)
    col_dir = (0.0, 1.0, 0.0)
    slice_dir = (0.0, 0.0, 1.0)
    orientation_label = "Axial"

vol = np.zeros((4, 8, 8), dtype=np.float32)
images = [FakeImage() for _ in range(4)]
manifest = build_geometry_manifest(images, vol, FakeGeom())

text = json.dumps(manifest)
# No direct identifiers or raw UIDs anywhere in the manifest.
for forbidden in ("PATIENT-12345", "Doe", "patient_id", "patient_name",
                  "1.2.840.113619.2.55.3.604688"):
    assert forbidden not in text, f"identifier leaked into manifest: {forbidden}"
for key in ("study_instance_uid", "series_instance_uid", "frame_of_reference_uid", "source_sop_instance_uids"):
    assert key not in manifest, key
# Geometry still intact.
assert manifest["shape_zyx"] == [4, 8, 8]
assert manifest["spacing_zyx_mm"] == [2.0, 1.0, 1.0]
assert len(manifest["direction_cosines"]) == 9
# Pseudonymous fingerprints present and deterministic.
fp = manifest["source_study_fingerprint"]
assert len(fp) == 16 and manifest == build_geometry_manifest(images, vol, FakeGeom())
assert len(manifest["source_sop_fingerprints"]) == 4
assert manifest["identifiers_stripped"] is True

# The exported manifest file next to the volume has no PHI either.
out = export_volume_for_ai(vol, images, FakeGeom(), r"%s")
mf_text = Path(out["manifest_path"]).read_text(encoding="utf-8")
assert "PATIENT-12345" not in mf_text and "1.2.840.113619" not in mf_text
assert out["geometry"] == manifest
print("OK")
''' % (str(ROOT), str(tmp_path / "ai_export"))
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_ai_temp_dirs_cleaned_up_on_job_end_and_close(tmp_path):
    ai_tmp = tmp_path / "tmextra"
    ai_tmp.mkdir()
    code = _FAKE_SERIES_CODE + r'''
import json
import shutil
import medview.widgets.segmentation_dialog as sd

# Never show modal message boxes in this test.
sd.notifications.warning = lambda *a, **k: None
sd.notifications.information = lambda *a, **k: None

dlg = make_dialog(make_series())
tmp_root = Path(os.environ["TMPDIR"])
assert tmp_root.exists()

class FakeClient:
    def __init__(self, fail_submit=False):
        self.fail_submit = fail_submit
        self.payloads = []
    def submit_job(self, payload):
        if self.fail_submit:
            raise RuntimeError("service unavailable")
        self.payloads.append(payload)
        return {"job_id": "job-123", "status": "queued"}
    def get_job(self, job_id):
        return {"status": "completed", "progress": 1.0, "message": ""}
    def get_result(self, job_id):
        return {"mask_path": None}

# Make background AI calls synchronous for the test.
def sync_call(fn, on_done=None, on_error=None):
    try:
        result = fn()
    except Exception as e:  # noqa: BLE001
        if on_error:
            on_error(str(e))
        return
    if on_done:
        on_done(result)

client = FakeClient()
dlg._ai_ensure_client = lambda: client
dlg._run_ai_call = sync_call

before = set(tmp_root.iterdir())
dlg._ai_run_segmentation()
created = set(tmp_root.iterdir()) - before
assert len(created) == 1, f"expected one AI temp dir, got {created}"
temp_dir = next(iter(created))
assert temp_dir.name.startswith("medview_ai_"), temp_dir.name
assert "job-123" in dlg._ai_temp_dirs, dlg._ai_temp_dirs
assert dlg._ai_temp_dirs["job-123"] == str(temp_dir)
# The volume was exported into that dir and the payload manifest is PHI-free.
assert client.payloads and Path(client.payloads[0]["input_path"]).exists()
assert "PATIENT-12345" not in json.dumps(client.payloads[0]["geometry"])
assert "PHI_PATIENT_123" not in json.dumps(client.payloads[0]["geometry"])

# Job reaches a terminal state -> temp dir (a copy of the patient volume) is deleted.
dlg._poll_ai_job()
assert not temp_dir.exists(), "AI temp dir was not deleted when the job completed"
assert dlg._ai_temp_dirs == {}, dlg._ai_temp_dirs
dlg._ai_poll_timer.stop()

# Submission failure also leaves no temp dir behind.
before = set(tmp_root.iterdir())
dlg._ai_ensure_client = lambda: FakeClient(fail_submit=True)
dlg._ai_run_segmentation()
after = set(tmp_root.iterdir())
assert after == before, f"failed submission leaked temp dirs: {after - before}"

# Closing the dialog removes any temp dir still tracked.
leftover = tmp_root / "medview_ai_leftover"
leftover.mkdir()
(leftover / "input_volume.npz").write_bytes(b"x")
dlg._ai_temp_dirs["job-orphan"] = str(leftover)
dlg.close()
app.processEvents()
assert not leftover.exists(), "closing the dialog did not remove tracked AI temp dirs"
print("OK")
'''
    res = _run_offscreen(tmp_path, code, extra_env={"TMPDIR": str(ai_tmp)})
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout
    # Nothing left behind in the per-test temp root.
    leftovers = [p.name for p in ai_tmp.iterdir()]
    assert leftovers == [], leftovers


# ---------------------------------------------------------------------------
# 2.4 (dialog side) — provenance tracking on segments
# ---------------------------------------------------------------------------

def test_segment_provenance_tracking_in_dialog(tmp_path):
    code = _FAKE_SERIES_CODE + r'''
import medview.widgets.segmentation_dialog as sd
sd.notifications.warning = lambda *a, **k: None
sd.notifications.information = lambda *a, **k: None

dlg = make_dialog(make_series())
m = dlg.seg_model
assert 1 in m.segments
assert m.segments[1].algorithm_type == "MANUAL"
assert m.segments[1].provenance == {}

# AI import marks present labels AUTOMATIC with model/job/hash.
m.labels[5:10, 5:10, 5:10] = 1
dlg._mark_all_present_segments_ai(job_id="job-1", model_id="spleen_ct", model_hash="abc123")
s = m.segments[1]
assert s.algorithm_type == "AUTOMATIC", s.algorithm_type
assert s.provenance["job_id"] == "job-1" and s.provenance["model_id"] == "spleen_ct"
assert s.provenance["model_hash"] == "abc123"
assert s.provenance["family"] == "ArtificialIntelligence"
# The export map carries it through.
pm = dlg._segment_provenance_map()
assert pm[1]["algorithm_type"] == "AUTOMATIC" and pm[1]["job_id"] == "job-1"

# A manual edit downgrades AUTOMATIC -> SEMIAUTOMATIC (never back to MANUAL,
# never still AUTOMATIC).
dlg._mark_segment_edited()
assert s.algorithm_type == "SEMIAUTOMATIC", s.algorithm_type
assert s.provenance.get("refined_manually") is True

# Tool-driven ops mark SEMIAUTOMATIC with the tool name/family.
m.segments[1].algorithm_type = "MANUAL"; m.segments[1].provenance = {}
dlg._mark_segment_tool("Threshold", parameters={"min": 10, "max": 20})
assert m.segments[1].algorithm_type == "SEMIAUTOMATIC"
assert "Threshold" in m.segments[1].provenance["name"]
assert m.segments[1].provenance["parameters"] == {"min": 10, "max": 20}

# A manual edit on a MANUAL segment keeps it MANUAL.
m.segments[1].algorithm_type = "MANUAL"; m.segments[1].provenance = {}
dlg._mark_segment_edited()
assert m.segments[1].algorithm_type == "MANUAL"

# DICOM SEG import metadata: names + provenance carried onto segment defs.
dlg._apply_imported_seg_metadata({"segments": [
    {"segment_number": 1, "segment_label": "Spleen", "algorithm_type": "AUTOMATIC",
     "algorithm_name": "spleen_ct_segmentation",
     "algorithm_identification": {"name": "spleen_ct_segmentation", "version": "0.6.3",
                                  "source": "MedView AI service", "family": "Artificial Intelligence"}},
]})
s = m.segments[1]
assert s.name == "Spleen", s.name
assert s.algorithm_type == "AUTOMATIC"
assert s.provenance["name"] == "spleen_ct_segmentation"
assert s.provenance["version"] == "0.6.3"
assert s.provenance["source"] == "MedView AI service"

# Full-history snapshot roundtrip preserves provenance fields.
dlg._history.clear()
snap = dlg._history_snapshot(full=True)
assert snap["segments"][1]["algorithm_type"] == "AUTOMATIC"
assert snap["segments"][1]["provenance"]["name"] == "spleen_ct_segmentation"
m.segments[1].algorithm_type = "MANUAL"; m.segments[1].provenance = {}
dlg._restore_history_snapshot(snap)
s = dlg.seg_model.segments[1]
assert s.algorithm_type == "AUTOMATIC", s.algorithm_type
assert s.provenance.get("name") == "spleen_ct_segmentation"

# Brush edit on an AI segment downgrades provenance (paint path wiring).
dlg.mode_combo.setCurrentText("Brush Paint (slice)")
dlg.seg_model.labels[:] = 0
dlg.mask = np.zeros(dlg.volume.shape, dtype=np.uint8)
dlg._mark_all_present_segments_ai(job_id="j2", model_id="mdl")
assert dlg.seg_model.segments[1].algorithm_type == "AUTOMATIC"
dlg._maybe_brush((20, 30, 30))
assert dlg.seg_model.segments[1].algorithm_type == "SEMIAUTOMATIC", dlg.seg_model.segments[1].algorithm_type
print("OK")
dlg.close()
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


# ---------------------------------------------------------------------------
# 2.6 — irregular slice spacing warning
# ---------------------------------------------------------------------------

def test_slice_spacing_report_uniform_and_irregular(tmp_path):
    code = r'''
import sys
sys.path.insert(0, r"%s")
from medview.mpr.volume_geometry import slice_spacing_report

class D:
    def __init__(self, z):
        self.ImagePositionPatient = [0.0, 0.0, float(z)]

class Im:
    def __init__(self, z, frame_index=0, slice_location=None):
        self.dataset = D(z)
        self.slice_location = float(z) if slice_location is None else slice_location
        self.frame_index = frame_index

# Uniform 2.5 mm series: no warnings.
uniform = [Im(i * 2.5) for i in range(12)]
rep = slice_spacing_report(uniform)
assert rep["uniform"] is True and rep["warnings"] == [], rep
assert abs(rep["median_spacing"] - 2.5) < 1e-6

# Irregular series (2 to 8 mm gaps): flagged with numbers.
steps = [2.0, 3.0, 2.5, 8.0, 2.0, 2.5, 2.0, 5.0, 2.5, 2.0, 2.5]
zs = [0.0]
for s in steps:
    zs.append(zs[-1] + s)
irr = [Im(z) for z in zs]
rep = slice_spacing_report(irr)
assert rep["uniform"] is False, rep
assert rep["gaps"], rep
assert abs(rep["median_spacing"] - 2.5) < 1e-6
assert rep["max_spacing"] == 8.0 and rep["min_spacing"] == 2.0
assert any("Irregular slice spacing" in w for w in rep["warnings"]), rep["warnings"]
# Message includes the counts so the user can judge severity.
w = rep["warnings"][0]
assert "median 2.50 mm" in w and "8.00" in w, w

# Single slice / empty input: uniform, no crash.
assert slice_spacing_report([Im(0.0)])["uniform"] is True
assert slice_spacing_report([])["warnings"] == []
print("OK")
''' % str(ROOT)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_geometry_warning_banner_for_irregular_spacing(tmp_path):
    code = _FAKE_SERIES_CODE + r'''
# Irregular series: alternating 2.0 / 8.0 mm gaps.
irregular = [2.0, 8.0] * 15  # 30 steps -> 31 slices
dlg_irr = make_dialog(make_series(n=31, irregular=irregular))
assert dlg_irr.geometry_warning_label.isVisible(), "warning banner should be visible for irregular spacing"
txt = dlg_irr.geometry_warning_label.text()
assert "Irregular slice spacing" in txt, txt
assert "uniform" in txt.lower() or "approximate" in txt.lower(), txt
rep = dlg_irr._slice_spacing_report
assert rep is not None and rep["uniform"] is False
dlg_irr.close()
app.processEvents()

# Uniform series: banner hidden.
dlg_uni = make_dialog(make_series(n=20))
assert not dlg_uni.geometry_warning_label.isVisible(), "banner should be hidden for uniform spacing"
dlg_uni.close()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_uniform_spacing_report_uses_correct_steps_for_dialog_volume(tmp_path):
    code = _FAKE_SERIES_CODE + r'''
dlg = make_dialog(make_series(n=25))
rep = dlg._slice_spacing_report
assert rep is not None and rep["uniform"] is True, rep
assert abs(rep["median_spacing"] - 2.5) < 1e-6, rep
assert rep["n_slices"] == 25
print("OK")
dlg.close()
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout
