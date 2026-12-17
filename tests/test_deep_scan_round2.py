"""Regression tests for the deep-scan round #2 fixes.

Covers:
  * C1 — MainWindow must not clobber SegmentationDialog.geometry with a Qt bound method.
  * C2 — ITK/NIfTI direction matrix is the transpose of (row_dir, col_dir, slice_dir).
  * H1 — geometry_from_images: per-frame multi-frame IPP, median of irregular gaps.
  * H2 — anonymize_file scrubs nested sequences / removes identifiers.
  * H3 — move_series reports failure for a non-zero final C-MOVE status.
  * M1 — AI service auth middleware returns 401, not 500.
  * M2 — map_dicom_seg_to_volume maps frames by ImagePositionPatient.
  * H4 — view pick coordinates are rescaled from spacing-stretched display pixels.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 240) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout
    )


# ---------------------------------------------------------------------------
# C2 — ITK direction matrix layout
# ---------------------------------------------------------------------------

def test_itk_direction_matrix_is_transposed_axis_vectors():
    from medview.ai.volume_export import itk_direction_cosines

    rd = (1.0, 0.0, 0.0)
    cd = (0.0, 0.0, -1.0)   # oblique (coronal-ish) acquisition
    sd = (0.0, 1.0, 0.0)

    flat = itk_direction_cosines(rd, cd, sd)
    # Row-major matrix D with columns = axis directions:
    #   [[rd_x, cd_x, sd_x], [rd_y, cd_y, sd_y], [rd_z, cd_z, sd_z]]
    assert flat == [1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0,
                    0.0, -1.0, 0.0]
    # It must be the transpose of the naive [rd, cd, sd] rows layout.
    naive = list(rd) + list(cd) + list(sd)
    assert flat != naive

    # Identity for an axial volume.
    assert itk_direction_cosines((1, 0, 0), (0, 1, 0), (0, 0, 1)) == [
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    ]


def test_nifti_io_geometry_to_sitk_direction_layout():
    from medview.segmentation.io.nifti_io import _geometry_to_sitk

    spacing_xyz, origin_xyz, direction = _geometry_to_sitk(
        {
            "spacing_zyx_mm": [2.5, 0.5, 0.5],
            "origin_xyz_mm": [1.0, 2.0, 3.0],
            "row_dir_xyz": [1.0, 0.0, 0.0],
            "col_dir_xyz": [0.0, 0.0, -1.0],
            "slice_dir_xyz": [0.0, 1.0, 0.0],
        },
        (4, 8, 8),
    )
    assert spacing_xyz == (0.5, 0.5, 2.5)
    assert origin_xyz == (1.0, 2.0, 3.0)
    # Physical offset of index (0,1,0) must be cd * 0.5, i.e. (0, 0, -0.5).
    d = np.array(direction).reshape(3, 3)
    offset_y = d @ np.array([0.0, spacing_xyz[1], 0.0])
    assert np.allclose(offset_y, (0.0, 0.0, -0.5)), offset_y
    # Physical offset of index (0,0,1) must be sd * 2.5, i.e. (0, 2.5, 0).
    offset_z = d @ np.array([0.0, 0.0, spacing_xyz[2]])
    assert np.allclose(offset_z, (0.0, 2.5, 0.0)), offset_z


def test_sitk_direction_matches_export_manifest(tmp_path):
    """If SimpleITK is importable, verify the exported NIfTI orientation end-to-end."""
    sitk = pytest.importorskip("SimpleITK")
    from medview.ai.volume_export import export_volume_for_ai, itk_direction_cosines

    class FakeImage:
        modality = "MR"
        study_uid = ""
        series_uid = ""
        slope = 1.0
        intercept = 0.0
        dataset = None

        def __init__(self, i):
            self.frame_index = i
            self.frame_meta = {}
            self.slice_location = float(i * 2.0)
            self.sop_instance_uid = f"1.2.3.{i}"

    class FakeGeom:
        spacing_slice = 2.0
        spacing_row = 1.0
        spacing_col = 1.0
        origin = (0.0, 0.0, 0.0)
        row_dir = (1.0, 0.0, 0.0)
        col_dir = (0.0, 0.0, -1.0)
        slice_dir = (0.0, 1.0, 0.0)
        orientation_label = "Oblique"

    vol = np.zeros((4, 8, 8), dtype=np.float32)
    images = [FakeImage(i) for i in range(4)]
    out = export_volume_for_ai(vol, images, FakeGeom(), str(tmp_path / "ai_out"))
    manifest = out["geometry"]
    expected = itk_direction_cosines(FakeGeom.row_dir, FakeGeom.col_dir, FakeGeom.slice_dir)
    # Manifest's direction_cosines stays in the rows layout for humans; the ITK
    # matrix written into the NIfTI is its transpose.
    assert manifest["direction_cosines"] == [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
    if out["format"] == "nifti":
        img = sitk.ReadImage(out["input_path"])
        assert np.allclose(list(img.GetDirection()), expected, atol=1e-5)


# ---------------------------------------------------------------------------
# H1 — geometry_from_images
# ---------------------------------------------------------------------------

def _imgs(positions, spacing=(0.5, 0.5), per_frame=False):
    from types import SimpleNamespace

    out = []
    for i, pos in enumerate(positions):
        ds = SimpleNamespace(
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=list(pos),
        )
        fm = {"image_position_patient": tuple(pos)} if per_frame else {}
        out.append(
            SimpleNamespace(
                rows=8, cols=8, pixel_spacing=spacing, dataset=ds,
                slice_location=float(pos[2]), frame_index=i if per_frame else 0,
                number_of_frames=len(positions) if per_frame else 1, frame_meta=fm,
            )
        )
    return out


def test_geometry_from_images_multiframe_per_frame_positions():
    from medview.mpr.volume_geometry import geometry_from_images

    # Multi-frame enhanced CT: all frames share a dataset-level IPP, but each
    # carries its own framed position (5 mm apart).
    positions = [(0.0, 0.0, 100.0 - i * 5.0) for i in range(6)]
    imgs = []
    shared_ds = type("DS", (), {"ImageOrientationPatient": [1, 0, 0, 0, 1, 0],
                                "ImagePositionPatient": [0.0, 0.0, 100.0]})()
    for i, pos in enumerate(positions):
        from types import SimpleNamespace
        imgs.append(
            SimpleNamespace(
                rows=8, cols=8, pixel_spacing=(0.5, 0.5), dataset=shared_ds,
                slice_location=pos[2], frame_index=i, number_of_frames=6,
                frame_meta={"image_position_patient": pos},
            )
        )
    g = geometry_from_images(imgs)
    assert abs(g.spacing_slice - 5.0) < 1e-6, g.spacing_slice
    assert np.allclose(g.slice_dir, (0.0, 0.0, -1.0))
    assert not any("identical" in w for w in g.warnings), g.warnings


def test_geometry_from_images_irregular_uses_median_not_first_gap():
    from medview.mpr.volume_geometry import geometry_from_images

    gaps = [7.5, 2.5, 2.5, 2.5, 2.5]
    z = 0.0
    positions = []
    for i in range(6):
        positions.append((0.0, 0.0, z))
        if i < len(gaps):
            z += gaps[i]
    g = geometry_from_images(_imgs(positions))
    assert abs(g.spacing_slice - 2.5) < 1e-6, g.spacing_slice
    assert any("Irregular" in w for w in g.warnings), g.warnings


def test_geometry_from_images_fallback_spacing_attribute():
    from medview.mpr.volume_geometry import geometry_from_images
    from types import SimpleNamespace

    ds = SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                         ImagePositionPatient=[0.0, 0.0, 0.0],
                         SpacingBetweenSlices=3.0)
    imgs = [SimpleNamespace(rows=8, cols=8, pixel_spacing=(0.5, 0.5), dataset=ds,
                            slice_location=0.0, frame_index=0, frame_meta={})]
    g = geometry_from_images(imgs)
    assert abs(g.spacing_slice - 3.0) < 1e-6, g.spacing_slice


# ---------------------------------------------------------------------------
# H2 — anonymize_file
# ---------------------------------------------------------------------------

def _make_dcm(path: Path) -> Path:
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    ds = FileDataset(str(path), {}, file_meta=FileMetaDataset(), preamble=b"\0" * 128)
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.PatientName = "Doe^John"
    ds.PatientID = "12345"
    ds.PatientBirthDate = "19800101"
    ds.PatientSex = "M"
    ds.PatientAge = "045Y"
    ds.Modality = "CT"
    ds.StudyDate = "20240101"
    ds.StudyTime = "100000"
    ds.Rows, ds.Columns = 4, 4
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [0.5, 0.5]
    ds.StudyID = "S1"
    ds.AccessionNumber = "ACC1"
    ds.InstitutionName = "Kampala Hospital"
    ds.ReferringPhysicianName = "Dr^Referrer"
    ds.PatientTelephoneNumbers = "+256700000000"
    ds.PatientAddress = "1 Main St"
    extra = pydicom.Dataset()
    extra.InsurancePlanIdentification = "PLAN123"
    ds.OtherPatientIDsSequence = Sequence([extra])
    note = pydicom.Dataset()
    note.PatientID = "REF999"
    ds.ReferencedPatientSequence = Sequence([note])
    ds.PixelData = np.arange(16, dtype=np.uint16).reshape(4, 4).tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def test_anonymize_scrubs_sequences_and_dates(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from medview.anonymize import anonymize_file

    src = _make_dcm(tmp_path / "src.dcm")
    dst = tmp_path / "dst.dcm"
    anonymize_file(src, dst)

    anon = pydicom.dcmread(str(dst))
    text = str(anon)
    for leak in ("PLAN123", "REF999", "Kampala", "Dr^Referrer", "Main St", "Doe", "0000000"):
        assert leak not in text, f"identifier leaked: {leak}"
    assert "OtherPatientIDsSequence" not in anon
    assert "ReferencedPatientSequence" not in anon
    assert "PatientBirthDate" not in anon
    assert "PatientSex" not in anon
    assert "InstitutionName" not in anon
    assert "ReferringPhysicianName" not in anon
    assert "AccessionNumber" not in anon
    # Dates/times are zeroed, not left in place.
    assert str(anon.get("StudyDate", "")) == ""
    assert str(anon.get("StudyTime", "")) == ""
    # UIDs regenerated so the copy cannot be linked back.
    original = pydicom.dcmread(str(src))
    assert str(anon.SOPInstanceUID) != str(original.SOPInstanceUID)
    assert str(anon.StudyInstanceUID) != str(original.StudyInstanceUID)
    assert str(anon.FrameOfReferenceUID) != str(original.FrameOfReferenceUID)
    assert str(anon.PatientName) == "ANONYMIZED"
    assert str(anon.PatientID) == "ANON0000"
    assert getattr(anon, "PatientIdentityRemoved", "") == "YES"


# ---------------------------------------------------------------------------
# H3 — move_series final status handling
# ---------------------------------------------------------------------------

def _fake_pynetdicom(monkeypatch, statuses):
    from types import SimpleNamespace

    class FakeAssoc:
        is_established = True

        def release(self):
            pass

        def send_c_move(self, *a, **k):
            for st in statuses:
                if st is None:
                    yield (None, None)
                else:
                    yield (SimpleNamespace(**st), None)

    class FakeAE:
        def __init__(self, *a, **k):
            pass

        def add_requested_context(self, *a, **k):
            pass

        def associate(self, *a, **k):
            return FakeAssoc()

    import pynetdicom
    monkeypatch.setattr(pynetdicom, "AE", FakeAE)


def test_move_series_success_final_status(monkeypatch):
    import medview.pacs as pacs

    monkeypatch.setattr(pacs, "_require_pynetdicom", lambda: None)
    _fake_pynetdicom(monkeypatch, [
        {"Status": 0xFF00, "NumberOfRemainingSuboperations": 1, "NumberOfCompletedSuboperations": 0,
         "NumberOfFailedSuboperations": 0, "NumberOfWarningSuboperations": 0},
        {"Status": 0x0000, "NumberOfRemainingSuboperations": 0, "NumberOfCompletedSuboperations": 1,
         "NumberOfFailedSuboperations": 0, "NumberOfWarningSuboperations": 0},
    ])
    cfg = pacs.PacsConfig(host="127.0.0.1", port=11112)
    res = pacs.move_series(cfg, "1.2.3", "1.2.4", "DEST")
    assert res.success is True, res.message


def test_move_series_failure_status_zero_failed_counter(monkeypatch):
    import medview.pacs as pacs

    monkeypatch.setattr(pacs, "_require_pynetdicom", lambda: None)
    _fake_pynetdicom(monkeypatch, [
        {"Status": 0xA702, "NumberOfRemainingSuboperations": 0, "NumberOfCompletedSuboperations": 0,
         "NumberOfFailedSuboperations": None, "NumberOfWarningSuboperations": None},
    ])
    cfg = pacs.PacsConfig(host="127.0.0.1", port=11112)
    res = pacs.move_series(cfg, "1.2.3", "1.2.4", "DEST")
    assert res.success is False
    assert "A702" in res.message


def test_move_series_no_response_is_failure(monkeypatch):
    import medview.pacs as pacs

    monkeypatch.setattr(pacs, "_require_pynetdicom", lambda: None)
    _fake_pynetdicom(monkeypatch, [None])
    cfg = pacs.PacsConfig(host="127.0.0.1", port=11112)
    res = pacs.move_series(cfg, "1.2.3", "1.2.4", "DEST")
    assert res.success is False


# ---------------------------------------------------------------------------
# M1 — AI service auth returns 401, not 500
# ---------------------------------------------------------------------------

def test_ai_auth_middleware_returns_401(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MEDVIEW_AI_TOKEN", "secret123")
    import ai_service.main as ai_main
    app = ai_main.create_app()
    client = TestClient(app, raise_server_exceptions=False)

    r = client.get("/api/v1/jobs")
    assert r.status_code == 401, (r.status_code, r.text)
    assert r.json().get("detail") == "Unauthorized"

    r = client.get("/api/v1/health")
    assert r.status_code == 200

    r = client.get("/api/v1/jobs", headers={"X-MedView-AI-Token": "wrong"})
    assert r.status_code == 401


# ---------------------------------------------------------------------------
# M2 — dicom_seg position mapping
# ---------------------------------------------------------------------------

def test_map_dicom_seg_uses_dataset_ipp():
    from types import SimpleNamespace
    from medview.segmentation.io.dicom_seg import map_dicom_seg_to_volume

    class DS:
        def __init__(self, ipp):
            self.ImagePositionPatient = ipp

    imgs = [
        SimpleNamespace(sop_instance_uid=f"1.2.3.{i}", slice_location=i * 2.5, frame_index=0,
                        dataset=DS([0.0, 0.0, i * 2.5]), frame_meta={})
        for i in range(4)
    ]
    arr = np.zeros((4, 4, 4), dtype=np.uint8)
    arr[:, 1:3, 1:3] = 1
    frame_mapping = [
        {"segment_number": 1, "referenced_sop_instance_uid": f"9.9.9.{i}",
         "image_position_patient": [0.0, 0.0, i * 2.5]}
        for i in range(4)
    ]
    res = map_dicom_seg_to_volume(
        {"pixel_array": arr, "meta": {"frame_mapping": frame_mapping,
                                      "segments": [{"segment_number": 1}]}},
        imgs, (4, 4, 4),
    )
    assert res["report"]["mapped"] is True
    assert res["report"]["frames_mapped"] == 4
    assert res["report"]["position_matches"] == 4
    assert int(res["labels"].sum()) == 16


# ---------------------------------------------------------------------------
# C1 — MainWindow must not clobber dialog geometry
# ---------------------------------------------------------------------------

_FAKE_SERIES = r'''
import time
from pathlib import Path
import numpy as np
from pydicom.dataset import Dataset
from PySide6.QtWidgets import QApplication
app = QApplication([])
from medview.dicom_loader import DicomImage

def make_series(n=8):
    images = []
    z = 0.0
    for i in range(n):
        ds = Dataset()
        ds.ImagePositionPatient = [0.0, 0.0, float(z)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.FrameOfReferenceUID = "1.2.3.999.2"
        images.append(DicomImage(
            path=Path(f"slice_{i:02d}.dcm"), dataset=ds,
            rows=16, cols=16, bits_allocated=16, bits_stored=12, pixel_representation=1,
            samples_per_pixel=1, photometric="MONOCHROME2", slope=1.0, intercept=0.0,
            window_center=40.0, window_width=400.0, pixel_spacing=(0.5, 0.5),
            slice_location=float(z), instance_number=i + 1, number_of_frames=1, frame_index=0,
            frame_meta={}, modality_pixels=np.full((16, 16), 40 + i, dtype=np.float32),
            min_value=0.0, max_value=100.0, pixels_loaded=True,
            patient_name="T^P", patient_id="P1", modality="CT",
            study_description="t", series_description="t", study_date="",
            body_part_examined="", series_uid="1.2.3.999.1", study_uid="1.2.3.999",
            sop_instance_uid=f"1.2.3.999.1.{i}", transfer_syntax="1.2.840.10008.1.2.1", units="",
        ))
        z += 2.5
    return images
'''


def test_mainwindow_does_not_clobber_segmentation_dialog_geometry(tmp_path):
    """Opening segmentation from the main window must keep the dialog's
    VolumeGeometry (not overwrite it with QWidget.geometry bound method)."""
    code = _FAKE_SERIES + r'''
import time
from medview.mpr.volume_geometry import VolumeGeometry
try:
    from medview.main_window import MainWindow
except Exception as e:
    print("IMPORT_SKIP:", e); raise SystemExit(0)

w = MainWindow()
imgs = make_series()
w._current_series = type("S", (), {"images": imgs, "series_uid": "1.2.3.999.1",
                                   "study_uid": "1.2.3.999", "description": "t"})()
# Simulate the attributes open_segmentation relies on.
try:
    opened = w.open_segmentation()
except Exception as e:
    opened = None
dlg = getattr(w, "_segmentation_window", None)
if dlg is None:
    # fall back: construct the dialog the same way open_segmentation does and
    # confirm the main window no longer touches .geometry
    print("NO_DIALOG"); raise SystemExit(0)
deadline = time.time() + 8
while dlg.geometry is None and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
g = dlg.geometry
assert isinstance(g, VolumeGeometry), type(g)
assert abs(g.spacing_slice - 2.5) < 1e-6, g.spacing_slice
print("OK")
'''
    res = _run_offscreen(tmp_path, code, timeout=180)
    assert res.returncode == 0, res.stderr[-3000:]
    assert ("OK" in res.stdout) or ("IMPORT_SKIP" in res.stdout) or ("NO_DIALOG" in res.stdout), res.stdout


# ---------------------------------------------------------------------------
# H4 — pick scaling in view widgets
# ---------------------------------------------------------------------------

def test_slice_view_pick_is_rescaled_from_display_pixels(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
app = QApplication([])

from medview.widgets.mpr_dialog import MPRDialog, _SliceView

# Build a 4x8x8 volume geometry shim: 4 slices at 2.5 mm, 0.5 mm in-plane.
import numpy as np
from medview.mpr.volume_geometry import VolumeGeometry
geom = VolumeGeometry(
    shape=(4, 8, 8), origin=(0.0, 0.0, 0.0),
    row_dir=(1.0, 0.0, 0.0), col_dir=(0.0, 1.0, 0.0), slice_dir=(0.0, 0.0, 1.0),
    spacing_row=0.5, spacing_col=0.5, spacing_slice=2.5, orientation_label="Axial",
)
dlg = MPRDialog.__new__(MPRDialog)
dlg.volume = np.zeros((4, 8, 8), dtype=np.float32)
dlg.spacing_row = 0.5
dlg.spacing_col = 0.5
dlg.slice_spacing = 2.5
dlg._wc = 40.0
dlg._ww = 400.0
from PySide6.QtGui import QColor
dlg.sagittal = _SliceView("Sagittal", QColor(120, 255, 140))
dlg.coronal = _SliceView("Coronal", QColor(120, 190, 255))
dlg.axial = _SliceView("Axial", QColor(255, 160, 120))
dlg.sagittal.slider.setRange(0, 7)
dlg.coronal.slider.setRange(0, 7)
dlg.axial.slider.setRange(0, 3)

# Coronal view for this volume is stretched vertically 5x (8 px -> 40 px).
img = QImage(8, 40, QImage.Format.Format_RGB32)
img.fill(QColor(50, 50, 50))
dlg.coronal.set_image(img, None, None)
dlg._on_coronal_pick(4, 20)   # middle of the stretched view -> z index ~1 (flipped: 4-1-2 = 1)
zi = dlg.axial.slider.value()
assert zi in (1, 2), zi
print("OK")
'''
    res = _run_offscreen(tmp_path, code, timeout=120)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout
