import numpy as np
from pathlib import Path

from ai_service.models.adapters import SpleenCTAdapter
from medview.ai.volume_export import build_geometry_manifest, export_volume_for_ai


class FakeImage:
    modality = "CT"
    patient_id = "P1"
    study_uid = "1.2.3"
    series_uid = "1.2.3.4"
    sop_instance_uid = "1.2.3.4.5"
    slope = 1.0
    intercept = 0.0
    class D:
        FrameOfReferenceUID = "1.2.840"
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


def test_spleen_adapter_defaults():
    a = SpleenCTAdapter()
    assert a.model_id == "spleen_ct_segmentation"
    assert a.label_map.get("1") == "spleen"
    params = a.prepare_parameters({"threshold": 0.5})
    assert params["threshold"] == 0.5


def test_volume_export_manifest(tmp_path: Path):
    vol = np.zeros((8, 16, 16), dtype=np.float32)
    images = [FakeImage() for _ in range(8)]
    manifest = build_geometry_manifest(images, vol, FakeGeom())
    assert manifest["shape_zyx"] == [8, 16, 16]
    assert manifest["spacing_zyx_mm"] == [2.0, 1.0, 1.0]
    out = export_volume_for_ai(vol, images, FakeGeom(), tmp_path)
    assert Path(out["input_path"]).exists()
    assert Path(out["manifest_path"]).exists()


def test_nifti_round_trip_if_available(tmp_path: Path):
    try:
        import SimpleITK  # noqa: F401
    except Exception:
        try:
            import nibabel  # noqa: F401
        except Exception:
            import pytest
            pytest.skip("No NIfTI backend installed")
    from medview.segmentation.io.nifti_io import save_nifti, load_nifti
    vol = np.random.RandomState(0).randn(4, 8, 8).astype(np.float32)
    path = tmp_path / "test.nii.gz"
    save_nifti(path, vol, geometry={"spacing_zyx_mm":[2.0,1.0,1.0], "origin_xyz_mm":[10.0,20.0,30.0]})
    arr, meta = load_nifti(path)
    assert arr.shape == (4, 8, 8)
    assert "spacing_zyx_mm" in meta


def test_nrrd_round_trip_if_available(tmp_path: Path):
    try:
        import SimpleITK  # noqa: F401
    except Exception:
        import pytest
        pytest.skip("SimpleITK not installed")
    from medview.segmentation.io.nrrd_io import save_nrrd, load_nrrd
    vol = np.random.RandomState(0).randn(4, 8, 8).astype(np.float32)
    path = tmp_path / "test.nrrd"
    save_nrrd(path, vol, geometry={"spacing_zyx_mm":[2.0,1.0,1.0], "origin_xyz_mm":[10.0,20.0,30.0]})
    arr, meta = load_nrrd(path)
    assert arr.shape == (4, 8, 8)
