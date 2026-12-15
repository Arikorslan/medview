from pathlib import Path
import numpy as np
import pytest

from medview.segmentation.io.nifti_io import export_labelmap_nifti, import_labelmap_nifti
from medview.segmentation.io.nrrd_io import save_nrrd, load_nrrd


def _has_nifti_backend() -> bool:
    try:
        import SimpleITK  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import nibabel  # noqa: F401
        return True
    except Exception:
        return False


def _has_nrrd_backend() -> bool:
    try:
        import SimpleITK  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import nrrd  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_nifti_backend(), reason="No NIfTI backend (SimpleITK/nibabel) installed")
def test_nifti_roundtrip_labels(tmp_path: Path):
    labels = np.zeros((4, 5, 6), dtype=np.uint16)
    labels[1, 2, 3] = 1
    labels[2, :, :] = 2
    out = tmp_path / "seg.nii.gz"
    export_labelmap_nifti(out, labels, geometry={"spacing_zyx_mm": [2.0, 1.0, 1.0], "origin_xyz_mm": [0, 0, 0], "row_dir_xyz":[1,0,0], "col_dir_xyz":[0,1,0], "slice_dir_xyz":[0,0,1]})
    got, meta = import_labelmap_nifti(out)
    assert got.shape == labels.shape
    assert set(np.unique(got).tolist()) == {0, 1, 2}
    assert np.array_equal(got.astype(np.uint16), labels)


@pytest.mark.skipif(not _has_nrrd_backend(), reason="No NRRD backend (SimpleITK/pynrrd) installed")
def test_nrrd_roundtrip_labels(tmp_path: Path):
    labels = np.zeros((3, 4, 5), dtype=np.uint16)
    labels[0, 1, 2] = 1
    labels[2, 3, 4] = 3
    out = tmp_path / "seg.nrrd"
    save_nrrd(out, labels, geometry={"spacing_zyx_mm": [2.5, 1.5, 0.8], "origin_xyz_mm": [10, 20, 30], "row_dir_xyz":[1,0,0], "col_dir_xyz":[0,1,0], "slice_dir_xyz":[0,0,1]})
    got, meta = load_nrrd(out)
    assert got.shape == labels.shape
    assert set(np.unique(got).tolist()) == {0, 1, 3}
    assert np.array_equal(got.astype(np.uint16), labels)
