"""Renderer-independent segmentation ingestion and physical geometry gates."""
from __future__ import annotations

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("skimage")
pytest.importorskip("trimesh")
from medview.segmentation.engine3d import SegmentationRegistry
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions, _load_nifti_lps


def _save(path, data, affine=None, qform=None):
    affine = np.diag([-1.0, -1.5, 2.0, 1.0]) if affine is None else affine
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.set_sform(affine, code=1)
    image.set_qform(affine if qform is None else qform, code=1)
    nib.save(image, str(path))


def test_multilabel_ingestion_owns_one_label_and_reconstructs(tmp_path):
    data = np.zeros((20, 18, 16), dtype=np.uint8)
    data[3:9, 4:10, 5:11] = 5
    data[10:16, 7:13, 4:12] = 91
    path = tmp_path / "labels.nii.gz"
    _save(path, data)
    original_bytes = path.read_bytes()
    registry = SegmentationRegistry()
    with pytest.raises(ValueError, match="explicit"):
        registry.import_mask(path, segmentation_id="skull", name="Skull")
    _, reference, _ = _load_nifti_lps(path)
    record = registry.import_mask(path, segmentation_id="skull", name="Skull",
                                  label_value=91, reference_grid=reference,
                                  source_volume_id="study-1", category="Bone")
    assert record.mask_zyx.shape == (16, 18, 20)
    assert not record.mask_zyx.flags.writeable
    assert np.count_nonzero(record.mask_zyx) == np.count_nonzero(data == 91)
    assert record.metadata["reference_grid_matches"]
    assert not record.metadata["study_identity_verified"]
    with pytest.raises(ValueError):
        record.mask_zyx[0, 0, 0] = True
    with pytest.raises(ValueError, match="volume-correction scaling"):
        registry.reconstruct("skull", options=MeshBuildOptions())
    asset = registry.reconstruct("skull", options=MeshBuildOptions(
        smoothing_iterations=2, target_face_count=None, preserve_volume=False
    ), cache_dir=tmp_path / "cache")
    assert asset.glb_bytes[:4] == b"glTF"
    assert registry.mesh("skull") is asset
    assert path.read_bytes() == original_bytes
    np.testing.assert_array_equal(nib.load(path).dataobj, data)
    registry.remove("skull")
    assert not registry.list_records()
    assert registry.mesh("skull") is None


def test_qform_sform_disagreement_is_reported_and_requires_acknowledgement(tmp_path):
    data = np.zeros((12, 12, 12), dtype=np.uint8)
    data[2:8, 2:8, 2:8] = 1
    affine = np.diag([-1.0, -1.0, 2.0, 1.0])
    qform = affine.copy()
    qform[0, 3] = 12.0
    path = tmp_path / "ambiguous.nii.gz"
    _save(path, data, affine, qform)
    _, _, meta = _load_nifti_lps(path)
    assert meta["qform_sform_max_corner_difference_mm"] == pytest.approx(12.0)
    assert "qform_sform_warning" in meta
    registry = SegmentationRegistry()
    with pytest.raises(ValueError, match="qform and sform differ"):
        registry.import_mask(path, segmentation_id="a", name="A")
    record = registry.import_mask(path, segmentation_id="a", name="A",
                                  allow_geometry_warnings=True)
    assert record.metadata["geometry_warnings"]


def test_mismatched_reference_grid_is_not_silently_resampled(tmp_path):
    data = np.zeros((12, 12, 12), dtype=np.uint8)
    data[2:8, 2:8, 2:8] = 1
    path = tmp_path / "mask.nii.gz"
    _save(path, data)
    wrong = PatientGrid(shape_zyx=(12, 12, 12), spacing_xyz=(1, 1.5, 2),
                        origin_xyz=(99, 0, 0), direction_xyz=np.eye(3))
    with pytest.raises(ValueError, match="does not match"):
        SegmentationRegistry().import_mask(path, segmentation_id="a", name="A", reference_grid=wrong)


def test_nrrd_binary_import_uses_existing_geometry(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    mask = np.zeros((8, 9, 10), dtype=np.uint8)
    mask[2:6, 3:7, 4:8] = 1
    image = sitk.GetImageFromArray(mask)
    image.SetSpacing((0.7, 1.2, 2.3))
    image.SetOrigin((-5.0, 10.0, 30.0))
    path = tmp_path / "one.nrrd"
    sitk.WriteImage(image, str(path))
    record = SegmentationRegistry().import_mask(path, segmentation_id="one", name="One")
    np.testing.assert_array_equal(record.mask_zyx, mask)
    assert record.grid.spacing_xyz == pytest.approx((0.7, 1.2, 2.3))
    assert record.grid.origin_xyz == pytest.approx((-5, 10, 30))
