"""Independent tests for NIfTI-to-GLB patient-space reconstruction."""
from __future__ import annotations

from io import BytesIO
import json
import struct

import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.mesh_reconstruction import (
    GLTF_Y_UP_TO_LPS,
    MeshBuildOptions,
    _load_nifti_lps,
    build_organ_glb,
    build_organ_glb_from_nifti,
    preview_mesh_options,
)

nib = pytest.importorskip("nibabel")
trimesh = pytest.importorskip("trimesh")
pytest.importorskip("skimage")


def _ellipsoid(shape_xyz: tuple[int, int, int], center_xyz, radii_xyz) -> np.ndarray:
    x, y, z = np.ogrid[
        : shape_xyz[0],
        : shape_xyz[1],
        : shape_xyz[2],
    ]
    cx, cy, cz = center_xyz
    rx, ry, rz = radii_xyz
    return (
        ((x - cx) / rx) ** 2
        + ((y - cy) / ry) ** 2
        + ((z - cz) / rz) ** 2
        <= 1.0
    ).astype(np.uint8)


def _write_nifti(path, data_xyz: np.ndarray, affine_ras: np.ndarray) -> None:
    image = nib.Nifti1Image(data_xyz, affine_ras)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine_ras, code=1)
    image.set_sform(affine_ras, code=1)
    nib.save(image, str(path))


def _load_glb_mesh(payload: bytes) -> trimesh.Trimesh:
    loaded = trimesh.load(BytesIO(payload), file_type="glb", force="mesh", process=False)
    assert isinstance(loaded, trimesh.Trimesh)
    return loaded


def test_nifti_glb_retains_ras_affine_patient_lps_bounds_and_clinical_mask(tmp_path):
    mask_xyz = _ellipsoid((32, 30, 26), (14, 12, 10), (7, 5, 6))
    original = mask_xyz.copy()
    affine_ras = np.asarray(
        [
            [0.0, -1.7, 0.0, 142.0],
            [1.2, 0.0, 0.0, -81.0],
            [0.0, 0.0, 2.5, 34.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    nifti_path = tmp_path / "liver.nii.gz"
    _write_nifti(nifti_path, mask_xyz, affine_ras)

    array_zyx, source_grid, input_metadata = _load_nifti_lps(nifti_path)
    np.testing.assert_array_equal(array_zyx, np.transpose(original, (2, 1, 0)))
    assert source_grid.coordinate_system == "LPS"
    assert source_grid.shape_zyx == (26, 30, 32)
    assert source_grid.spacing_xyz == pytest.approx((1.2, 1.7, 2.5))
    assert source_grid.origin_xyz == pytest.approx((-142.0, 81.0, 34.0))
    assert input_metadata["nifti_spatial_unit"] == "mm"
    assert input_metadata["nifti_axis_codes"] == ["A", "L", "S"]
    assert input_metadata["qform_code"] == 1
    assert input_metadata["sform_code"] == 1
    np.testing.assert_allclose(
        np.asarray(input_metadata["affine_lps_mm"]),
        np.diag((-1.0, -1.0, 1.0, 1.0)) @ affine_ras,
        atol=1e-8,
    )

    options = MeshBuildOptions(
        smoothing_iterations=3,
        target_face_count=30_000,
        preserve_volume=True,
    )
    asset = build_organ_glb_from_nifti(
        nifti_path,
        organ_id="liver",
        name="Liver",
        options=options,
        cache_dir=tmp_path / "cache",
    )
    assert asset.glb_bytes[:4] == b"glTF"
    json_length = struct.unpack_from("<I", asset.glb_bytes, 12)[0]
    gltf = json.loads(asset.glb_bytes[20:20 + json_length])
    assert all("NORMAL" in primitive["attributes"]
               for item in gltf["meshes"] for primitive in item["primitives"])
    assert asset.source_grid.origin_xyz == pytest.approx((-142.0, 81.0, 34.0))
    assert asset.source_voxel_count == int(np.count_nonzero(original))
    assert asset.face_count <= options.target_face_count
    assert asset.watertight
    assert not asset.cache_hit
    assert asset.bounds_lps_mm[0][0] < -100.0  # no independent organ recentering
    assert any("Display smoothing" in warning for warning in asset.metadata["warnings"])
    np.testing.assert_array_equal(mask_xyz, original)

    mesh = _load_glb_mesh(asset.glb_bytes)
    assert len(mesh.faces) == asset.face_count
    vertices_lps = np.asarray(mesh.vertices) @ GLTF_Y_UP_TO_LPS.T
    bounds_lps = np.stack((vertices_lps.min(axis=0), vertices_lps.max(axis=0)))
    np.testing.assert_allclose(bounds_lps[0], asset.bounds_lps_mm[0], atol=1e-4)
    np.testing.assert_allclose(bounds_lps[1], asset.bounds_lps_mm[1], atol=1e-4)
    assert np.isfinite(mesh.vertex_normals).all()


def test_cache_hit_keeps_affine_provenance_and_marks_cache_status(tmp_path):
    mask_xyz = _ellipsoid((22, 20, 18), (10, 9, 8), (5, 5, 4))
    affine = np.diag((1.5, 2.0, 2.5, 1.0))
    affine[:3, 3] = (76.0, -38.0, 55.0)
    nifti_path = tmp_path / "organ.nii.gz"
    _write_nifti(nifti_path, mask_xyz, affine)
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=20_000)
    cache_dir = tmp_path / "cache"

    first = build_organ_glb_from_nifti(
        nifti_path, organ_id="organ", options=options, cache_dir=cache_dir
    )
    second = build_organ_glb_from_nifti(
        nifti_path, organ_id="organ", options=options, cache_dir=cache_dir
    )
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.glb_bytes == second.glb_bytes
    assert second.source_grid.origin_xyz == pytest.approx((-76.0, 38.0, 55.0))
    assert '"cache_hit":true' in second.metadata_json()
    assert '"coordinate_system_input":"LPS mm"' in second.metadata_json()


def test_individual_organs_keep_shared_patient_grid_offsets_without_recenter(tmp_path):
    grid = PatientGrid(
        shape_zyx=(36, 34, 40),
        spacing_xyz=(1.1, 1.6, 2.2),
        origin_xyz=(-131.0, 42.0, 18.0),
        direction_xyz=np.eye(3),
    )
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=30_000)
    mask_a = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask_b = np.zeros_like(mask_a)
    # The masks have the same shape but are separated by a shared-grid +X offset.
    mask_a[11:22, 9:23, 7:19] = 1
    mask_b[11:22, 9:23, 22:34] = 1
    asset_a = build_organ_glb(
        mask_a, grid, organ_id="organ-a", options=options, cache_dir=tmp_path / "cache"
    )
    asset_b = build_organ_glb(
        mask_b, grid, organ_id="organ-b", options=options, cache_dir=tmp_path / "cache"
    )
    center_a = np.mean(_load_glb_mesh(asset_a.glb_bytes).vertices, axis=0)
    center_b = np.mean(_load_glb_mesh(asset_b.glb_bytes).vertices, axis=0)
    delta_lps = (center_b - center_a) @ GLTF_Y_UP_TO_LPS.T
    np.testing.assert_allclose(delta_lps, (16.5, 0.0, 0.0), atol=0.35)
    assert asset_a.bounds_lps_mm[0][0] < -110
    assert asset_b.bounds_lps_mm[0][0] > asset_a.bounds_lps_mm[0][0]
    assert np.array_equal(mask_a[11:22, 9:23, 7:19], np.ones((11, 14, 12)))


def test_preview_smoothing_uses_isotropic_display_mesh_and_preserves_source_mask(tmp_path):
    grid = PatientGrid(
        shape_zyx=(24, 28, 32),
        spacing_xyz=(0.8, 0.8, 2.4),
        origin_xyz=(-12.0, 8.0, 15.0),
        direction_xyz=np.eye(3),
    )
    z, y, x = np.ogrid[:24, :28, :32]
    source = (
        ((x - 16) / 10) ** 2
        + ((y - 14) / 9) ** 2
        + ((z - 12) / 8) ** 2
        <= 1
    ).astype(np.uint8)
    original = source.copy()
    options = preview_mesh_options(grid)

    asset = build_organ_glb(
        source,
        grid,
        organ_id="preview-organ",
        options=options,
        cache_dir=tmp_path / "cache",
    )

    assert options.isotropic_spacing_mm == pytest.approx(0.8)
    assert asset.metadata["display_grid"]["spacing_xyz_mm"] == pytest.approx([0.8] * 3)
    assert asset.metadata["sdf_sigma_mm"] == pytest.approx(1.5)
    assert asset.metadata["taubin_iterations"] == 20
    assert asset.vertex_count > 0 and asset.face_count > 0
    np.testing.assert_array_equal(source, original)


def test_mesh_service_rejects_empty_multilabel_and_shape_mismatch(tmp_path):
    grid = PatientGrid(
        shape_zyx=(12, 12, 12),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=np.eye(3),
    )
    with pytest.raises(ValueError, match="empty"):
        build_organ_glb(np.zeros(grid.shape_zyx, dtype=np.uint8), grid, organ_id="empty")

    multi_label = np.zeros(grid.shape_zyx, dtype=np.uint8)
    multi_label[2:6, 2:6, 2:6] = 1
    multi_label[7:10, 7:10, 7:10] = 2
    with pytest.raises(ValueError, match="multiple distinct"):
        build_organ_glb(multi_label, grid, organ_id="labels")

    with pytest.raises(ValueError, match="does not match"):
        build_organ_glb(np.ones((10, 10, 10), dtype=np.uint8), grid, organ_id="shape")


def test_isotropic_display_resampling_preserves_source_mask_and_affine(tmp_path):
    mask_zyx = np.zeros((18, 20, 24), dtype=np.uint8)
    mask_zyx[4:14, 5:16, 6:18] = 1
    original = mask_zyx.copy()
    grid = PatientGrid(
        shape_zyx=mask_zyx.shape,
        spacing_xyz=(1.2, 1.8, 2.4),
        origin_xyz=(-93.0, 24.0, 17.0),
        direction_xyz=np.eye(3),
    )
    asset = build_organ_glb(
        mask_zyx,
        grid,
        organ_id="resampled-display",
        options=MeshBuildOptions(
            isotropic_spacing_mm=1.0,
            smoothing_iterations=0,
            target_face_count=25_000,
        ),
        cache_dir=tmp_path / "cache",
    )
    assert asset.source_grid.spacing_xyz == pytest.approx((1.2, 1.8, 2.4))
    assert asset.source_grid.origin_xyz == pytest.approx((-93.0, 24.0, 17.0))
    assert asset.metadata["display_grid"]["spacing_xyz_mm"] == pytest.approx((1.0, 1.0, 1.0))
    assert asset.source_voxel_count == int(np.count_nonzero(original))
    np.testing.assert_array_equal(mask_zyx, original)
    assert asset.bounds_lps_mm[0][0] < -80.0


def test_glb_export_obeys_configured_face_limit(tmp_path):
    pytest.importorskip("fast_simplification")
    grid = PatientGrid(
        shape_zyx=(32, 32, 32),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(23.0, -44.0, 12.0),
        direction_xyz=np.eye(3),
    )
    mask = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask[4:28, 5:27, 6:26] = 1
    limit = 300
    asset = build_organ_glb(
        mask,
        grid,
        organ_id="large",
        options=MeshBuildOptions(smoothing_iterations=0, target_face_count=limit),
        cache_dir=tmp_path / "cache",
    )
    assert asset.face_count <= limit
    assert asset.metadata["options"]["target_face_count"] == limit


def test_physical_edge_weighting_reduces_displacement_on_anisotropic_mesh(tmp_path):
    z, y, x = np.ogrid[:18, :48, :48]
    mask = ((((z - 9) * 5.0) ** 2 + ((y - 24) * 0.7) ** 2
             + ((x - 24) * 0.7) ** 2) < 14.0 ** 2).astype(np.uint8)
    grid = PatientGrid(shape_zyx=mask.shape, spacing_xyz=(0.7, 0.7, 5.0),
                       origin_xyz=(0, 0, 0), direction_xyz=np.eye(3))
    results = {}
    for weighting in ('equal', 'inverse_edge_length'):
        options = MeshBuildOptions(
            smoothing_iterations=8, smoothing_sigma_max_mm=0.5,
            taubin_iterations=32, taubin_weighting=weighting,
            target_face_count=None, preserve_volume=False, detail_protection=False,
        )
        results[weighting] = build_organ_glb(
            mask, grid, organ_id=weighting, options=options,
            cache_dir=tmp_path / weighting,
        ).metadata
    assert results['inverse_edge_length']['options']['taubin_weighting'] == 'inverse_edge_length'
    assert results['inverse_edge_length']['smoothing_displacement_p95_mm'] < (
        results['equal']['smoothing_displacement_p95_mm'] * 0.75
    )
    assert results['inverse_edge_length']['smoothing_volume_change_percent'] < (
        results['equal']['smoothing_volume_change_percent']
    )


def test_explicit_smoothing_reports_component_merge_without_silently_reverting(tmp_path):
    grid = PatientGrid(shape_zyx=(20, 20, 30), spacing_xyz=(1, 1, 1),
                       origin_xyz=(0, 0, 0), direction_xyz=np.eye(3))
    mask = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask[6:14, 6:14, 4:11] = 1
    mask[6:14, 6:14, 12:19] = 1
    options = MeshBuildOptions(
        smoothing_iterations=30, smoothing_sigma_max_mm=1.0,
        taubin_iterations=0, target_face_count=None, preserve_volume=False,
        detail_protection=False,
    )
    asset = build_organ_glb(mask, grid, organ_id='two-components', options=options,
                            cache_dir=tmp_path)
    assert asset.metadata['component_qa_available'] is True
    assert asset.metadata['source_components_6_connected'] == 2
    assert asset.metadata['display_field_components_6_connected'] == 1
    assert asset.metadata['options']['smoothing_iterations'] == 30
    assert any('changed the six-connected component count from 2 to 1' in warning
               for warning in asset.metadata['warnings'])


def test_boundary_contact_warns_that_padded_surface_can_be_artificial(tmp_path):
    grid = PatientGrid(shape_zyx=(12, 12, 12), spacing_xyz=(1, 1, 1),
                       origin_xyz=(0, 0, 0), direction_xyz=np.eye(3))
    mask = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask[0:5, 4:9, 4:9] = 1
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=None,
                               preserve_volume=False)
    first = build_organ_glb(mask, grid, organ_id='edge', options=options, cache_dir=tmp_path)
    assert first.metadata['source_mask_boundary_faces'] == ['z-min']
    assert any('artificial caps' in warning for warning in first.metadata['warnings'])
    second = build_organ_glb(mask, grid, organ_id='edge', options=options, cache_dir=tmp_path)
    assert second.cache_hit
    assert second.metadata['source_mask_boundary_faces'] == ['z-min']


def test_rejects_decimation_that_opens_a_closed_surface(tmp_path, monkeypatch):
    grid = PatientGrid(shape_zyx=(20, 20, 20), spacing_xyz=(1, 1, 1),
                       origin_xyz=(0, 0, 0), direction_xyz=np.eye(3))
    mask = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask[3:17, 3:17, 3:17] = 1

    def open_mesh(self, **_kwargs):
        result = self.copy()
        result.update_faces(np.arange(len(result.faces) - 1))
        return result

    monkeypatch.setattr(trimesh.Trimesh, 'simplify_quadric_decimation', open_mesh)
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=100,
                               preserve_volume=False, reject_topology_regression=True)
    with pytest.raises(RuntimeError, match='opened a previously watertight surface'):
        build_organ_glb(mask, grid, organ_id='closed', options=options, cache_dir=tmp_path)


def test_corrupt_cached_glb_is_rebuilt_before_reuse(tmp_path):
    grid = PatientGrid(shape_zyx=(12, 12, 12), spacing_xyz=(1, 1, 1),
                       origin_xyz=(0, 0, 0), direction_xyz=np.eye(3))
    mask = np.zeros(grid.shape_zyx, dtype=np.uint8)
    mask[3:9, 3:9, 3:9] = 1
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=None,
                               preserve_volume=False)
    first = build_organ_glb(mask, grid, organ_id='organ', options=options, cache_dir=tmp_path)
    path = tmp_path / f'{first.cache_key}.glb'
    corrupted = bytearray(first.glb_bytes)
    corrupted[-1] ^= 0x01
    path.write_bytes(corrupted)
    rebuilt = build_organ_glb(mask, grid, organ_id='organ', options=options, cache_dir=tmp_path)
    assert rebuilt.cache_hit is False
    assert rebuilt.glb_bytes == first.glb_bytes
    assert path.read_bytes() == first.glb_bytes
    assert build_organ_glb(mask, grid, organ_id='organ', options=options,
                           cache_dir=tmp_path).cache_hit is True
