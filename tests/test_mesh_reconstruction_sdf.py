"""Opt-in SDF extraction integration tests for the active mesh reconstruction service."""
from __future__ import annotations

import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.mesh_reconstruction import MeshBuildOptions, build_organ_glb

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("skimage")
pytest.importorskip("scipy")


def _sphere_mask(shape_xyz=(28, 26, 20), center=(13.0, 12.0, 9.0), radii=(7.0, 6.0, 4.0)):
    x, y, z = np.ogrid[:shape_xyz[0], :shape_xyz[1], :shape_xyz[2]]
    cx, cy, cz = center
    rx, ry, rz = radii
    return ((((x-cx)/rx)**2 + ((y-cy)/ry)**2 + ((z-cz)/rz)**2) <= 1).astype(np.uint8)


def _grid_for(mask_zyx, spacing=(1.0, 1.0, 2.0), direction=None):
    return PatientGrid(
        shape_zyx=tuple(mask_zyx.shape),
        spacing_xyz=spacing,
        origin_xyz=(17.0, -21.0, 43.0),
        direction_xyz=np.eye(3) if direction is None else direction,
    )


def _settings(**kwargs):
    base = dict(smoothing_iterations=0, taubin_iterations=0, target_face_count=None,
                preserve_volume=False)
    base.update(kwargs)
    return MeshBuildOptions(**base)


def test_sdf_zero_level_glb_matches_binary_surface_geometry_and_preserves_mask(tmp_path):
    mask_xyz = _sphere_mask()
    mask_zyx = np.transpose(mask_xyz, (2, 1, 0)).copy()
    original = mask_zyx.copy()
    grid = _grid_for(mask_zyx)
    binary = build_organ_glb(mask_zyx, grid, organ_id="binary",
        options=_settings(surface_method="binary"), cache_dir=tmp_path / "binary")
    sdf = build_organ_glb(mask_zyx, grid, organ_id="sdf",
        options=_settings(surface_method="sdf", sdf_sigma_mm=0.0), cache_dir=tmp_path / "sdf")

    np.testing.assert_array_equal(mask_zyx, original)
    assert sdf.metadata["surface_method"] == "sdf"
    assert sdf.metadata["sdf_sigma_mm"] == 0.0
    assert sdf.metadata["sdf_grid_shape_zyx"] is not None
    assert sdf.metadata["sdf_estimated_peak_bytes"] > 0
    assert sdf.vertex_count > 0 and sdf.face_count > 0
    # Centre-sampled EDT zero crossing is subvoxel-close, not bit-identical.
    np.testing.assert_allclose(sdf.bounds_lps_mm, binary.bounds_lps_mm, atol=0.35)
    assert any("does not add anatomical information" in w for w in sdf.metadata["warnings"])


def test_sdf_sigma_is_explicit_display_only_and_recorded_in_glb_metadata(tmp_path):
    mask_zyx = np.transpose(_sphere_mask(), (2, 1, 0)).copy()
    original = mask_zyx.copy()
    result = build_organ_glb(mask_zyx, _grid_for(mask_zyx), organ_id="sdf-smooth",
        options=_settings(surface_method="sdf", sdf_sigma_mm=0.35), cache_dir=tmp_path)
    np.testing.assert_array_equal(mask_zyx, original)
    assert result.metadata["sdf_sigma_mm"] == pytest.approx(0.35)
    assert result.metadata["smoothing_method"].startswith("physical signed-distance field")
    assert any("Display-only field smoothing" in w for w in result.metadata["warnings"])


def test_sdf_rejects_sheared_grid_instead_of_using_wrong_distance_metric(tmp_path):
    mask_zyx = np.transpose(_sphere_mask(), (2, 1, 0))
    direction = np.eye(3)
    direction[0, 1] = 0.1
    with pytest.raises(ValueError, match="orthogonal grid"):
        build_organ_glb(mask_zyx, _grid_for(mask_zyx, direction=direction),
            organ_id="sheared", options=_settings(surface_method="sdf"), cache_dir=tmp_path)


def test_sdf_options_validate_method_sigma_and_memory_budget():
    with pytest.raises(ValueError, match="Surface method"):
        MeshBuildOptions(surface_method="flying_edges")
    with pytest.raises(ValueError, match="SDF sigma"):
        MeshBuildOptions(surface_method="sdf", sdf_sigma_mm=-0.1)
    with pytest.raises(ValueError, match="working memory"):
        MeshBuildOptions(surface_method="sdf", max_sdf_working_bytes=0)


def test_sdf_memory_limit_fails_safely_before_field_allocation(tmp_path):
    mask_zyx = np.transpose(_sphere_mask(), (2, 1, 0))
    with pytest.raises(ValueError, match="SDF working-memory estimate"):
        build_organ_glb(mask_zyx, _grid_for(mask_zyx), organ_id="bounded-sdf",
            options=_settings(surface_method="sdf", max_sdf_working_bytes=1024),
            cache_dir=tmp_path)
