"""Regression coverage for preview fallbacks when SDF reconstruction fails."""
from __future__ import annotations

import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.mesh_reconstruction import (
    MeshBuildOptions,
    build_preview_organ_glb,
)

pytest.importorskip("trimesh")
pytest.importorskip("skimage")
pytest.importorskip("scipy")


def test_preview_retries_thin_organ_with_lower_sdf_sigma(tmp_path):
    mask = np.zeros((32, 32, 32), dtype=np.uint8)
    mask[15:17, 15:17, 15:17] = 1
    grid = PatientGrid(
        shape_zyx=mask.shape,
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=np.eye(3),
    )
    options = MeshBuildOptions(
        isotropic_spacing_mm=1.0,
        surface_method="sdf",
        sdf_sigma_mm=2.5,
        taubin_iterations=0,
        target_face_count=None,
        preserve_volume=False,
    )

    asset = build_preview_organ_glb(
        mask, grid, organ_id="tiny-organ", name="Tiny organ",
        options=options, cache_dir=tmp_path,
    )

    assert asset.face_count > 0
    assert asset.metadata["sdf_sigma_mm"] < options.sdf_sigma_mm
    assert asset.metadata["sdf_sigma_mm"] == pytest.approx(0.625)
    assert int(np.count_nonzero(mask)) == 8  # the source labelmap is unchanged


def test_preview_keeps_mesh_smoothing_when_sdf_memory_guard_trips(tmp_path):
    mask = np.zeros((32, 32, 32), dtype=np.uint8)
    z, y, x = np.ogrid[:32, :32, :32]
    mask[((z - 16) ** 2 / 100 + (y - 16) ** 2 / 64 + (x - 16) ** 2 / 36) <= 1] = 1
    original = mask.copy()
    grid = PatientGrid(
        shape_zyx=mask.shape,
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction_xyz=np.eye(3),
    )
    options = MeshBuildOptions(
        isotropic_spacing_mm=1.0,
        surface_method="sdf",
        sdf_sigma_mm=0.0,
        max_sdf_working_bytes=1024,
        smoothing_iterations=0,
        taubin_iterations=20,
        target_face_count=None,
        preserve_volume=False,
    )
    progress = []

    asset = build_preview_organ_glb(
        mask,
        grid,
        organ_id="large-vessel-network",
        name="Vessel network",
        options=options,
        cache_dir=tmp_path,
        progress=lambda value, total, message: progress.append((value, total, message)),
    )

    assert asset.face_count > 0
    assert asset.metadata["surface_method"] == "binary"
    assert asset.metadata["requested_surface_method"] == "sdf"
    assert asset.metadata["preview_fallback_reason"] == "sdf_working_memory_limit"
    assert asset.metadata["options"]["smoothing_iterations"] == 0
    assert asset.metadata["taubin_iterations"] == 20
    assert asset.metadata["smoothing_method"].startswith("Taubin surface smoothing")
    assert any("configured mesh smoothing" in message for _, _, message in progress)
    assert any("working-memory limit" in warning for warning in asset.metadata["warnings"])
    assert any("Applied 20 Taubin mesh-smoothing passes" in warning for warning in asset.metadata["warnings"])
    np.testing.assert_array_equal(mask, original)
