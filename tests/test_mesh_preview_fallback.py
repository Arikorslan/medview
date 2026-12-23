"""Regression coverage for small TotalSegmentator organs that vanish under SDF blur."""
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
