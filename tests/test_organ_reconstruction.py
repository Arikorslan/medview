"""Physical-space tests for individual organ NIfTI display reconstruction."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def test_nifti_ras_affine_is_normalized_to_lps_mm():
    from medview.segmentation.organ_reconstruction import grid_from_nifti_metadata

    affine_ras = np.asarray(
        [
            [0.8, 0.0, 0.0, 41.0],
            [0.0, 1.3, 0.0, -22.0],
            [0.0, 0.0, 2.5, 17.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    grid = grid_from_nifti_metadata(
        {
            "format": "nifti",
            "affine_ras": affine_ras.tolist(),
            "coordinate_system": "RAS",
            "spatial_unit_scale_to_mm": 1.0,
        },
        (6, 8, 10),
    )
    assert grid.coordinate_system == "LPS"
    assert np.allclose(grid.spacing_xyz, (0.8, 1.3, 2.5))
    assert np.allclose(grid.origin_xyz, (-41.0, 22.0, 17.0))
    assert np.allclose(grid.direction_xyz, np.diag((-1.0, -1.0, 1.0)))
    assert np.allclose(grid.point_lps((2, 3, 4)), (-42.6, 18.1, 27.0))


def test_physical_resampling_handles_flipped_axes_and_preserves_source_volume():
    from medview.segmentation.organ_reconstruction import (
        OrganDisplayOptions,
        PatientGrid,
        prepare_organ_mask,
    )

    reference = PatientGrid(
        (7, 9, 11), (0.7, 1.2, 2.0), (30.0, -10.0, 5.0), np.eye(3)
    )
    source_direction = np.diag((-1.0, 1.0, 1.0))
    source_origin = (30.0 + (11 - 1) * 0.7, -10.0, 5.0)
    source = PatientGrid(
        reference.shape_zyx,
        reference.spacing_xyz,
        source_origin,
        source_direction,
    )
    organ = np.zeros(source.shape_zyx, dtype=np.uint8)
    organ[3, 4, 8] = 1
    original = organ.copy()
    metadata = {
        "spacing_xyz": source.spacing_xyz,
        "origin_xyz_mm": source.origin_xyz,
        "direction_xyz": source.direction_xyz.tolist(),
        "coordinate_system": "LPS",
    }

    result = prepare_organ_mask(
        organ,
        metadata,
        reference,
        organ_id="liver",
        name="Liver",
        options=OrganDisplayOptions(),
    )
    assert np.array_equal(organ, original), "display preparation must not edit the source mask"
    assert result.original_mask is organ
    assert result.original_voxel_count == 1
    assert result.original_voxel_volume_mm3 == pytest.approx(1.68)
    assert result.original_volume_mm3 == pytest.approx(1.68)
    assert np.argwhere(result.aligned_mask_zyx != 0).tolist() == [[3, 4, 2]]
    assert result.validation["physical_coordinate_system"] == "LPS"
    assert not result.validation["source_grid_matches_ct"]
    assert any("resampled in LPS physical space" in warning for warning in result.warnings)


def test_other_organ_overlap_is_reported_and_out_of_fov_mask_is_rejected():
    from medview.segmentation.organ_reconstruction import (
        PatientGrid,
        prepare_organ_mask,
    )

    grid = PatientGrid((10, 12, 14), (1.0, 1.0, 1.5), (0.0, 0.0, 0.0), np.eye(3))
    metadata = {
        "spacing_xyz": grid.spacing_xyz,
        "origin_xyz_mm": grid.origin_xyz,
        "direction_xyz": grid.direction_xyz.tolist(),
        "coordinate_system": "LPS",
    }
    liver = np.zeros(grid.shape_zyx, dtype=np.uint8)
    liver[2:6, 3:8, 4:9] = 1
    first = prepare_organ_mask(
        liver,
        metadata,
        grid,
        organ_id="liver",
        name="Liver",
    )
    duplicate = prepare_organ_mask(
        liver.copy(),
        metadata,
        grid,
        organ_id="liver-copy",
        name="Duplicate Liver",
        existing_organs=(first,),
    )
    assert any("Physical-space overlap with Liver" in item for item in duplicate.warnings)

    outside_meta = dict(metadata)
    outside_meta["origin_xyz_mm"] = (1000.0, 1000.0, 1000.0)
    with pytest.raises(ValueError, match="No.*foreground voxels fall inside the source CT"):
        prepare_organ_mask(
            liver,
            outside_meta,
            grid,
            organ_id="outside",
            name="Outside",
        )


def test_isotropic_resampling_and_refinement_are_display_only():
    from medview.segmentation.organ_reconstruction import (
        OrganDisplayOptions,
        PatientGrid,
        prepare_organ_mask,
    )

    grid = PatientGrid(
        (15, 18, 20),
        (0.8, 1.1, 2.4),
        (12.0, -25.0, 9.0),
        np.eye(3),
    )
    source = np.zeros(grid.shape_zyx, dtype=np.uint8)
    source[4:10, 5:13, 6:14] = 1
    source[1, 1, 1] = 1
    untouched = source.copy()
    metadata = {
        "spacing_xyz": grid.spacing_xyz,
        "origin_xyz_mm": grid.origin_xyz,
        "direction_xyz": grid.direction_xyz.tolist(),
        "coordinate_system": "LPS",
    }
    result = prepare_organ_mask(
        source,
        metadata,
        grid,
        organ_id="spleen",
        name="Spleen",
        options=OrganDisplayOptions(
            isotropic_spacing_mm=0.8,
            keep_largest_component=True,
            closing_radius_mm=0.8,
        ),
    )
    assert np.array_equal(source, untouched)
    assert result.original_voxel_count == int(np.count_nonzero(untouched))
    assert result.original_volume_mm3 == pytest.approx(
        result.original_voxel_count * grid.voxel_volume_mm3
    )
    assert result.display_grid.spacing_xyz == pytest.approx((0.8, 0.8, 0.8))
    assert result.display_grid.shape_zyx != grid.shape_zyx
    assert result.preprocessing["independent_binary_preprocessing"] is True
    assert result.preprocessing["voxels_after"] < result.preprocessing["voxels_before"]
    assert np.count_nonzero(result.aligned_mask_zyx) == result.original_voxel_count


def test_display_closing_preserves_masks_touching_the_image_boundary():
    from medview.segmentation.organ_reconstruction import (
        OrganDisplayOptions,
        PatientGrid,
        preprocess_display_mask,
    )

    grid = PatientGrid((5, 7, 7), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), np.eye(3))
    source = np.zeros(grid.shape_zyx, dtype=np.uint8)
    source[0:3, 2:5, 2:5] = 1

    display, report = preprocess_display_mask(
        source, grid, OrganDisplayOptions(closing_radius_mm=1.0)
    )

    assert np.array_equal(display != 0, source != 0)
    assert np.all(display[0, 2:5, 2:5] != 0)
    assert report["voxels_before"] == report["voxels_after"] == 27


def test_simpleitk_nifti_loader_marks_simpleitk_physical_geometry_as_lps(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    from medview.segmentation.io.nifti_io import load_nifti, save_nifti
    from medview.segmentation.organ_reconstruction import grid_from_nifti_metadata

    path = tmp_path / "oblique_mask.nii.gz"
    data = np.zeros((4, 6, 8), dtype=np.uint8)
    data[1:3, 2:5, 3:7] = 1
    direction = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    save_nifti(
        path,
        data,
        geometry={
            "spacing_zyx_mm": [2.2, 1.1, 0.7],
            "origin_xyz_mm": [31.0, -52.0, 17.0],
            "row_dir_xyz": [0.0, 1.0, 0.0],
            "col_dir_xyz": [-1.0, 0.0, 0.0],
            "slice_dir_xyz": [0.0, 0.0, 1.0],
        },
    )
    loaded, metadata = load_nifti(path)
    grid = grid_from_nifti_metadata(metadata, loaded.shape)
    assert loaded.shape == data.shape
    assert metadata["physical_coordinate_system"] == "LPS"
    assert np.allclose(grid.origin_xyz, (31.0, -52.0, 17.0))
    assert np.allclose(grid.spacing_xyz, (0.7, 1.1, 2.2))
    assert np.allclose(grid.direction_xyz, np.asarray(direction).reshape(3, 3))
    assert np.array_equal(loaded != 0, data != 0)
    assert sitk.ReadImage(str(path)).GetSize() == (8, 6, 4)






