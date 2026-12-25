"""Regression tests for finding B3 (round 4).

B3 was a set of ``B023`` closures: functions defined inside a loop that read
the loop's variables instead of binding them. They were safe *today* because
each closure is called synchronously within its own iteration, so this is a
latent-bug fix, not a live one.

Two things are pinned here:

1. the lint rule stays clean for the two modules that had violations, so a
   future edit cannot quietly reintroduce the late-binding pattern;
2. the volume-prep resampling path that contained the closure still produces
   the same linearly-correct values after the signatures were changed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARDED_FILES = [
    REPO_ROOT / "medview" / "volume_preparation.py",
    REPO_ROOT / "medview" / "widgets" / "segmentation_dialog.py",
]


def _ruff_executable() -> str | None:
    exe = shutil.which("ruff")
    if exe:
        return exe
    # fall back to a ruff installed beside the interpreter running the tests
    candidate = Path(sys.executable).with_name("ruff")
    return str(candidate) if candidate.exists() else None


@pytest.mark.parametrize("path", GUARDED_FILES, ids=lambda p: p.name)
def test_no_loop_variable_closures(path: Path):
    ruff = _ruff_executable()
    if ruff is None:
        pytest.skip("ruff is not installed")
    result = subprocess.run(
        [ruff, "check", "--select", "B023", "--no-cache", str(path)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, (
        "B023 (loop-variable closure) reintroduced in "
        f"{path.name}:\n{result.stdout}{result.stderr}"
    )


def _linear_field_image(position, *, instance, shape=(5, 6), spacing=(1.0, 1.0)):
    """A source slice whose value is a linear function of its LPS position."""
    rows, cols = shape
    row_spacing, col_spacing = spacing
    origin = np.asarray(position, dtype=np.float64)
    pixels = np.zeros(shape, dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            point = origin + np.array([col * col_spacing, row * row_spacing, 0.0])
            pixels[row, col] = point[0] + 2.0 * point[1] + 3.0 * point[2]
    return SimpleNamespace(
        rows=rows,
        cols=cols,
        pixel_spacing=tuple(spacing),
        dataset=SimpleNamespace(),
        slice_location=float(position[2]),
        instance_number=instance,
        frame_index=0,
        frame_meta={
            "image_position_patient": tuple(position),
            "image_orientation_patient": (1, 0, 0, 0, 1, 0),
        },
        path=Path(f"linear-{instance}.dcm"),
        modality_pixels=pixels,
        pixels_loaded=True,
    )


def test_patient_grid_resampling_still_interpolates_linearly():
    """The ``sample_assigned`` closure I edited must return correct values.

    Uneven slice gaps force the resampling branch that defines the closure; a
    broken binding would show up as wrong (or background-valued) voxels.
    """
    from medview.volume_preparation import prepare_series_volume

    images = [
        _linear_field_image((0, 0, 5), instance=3),
        _linear_field_image((0, 0, 0), instance=1),
        _linear_field_image((0, 0, 2), instance=2),
    ]
    prepared = prepare_series_volume(images, decode_missing=False)

    assert prepared.resampled is True
    geom = prepared.geometry
    z, y, x = np.indices(prepared.volume.shape, dtype=np.float64)
    patient_x = geom.origin[0] + x * geom.spacing_col
    patient_y = geom.origin[1] + y * geom.spacing_row
    patient_z = geom.origin[2] + z * geom.spacing_slice
    expected = patient_x + 2.0 * patient_y + 3.0 * patient_z
    assert np.allclose(prepared.volume, expected, atol=1e-4)


def test_resampling_handles_differing_matrices_and_spacing():
    """Same closure, varying source matrices: finite, in-range output."""
    from medview.volume_preparation import prepare_series_volume

    images = [
        _linear_field_image((0, 0, 0), instance=1, shape=(4, 5), spacing=(1.0, 1.0)),
        _linear_field_image((0, 0, 2), instance=2, shape=(6, 5), spacing=(0.5, 1.0)),
        _linear_field_image((0, 0, 4), instance=3, shape=(5, 5), spacing=(0.75, 1.0)),
    ]
    prepared = prepare_series_volume(images, decode_missing=False)

    assert prepared.resampled is True
    assert prepared.volume.shape == prepared.geometry.shape
    assert np.isfinite(prepared.volume).all()

    # Linear interpolation of a linear field is exact, so every covered voxel
    # must equal the field at that voxel's patient position, whatever the
    # source matrices were.
    geom = prepared.geometry
    z, y, x = np.indices(prepared.volume.shape, dtype=np.float64)
    patient_x = geom.origin[0] + x * geom.spacing_col
    patient_y = geom.origin[1] + y * geom.spacing_row
    patient_z = geom.origin[2] + z * geom.spacing_slice
    expected = patient_x + 2.0 * patient_y + 3.0 * patient_z
    mismatch = ~np.isclose(prepared.volume, expected, atol=1e-4)
    # The 4-row source slice does not reach the last output row, so a thin band
    # there is legitimately unsupported and holds the background value.
    assert mismatch.sum() <= 0.1 * mismatch.size
    assert np.all(prepared.volume[mismatch] == 0.0)
