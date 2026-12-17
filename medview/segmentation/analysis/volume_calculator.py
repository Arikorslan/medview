"""Volume calculations."""
from __future__ import annotations
import numpy as np


def volume_mm3(
    mask: np.ndarray,
    spacing_row: float,
    spacing_col: float,
    spacing_slice: float,
    geometry=None,
) -> float:
    """Physical mask volume; use the full affine determinant when supplied."""
    vox = int(np.count_nonzero(mask))
    voxel_volume = (
        float(getattr(geometry, "voxel_volume_mm3"))
        if geometry is not None and hasattr(geometry, "voxel_volume_mm3")
        else float(spacing_row) * float(spacing_col) * float(spacing_slice)
    )
    return float(vox * voxel_volume)
