"""Volume calculations."""
from __future__ import annotations
import numpy as np


def volume_mm3(mask: np.ndarray, spacing_row: float, spacing_col: float, spacing_slice: float) -> float:
    vox = int(np.count_nonzero(mask))
    return float(vox * spacing_row * spacing_col * spacing_slice)
