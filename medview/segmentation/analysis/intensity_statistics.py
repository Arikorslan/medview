"""Intensity stats for a mask."""
from __future__ import annotations
import numpy as np


def intensity_stats(volume: np.ndarray, mask: np.ndarray) -> dict:
    vals = volume[mask > 0]
    if vals.size == 0:
        return {"min": None, "max": None, "mean": None, "std": None}
    vals = vals.astype(np.float64)
    return {"min": float(vals.min()), "max": float(vals.max()), "mean": float(vals.mean()), "std": float(vals.std())}
