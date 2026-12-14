"""Seeded region growing (intensity tolerance + connectivity)."""
from __future__ import annotations
import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None


def region_grow(volume: np.ndarray, seed_zyx: tuple[int, int, int], tolerance: float) -> np.ndarray:
    if ndi is None:
        raise RuntimeError("scipy is required for region growing")
    z, y, x = seed_zyx
    seed_val = float(volume[z, y, x])
    lo, hi = seed_val - tolerance, seed_val + tolerance
    condition = (volume >= lo) & (volume <= hi)
    labeled, _ = ndi.label(condition)
    lbl = labeled[z, y, x]
    if lbl == 0:
        return condition.astype(np.uint8)
    return (labeled == lbl).astype(np.uint8)
