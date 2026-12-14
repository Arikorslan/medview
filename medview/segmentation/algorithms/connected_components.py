"""Connected component helpers."""
from __future__ import annotations
import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None


def keep_component_at_seed(mask: np.ndarray, seed_zyx: tuple[int,int,int]) -> np.ndarray:
    if ndi is None:
        return mask
    labeled, n = ndi.label(mask)
    if n == 0:
        return mask
    z,y,x = seed_zyx
    lbl = int(labeled[z,y,x])
    if lbl <= 0:
        return mask
    return (labeled == lbl).astype(np.uint8)
