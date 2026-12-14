"""Mask manager helpers."""
from __future__ import annotations
import numpy as np


def ensure_mask(volume: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        return np.zeros_like(volume, dtype=np.uint8)
    return mask
