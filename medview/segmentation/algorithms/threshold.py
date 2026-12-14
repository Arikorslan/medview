"""Threshold segmentation."""
from __future__ import annotations
import numpy as np


def threshold_mask(volume: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return ((volume >= lo) & (volume <= hi)).astype(np.uint8)
