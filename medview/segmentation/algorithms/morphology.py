"""Morphological operations."""
from __future__ import annotations
import numpy as np

try:
    from scipy import ndimage as ndi
    from skimage.morphology import ball, binary_opening, binary_closing, binary_dilation, binary_erosion, remove_small_objects
except Exception:
    ndi = None
    ball = binary_opening = binary_closing = binary_dilation = binary_erosion = remove_small_objects = None


def fill_holes(mask: np.ndarray) -> np.ndarray:
    if ndi is None:
        return mask
    out = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        out[i] = ndi.binary_fill_holes(mask[i]).astype(np.uint8)
    return ndi.binary_fill_holes(out).astype(np.uint8)


def morph(mask: np.ndarray, kind: str, radius: int = 1) -> np.ndarray:
    if ball is None:
        return mask
    selem = ball(max(1, int(radius)))
    m = mask.astype(bool)
    if kind == 'open':
        return binary_opening(m, selem).astype(np.uint8)
    if kind == 'close':
        return binary_closing(m, selem).astype(np.uint8)
    if kind == 'dilate':
        return binary_dilation(m, selem).astype(np.uint8)
    if kind == 'erode':
        return binary_erosion(m, selem).astype(np.uint8)
    return mask.astype(np.uint8)


def keep_largest(mask: np.ndarray) -> np.ndarray:
    if ndi is None:
        return mask
    labeled, n = ndi.label(mask)
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return (labeled == int(np.argmax(counts))).astype(np.uint8)
