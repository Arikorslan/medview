"""Watershed segmentation wrapper."""
from __future__ import annotations
import numpy as np


def watershed_from_seed(volume: np.ndarray, seed_zyx: tuple[int, int, int], radius: int = 60) -> np.ndarray:
    from skimage.segmentation import watershed
    from skimage.filters import sobel
    z, y, x = seed_zyx
    z0, z1 = max(0, z - radius), min(volume.shape[0], z + radius + 1)
    y0, y1 = max(0, y - radius), min(volume.shape[1], y + radius + 1)
    x0, x1 = max(0, x - radius), min(volume.shape[2], x + radius + 1)
    sub = volume[z0:z1, y0:y1, x0:x1].astype(np.float32)
    grad = sobel(sub)
    markers = np.zeros(sub.shape, dtype=np.int32)
    sz, sy, sx = z - z0, y - y0, x - x0
    markers[max(0, sz - 2):sz + 3, max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = 1
    markers[0, :, :] = 2; markers[-1, :, :] = 2
    markers[:, 0, :] = 2; markers[:, -1, :] = 2
    markers[:, :, 0] = 2; markers[:, :, -1] = 2
    ws = watershed(grad, markers=markers)
    out = np.zeros(volume.shape, dtype=np.uint8)
    out[z0:z1, y0:y1, x0:x1][ws == 1] = 1
    return out
