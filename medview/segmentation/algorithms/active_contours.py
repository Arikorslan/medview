"""Active contour (morphological Chan-Vese) slice helper."""
from __future__ import annotations
import numpy as np


def active_contour_slice(volume: np.ndarray, z: int, init_mask: np.ndarray | None = None, iterations: int = 40) -> np.ndarray:
    from skimage.segmentation import morphological_chan_vese
    img = volume[z].astype(np.float32)
    vmin, vmax = float(np.min(img)), float(np.max(img))
    if vmax - vmin < 1e-6:
        return np.zeros(img.shape, dtype=np.uint8)
    img_n = (img - vmin) / (vmax - vmin)
    if init_mask is None:
        init_ls = np.zeros(img.shape, dtype=np.uint8)
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        yy, xx = np.ogrid[0:img.shape[0], 0:img.shape[1]]
        r = min(img.shape) // 6
        init_ls[((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r] = 1
    else:
        init_ls = (init_mask > 0).astype(np.uint8)
    ls = morphological_chan_vese(img_n, num_iter=iterations, init_level_set=init_ls, smoothing=2)
    return (ls > 0).astype(np.uint8)
