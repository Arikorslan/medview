"""Display-only, physical-unit signed distance fields for orthogonal grids.

The EDT samples distances between voxel centres, not exact distances to the
continuous segmentation boundary. For sheared input, first resample the mask
onto an orthogonal patient-space grid; axis spacings alone cannot represent the
full distance metric. This module never mutates the input segmentation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..organ_reconstruction import PatientGrid, validate_grid


@dataclass(frozen=True, slots=True)
class SignedDistanceField:
    values_zyx: np.ndarray
    grid: PatientGrid
    padding_zyx: tuple[int, int, int]
    sigma_mm: float
    estimated_peak_bytes: int


def build_signed_distance_field(mask_zyx: np.ndarray, grid: PatientGrid, *,
                                sigma_mm: float = 0.0,
                                max_working_bytes: int = 1_000_000_000) -> SignedDistanceField:
    """Return a negative-inside field and its padded LPS geometry.

    Values are approximate distances between voxel centres, in mm. Filtering
    may remove thin components; caller must perform feature/topology QA. The
    memory budget is a conservative estimate, not an operating-system reserve.
    EDT and filtering are synchronous: run this function in a worker thread.
    """
    from scipy import ndimage
    validate_grid(grid)
    data = np.asarray(mask_zyx)
    if data.ndim != 3 or data.shape != grid.shape_zyx:
        raise ValueError('Mask shape must match the patient grid')
    if data.dtype.kind not in 'buif' or (data.dtype.kind == 'f' and not np.isfinite(data).all()):
        raise ValueError('Mask must contain finite boolean or real values')
    if not np.all((data == 0) | (data == 1)):
        raise ValueError('Select one binary label before computing the signed distance field')
    if not np.any(data) or np.all(data):
        raise ValueError('Mask must be nonempty and not fill the entire volume')
    sigma = float(sigma_mm)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('SDF sigma must be finite and nonnegative')
    direction = grid.direction_xyz
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError('SDF physical distances require an orthogonal grid; resample sheared geometry first')
    spacing = np.asarray(grid.spacing_xyz[::-1], dtype=np.float64)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        padding_float = np.ceil(4.0 * sigma / spacing) + 2
    if (not np.isfinite(padding_float).all() or max_working_bytes <= 0
            or np.any(padding_float > int(max_working_bytes) // 32)):
        raise ValueError('SDF working-memory estimate exceeds the configured limit')
    padding = np.maximum(2, padding_float.astype(np.int64))
    padded_shape = tuple(int(n) + 2 * int(p) for n, p in zip(data.shape, padding))
    # EDT returns float64 distances. Build the signed result incrementally so
    # the inside and outside float64 arrays are never resident together; reserve
    # a conservative 32 bytes/voxel for EDT workspace, float32 output and filter.
    estimate = math.prod(padded_shape) * 32
    if max_working_bytes <= 0 or estimate > int(max_working_bytes):
        raise ValueError(f'SDF working-memory estimate {estimate:,} bytes exceeds the configured limit')
    padded = np.pad(data.astype(bool, copy=False), tuple((int(p), int(p)) for p in padding),
                    mode='constant', constant_values=False)
    # Avoid holding two full float64 EDT arrays simultaneously. The signed
    # convention is negative inside, positive outside; EDT itself returns
    # float64, but the reconstruction field is stored as float32.
    inside = ndimage.distance_transform_edt(padded, sampling=spacing)
    values = inside.astype(np.float32)
    values *= -1.0
    del inside
    outside = ndimage.distance_transform_edt(~padded, sampling=spacing)
    np.add(values, outside, out=values, casting="unsafe")
    del outside
    if sigma:
        values = ndimage.gaussian_filter(values, sigma=sigma / spacing, mode='nearest')
    if not np.isfinite(values).all() or not (float(values.min()) < 0 < float(values.max())):
        raise ValueError('Smoothing removed the zero-level surface; choose a lower sigma')
    padding_xyz = np.asarray(padding[::-1], dtype=np.float64)
    origin = np.asarray(grid.origin_xyz) - grid.basis_xyz @ padding_xyz
    padded_grid = PatientGrid(padded_shape, grid.spacing_xyz, tuple(origin), direction)
    return SignedDistanceField(values, padded_grid, tuple(int(p) for p in padding), sigma, estimate)
