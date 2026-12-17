"""Volume resampling and plane extraction.

Provides numpy-based sampling for MPR reconstruction:
- orthogonal and oblique plane extraction
- slab projections (MIP/MinIP/AIP/Mean)
- interpolation: nearest, linear (always available), optional scipy methods

The sampling operates in patient-space -> voxel-space using VolumeGeometry.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from .volume_geometry import VolumeGeometry

InterpMethod = Literal["nearest", "linear", "cubic", "bspline", "lanczos"]
SlabMode = Literal["mpr", "mip", "minip", "aip"]


def available_interpolations() -> list[str]:
    methods = ["nearest", "linear"]
    try:
        import scipy.ndimage  # noqa: F401
        methods.extend(["cubic", "bspline", "lanczos"])
    except Exception:
        pass
    return methods


def _map_coordinates(volume: np.ndarray, coords: np.ndarray, order: int, mode: str = "constant", cval: float = 0.0) -> np.ndarray:
    """coords shape (3, N) in voxel (z,y,x). Returns (N,)."""
    try:
        from scipy.ndimage import map_coordinates
        return map_coordinates(volume, coords, order=order, mode=mode, cval=cval)
    except Exception:
        # Fallback: linear/nearest only
        if order <= 0:
            return _nearest_sample(volume, coords, cval=cval)
        return _trilinear_sample(volume, coords, cval=cval)


def _nearest_sample(volume: np.ndarray, coords: np.ndarray, cval: float = 0.0) -> np.ndarray:
    z = np.rint(coords[0]).astype(np.int32)
    y = np.rint(coords[1]).astype(np.int32)
    x = np.rint(coords[2]).astype(np.int32)
    zmax, ymax, xmax = volume.shape
    valid = (z >= 0) & (z < zmax) & (y >= 0) & (y < ymax) & (x >= 0) & (x < xmax)
    out = np.full(coords.shape[1], cval, dtype=np.float32)
    if np.any(valid):
        out[valid] = volume[z[valid], y[valid], x[valid]].astype(np.float32)
    return out


def _trilinear_sample(volume: np.ndarray, coords: np.ndarray, cval: float = 0.0) -> np.ndarray:
    zf = coords[0].astype(np.float64)
    yf = coords[1].astype(np.float64)
    xf = coords[2].astype(np.float64)

    z0 = np.floor(zf).astype(np.int32)
    y0 = np.floor(yf).astype(np.int32)
    x0 = np.floor(xf).astype(np.int32)
    z1 = z0 + 1
    y1 = y0 + 1
    x1 = x0 + 1

    dz = zf - z0
    dy = yf - y0
    dx = xf - x0

    zmax, ymax, xmax = volume.shape

    def val(zz, yy, xx):
        valid = (zz >= 0) & (zz < zmax) & (yy >= 0) & (yy < ymax) & (xx >= 0) & (xx < xmax)
        # clamp indices for gather; we'll mask invalid
        zz_c = np.clip(zz, 0, zmax - 1)
        yy_c = np.clip(yy, 0, ymax - 1)
        xx_c = np.clip(xx, 0, xmax - 1)
        v = volume[zz_c, yy_c, xx_c].astype(np.float32)
        if not np.all(valid):
            v = v.copy()
            v[~valid] = cval
        return v

    c000 = val(z0, y0, x0)
    c001 = val(z0, y0, x1)
    c010 = val(z0, y1, x0)
    c011 = val(z0, y1, x1)
    c100 = val(z1, y0, x0)
    c101 = val(z1, y0, x1)
    c110 = val(z1, y1, x0)
    c111 = val(z1, y1, x1)

    c00 = c000 * (1 - dx) + c001 * dx
    c01 = c010 * (1 - dx) + c011 * dx
    c10 = c100 * (1 - dx) + c101 * dx
    c11 = c110 * (1 - dx) + c111 * dx
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    c = c0 * (1 - dz) + c1 * dz
    return c.astype(np.float32)


def sample_plane(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    origin_patient: np.ndarray,
    axis_u_patient: np.ndarray,
    axis_v_patient: np.ndarray,
    out_width: int,
    out_height: int,
    spacing_u: float,
    spacing_v: float,
    interpolation: InterpMethod = "linear",
) -> np.ndarray:
    """Sample a 2D plane from the volume.

    origin_patient: patient coord of output pixel (0,0) (top-left)
    axis_u_patient: unit direction in patient space for +x (columns)
    axis_v_patient: unit direction in patient space for +y (rows)
    spacing_u/v: mm per output pixel
    """
    out_width = max(1, int(out_width))
    out_height = max(1, int(out_height))
    spacing_u = float(spacing_u) if spacing_u > 1e-9 else 1.0
    spacing_v = float(spacing_v) if spacing_v > 1e-9 else 1.0

    # Build grid of patient coordinates (vectorized)
    uu = (np.arange(out_width, dtype=np.float64) * spacing_u)[None, :]
    vv = (np.arange(out_height, dtype=np.float64) * spacing_v)[:, None]
    # p = origin + uu*axis_u + vv*axis_v
    pts = (
        origin_patient.reshape(3, 1, 1)
        + axis_u_patient.reshape(3, 1, 1) * uu[None, :, :]
        + axis_v_patient.reshape(3, 1, 1) * vv[None, :, :]
    )  # (3, H, W)

    # Map patient -> voxel (z,y,x)
    # A * [x,y,z] = p - origin
    A = np.column_stack([
        geometry.row_dir * geometry.spacing_col,
        geometry.col_dir * geometry.spacing_row,
        geometry.slice_dir * geometry.spacing_slice,
    ])
    rel = pts - geometry.origin.reshape(3, 1, 1)
    rel_flat = rel.reshape(3, -1)
    try:
        sol = np.linalg.solve(A, rel_flat)  # [x,y,z]
    except Exception:
        # Fallback projection
        sol = np.vstack([
            (rel_flat * (geometry.row_dir.reshape(3, 1))).sum(axis=0) / max(geometry.spacing_col, 1e-8),
            (rel_flat * (geometry.col_dir.reshape(3, 1))).sum(axis=0) / max(geometry.spacing_row, 1e-8),
            (rel_flat * (geometry.slice_dir.reshape(3, 1))).sum(axis=0) / max(geometry.spacing_slice, 1e-8),
        ])
    x = sol[0]
    y = sol[1]
    z = sol[2]
    coords = np.vstack([z, y, x])  # (3, N) in (z,y,x)

    method = interpolation.lower()
    if method == "nearest":
        sampled = _map_coordinates(volume, coords, order=0, cval=0.0)
    elif method == "linear":
        sampled = _map_coordinates(volume, coords, order=1, cval=0.0)
    elif method == "cubic":
        sampled = _map_coordinates(volume, coords, order=3, cval=0.0)
    elif method in ("bspline", "lanczos"):
        # scipy map_coordinates supports order 0-5; lanczos not directly available.
        # Use order 4/5 as a higher-quality approximation for bspline/lanczos.
        order = 5 if method == "lanczos" else 3
        sampled = _map_coordinates(volume, coords, order=order, cval=0.0)
    else:
        sampled = _map_coordinates(volume, coords, order=1, cval=0.0)

    return sampled.reshape(out_height, out_width).astype(np.float32)


def sample_slab(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    origin_patient: np.ndarray,
    axis_u_patient: np.ndarray,
    axis_v_patient: np.ndarray,
    normal_patient: np.ndarray,
    out_width: int,
    out_height: int,
    spacing_u: float,
    spacing_v: float,
    slab_thickness_mm: float,
    slab_mode: SlabMode = "mip",
    interpolation: InterpMethod = "linear",
    step_mm: Optional[float] = None,
) -> np.ndarray:
    """Sample a thick slab and project along normal."""
    thickness = max(0.0, float(slab_thickness_mm))
    if thickness <= 1e-6 or slab_mode == "mpr":
        return sample_plane(volume, geometry, origin_patient, axis_u_patient, axis_v_patient,
                            out_width, out_height, spacing_u, spacing_v, interpolation)

    # Use the perpendicular slice interval rather than the longer sheared k-step
    # when a tilted stack has an in-plane component.
    if step_mm is None:
        plane_spacing = geometry.slice_plane_spacing
        step_mm = min(geometry.spacing_row, geometry.spacing_col, plane_spacing)
        step_mm = max(0.01, float(step_mm))
    n = max(1, int(np.ceil(thickness / max(step_mm, 1e-6))))
    offsets = np.linspace(-thickness / 2.0, thickness / 2.0, n)

    accum = None
    for off in offsets:
        o = origin_patient + normal_patient * float(off)
        plane = sample_plane(volume, geometry, o, axis_u_patient, axis_v_patient,
                             out_width, out_height, spacing_u, spacing_v, interpolation)
        if accum is None:
            if slab_mode == "minip":
                accum = plane.copy()
            elif slab_mode in ("aip", "mean"):
                accum = plane.astype(np.float32).copy()
            else:  # mip
                accum = plane.copy()
        else:
            if slab_mode == "mip":
                accum = np.maximum(accum, plane)
            elif slab_mode == "minip":
                accum = np.minimum(accum, plane)
            else:  # aip/mean
                accum += plane
    if accum is None:
        return np.zeros((out_height, out_width), dtype=np.float32)
    if slab_mode in ("aip", "mean"):
        accum = accum / float(len(offsets))
    return accum.astype(np.float32)
