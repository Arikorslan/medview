"""Volume geometry and patient-space coordinate mapping.

This module is the single source of truth for mapping between:
- voxel indices (z, y, x) in the numpy volume (z=slice, y=row, x=col)
- patient-space coordinates (mm) in the DICOM LPS frame

The design follows the MPR workstation core principle:
all viewports/planes/crosshairs/measurements must reference the same
physical patient-coordinate space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-8:
        return v.copy()
    return v / n


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.cross(a, b)


@dataclass
class VolumeGeometry:
    """Geometry for a 3D volume sampled on a regular grid.

    Voxel index convention:
      - i = column index (x), range [0, cols-1]
      - j = row index (y),    range [0, rows-1]
      - k = slice index (z),  range [0, slices-1]

    Patient-space mapping:
      p = origin + i*spacing_col*row_dir + j*spacing_row*col_dir + k*spacing_slice*slice_dir

    where row_dir/col_dir come from ImageOrientationPatient and slice_dir is the unit
    normal (or slice-position delta direction) in patient space.
    """

    shape: tuple[int, int, int]  # (slices, rows, cols) == (z, y, x)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))  # patient mm
    row_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))   # +i (cols)
    col_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))   # +j (rows)
    slice_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64)) # +k (slices)
    spacing_row: float = 1.0    # mm between rows (j)
    spacing_col: float = 1.0    # mm between cols (i)
    spacing_slice: float = 1.0  # mm between slices (k)
    orientation_label: str = "Unknown"
    warnings: list[str] = field(default_factory=list)

    @property
    def slices(self) -> int:
        return int(self.shape[0])

    @property
    def rows(self) -> int:
        return int(self.shape[1])

    @property
    def cols(self) -> int:
        return int(self.shape[2])

    @property
    def spacing(self) -> np.ndarray:
        return np.array([self.spacing_slice, self.spacing_row, self.spacing_col], dtype=np.float64)

    def is_anisotropic(self) -> bool:
        vals = [self.spacing_row, self.spacing_col, self.spacing_slice]
        return (max(vals) / max(min(vals), 1e-6)) > 1.05

    def voxel_to_patient(self, z: float, y: float, x: float) -> np.ndarray:
        return (
            self.origin
            + (float(x) * self.spacing_col) * self.row_dir
            + (float(y) * self.spacing_row) * self.col_dir
            + (float(z) * self.spacing_slice) * self.slice_dir
        )

    def patient_to_voxel(self, point: np.ndarray) -> np.ndarray:
        """Map patient point to continuous voxel coords (z,y,x).

        Uses linear solve against the direction matrix. Works for orthogonal axes
        (the common case) and for any non-singular basis.
        """
        p = np.asarray(point, dtype=np.float64).reshape(3)
        # A * [x, y, z] = p-origin
        a = np.column_stack([
            self.row_dir * self.spacing_col,
            self.col_dir * self.spacing_row,
            self.slice_dir * self.spacing_slice,
        ])
        try:
            x, y, z = np.linalg.solve(a, p - self.origin)
        except Exception:
            # Fallback: projection (assumes orthonormal directions)
            rel = p - self.origin
            x = float(np.dot(rel, self.row_dir) / max(self.spacing_col, 1e-8))
            y = float(np.dot(rel, self.col_dir) / max(self.spacing_row, 1e-8))
            z = float(np.dot(rel, self.slice_dir) / max(self.spacing_slice, 1e-8))
            return np.array([z, y, x], dtype=np.float64)
        return np.array([z, y, x], dtype=np.float64)

    def voxel_in_bounds(self, z: float, y: float, x: float) -> bool:
        return (0 <= z < self.slices) and (0 <= y < self.rows) and (0 <= x < self.cols)

    def clip_voxel(self, z: float, y: float, x: float) -> tuple[float, float, float]:
        return (
            float(np.clip(z, 0, max(0, self.slices - 1))),
            float(np.clip(y, 0, max(0, self.rows - 1))),
            float(np.clip(x, 0, max(0, self.cols - 1))),
        )

    def center_patient(self) -> np.ndarray:
        return self.voxel_to_patient((self.slices - 1) / 2.0, (self.rows - 1) / 2.0, (self.cols - 1) / 2.0)

    def describe(self) -> str:
        parts = [
            f"shape={self.slices}x{self.rows}x{self.cols} (z,y,x)",
            f"spacing={self.spacing_row:.3f}/{self.spacing_col:.3f}/{self.spacing_slice:.3f}mm (row/col/slice)",
            f"origin=({self.origin[0]:.1f},{self.origin[1]:.1f},{self.origin[2]:.1f})",
        ]
        if self.is_anisotropic():
            parts.append("anisotropic")
        return " | ".join(parts)


def geometry_from_images(images: Iterable) -> VolumeGeometry:
    """Build VolumeGeometry from a sorted list of DicomImage-like objects.

    The images are expected to be in volume order (z=0 first). This function
    does not sort; sorting should be done by the caller.
    """
    imgs = list(images)
    if not imgs:
        return VolumeGeometry(shape=(0, 0, 0), warnings=["No images"])

    first = imgs[0]
    rows = int(getattr(first, "rows", 0) or 0)
    cols = int(getattr(first, "cols", 0) or 0)
    shape = (len(imgs), rows, cols)
    warnings: list[str] = []

    # Pixel spacing (row, col)
    spacing_row, spacing_col = 1.0, 1.0
    ps = getattr(first, "pixel_spacing", None)
    if ps and len(ps) >= 2:
        spacing_row = max(1e-6, _safe_float(ps[0], 1.0))
        spacing_col = max(1e-6, _safe_float(ps[1], 1.0))
    else:
        warnings.append("PixelSpacing missing; using 1.0mm")

    # Orientation
    row_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    col_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    iop = None
    try:
        iop = getattr(first.dataset, "ImageOrientationPatient", None)
    except Exception:
        iop = None
    if iop is not None and len(iop) >= 6:
        row_dir = _normalize(np.array([_safe_float(iop[0]), _safe_float(iop[1]), _safe_float(iop[2])], dtype=np.float64))
        col_dir = _normalize(np.array([_safe_float(iop[3]), _safe_float(iop[4]), _safe_float(iop[5])], dtype=np.float64))
    else:
        warnings.append("ImageOrientationPatient missing; assuming axial identity orientation")

    # Origin (IPP of first slice)
    origin = np.zeros(3, dtype=np.float64)
    try:
        ipp = getattr(first.dataset, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            origin = np.array([_safe_float(ipp[0]), _safe_float(ipp[1]), _safe_float(ipp[2])], dtype=np.float64)
        else:
            warnings.append("ImagePositionPatient missing; origin set to (0,0,0)")
    except Exception:
        warnings.append("ImagePositionPatient unreadable; origin set to (0,0,0)")

    # Slice direction / spacing
    slice_dir = _normalize(_cross(row_dir, col_dir))
    spacing_slice = 1.0
    if len(imgs) >= 2:
        # Prefer IPP delta
        ipp0 = ipp1 = None
        try:
            ipp0 = getattr(imgs[0].dataset, "ImagePositionPatient", None)
            ipp1 = getattr(imgs[1].dataset, "ImagePositionPatient", None)
        except Exception:
            ipp0 = ipp1 = None
        if ipp0 is not None and ipp1 is not None and len(ipp0) >= 3 and len(ipp1) >= 3:
            p0 = np.array([_safe_float(ipp0[i]) for i in range(3)], dtype=np.float64)
            p1 = np.array([_safe_float(ipp1[i]) for i in range(3)], dtype=np.float64)
            delta = p1 - p0
            dist = float(np.linalg.norm(delta))
            if dist > 1e-6:
                spacing_slice = dist
                slice_dir = delta / dist
            else:
                warnings.append("Slice positions are identical; slice spacing fallback used")
        else:
            # Fallback to SliceLocation difference
            locs = []
            for im in imgs[:10]:
                sl = getattr(im, "slice_location", None)
                if sl is not None:
                    locs.append(_safe_float(sl))
            if len(locs) >= 2:
                diffs = [abs(locs[i] - locs[i - 1]) for i in range(1, len(locs)) if abs(locs[i] - locs[i - 1]) > 1e-6]
                if diffs:
                    spacing_slice = float(np.median(diffs))
                    warnings.append("Slice spacing estimated from SliceLocation")
            if spacing_slice <= 1e-6:
                # Fall back to spacing/thickness attributes
                for attr in ("SpacingBetweenSlices", "SliceThickness"):
                    try:
                        v = getattr(first.dataset, attr, None)
                        if v is not None:
                            spacing_slice = max(1e-6, _safe_float(v, 1.0))
                            warnings.append(f"Slice spacing estimated from {attr}")
                            break
                    except Exception:
                        continue

    # Check irregular spacing
    if len(imgs) >= 3:
        dists = []
        for i in range(1, min(len(imgs), 50)):
            try:
                a = getattr(imgs[i - 1].dataset, "ImagePositionPatient", None)
                b = getattr(imgs[i].dataset, "ImagePositionPatient", None)
                if a is not None and b is not None and len(a) >= 3 and len(b) >= 3:
                    pa = np.array([_safe_float(a[k]) for k in range(3)], dtype=np.float64)
                    pb = np.array([_safe_float(b[k]) for k in range(3)], dtype=np.float64)
                    dists.append(float(np.linalg.norm(pb - pa)))
            except Exception:
                continue
        if len(dists) >= 2:
            arr = np.array(dists)
            med = float(np.median(arr))
            if med > 1e-6 and float(np.max(np.abs(arr - med))) > max(0.2, med * 0.05):
                warnings.append("Irregular slice spacing detected; using median spacing")

    # Orientation label (simple)
    orientation_label = "Oblique"
    try:
        # dominant axis of normal
        normal = slice_dir
        axis = int(np.argmax(np.abs(normal)))
        signs = ["X", "Y", "Z"]
        orientation_label = f"Near-{signs[axis]} normal"
    except Exception:
        pass

    return VolumeGeometry(
        shape=shape,
        origin=origin,
        row_dir=row_dir,
        col_dir=col_dir,
        slice_dir=slice_dir,
        spacing_row=spacing_row,
        spacing_col=spacing_col,
        spacing_slice=spacing_slice,
        orientation_label=orientation_label,
        warnings=warnings,
    )
