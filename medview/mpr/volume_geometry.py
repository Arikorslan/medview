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


def _usable_spacing_pair(value) -> tuple[float, float] | None:
    """Return (row, col) spacing in mm, or None when it is not physically usable.

    Mirrors ``dicom_loader._valid_pixel_spacing`` for callers that build
    geometries from ad-hoc image-like objects (tests, imported NRRD series).
    """
    if value is None:
        return None
    try:
        if len(value) < 2:
            return None
        row = float(value[0])
        col = float(value[1])
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(row) and np.isfinite(col)) or row <= 0.0 or col <= 0.0:
        return None
    return row, col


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

    where row_dir/col_dir come from ImageOrientationPatient and slice_dir is the
    unit direction of the measured per-slice origin step (which may include
    in-plane shear for gantry tilt).
    """

    shape: tuple[int, int, int]  # (slices, rows, cols) == (z, y, x)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))  # patient mm
    row_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))   # +i (cols)
    col_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))   # +j (rows)
    slice_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64)) # +k (slices)
    spacing_row: float = 1.0    # mm between rows (j)
    spacing_col: float = 1.0    # mm between cols (i)
    spacing_slice: float = 1.0  # length of the per-slice voxel step (k), mm
    orientation_label: str = "Unknown"
    warnings: list[str] = field(default_factory=list)
    # Perpendicular distance between adjacent image planes. It differs from
    # spacing_slice only for a sheared/gantry-tilted stack.
    spacing_slice_normal: float | None = None
    # False when the source carried no usable PixelSpacing (missing, zero or
    # non-finite). ``spacing_row``/``spacing_col`` then hold a documented
    # 1.0 mm placeholder so the geometry stays usable for orientation and
    # aspect correction, but their millimetre values must not be reported as
    # measurements: no voxel size is actually known.
    pixel_spacing_valid: bool = True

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

    @property
    def slice_normal(self) -> np.ndarray:
        """Unit normal to the source-image planes (not necessarily the k-axis)."""
        normal = _cross(self.row_dir, self.col_dir)
        length = float(np.linalg.norm(normal))
        if length <= 1e-8:
            return _normalize(self.slice_dir)
        return normal / length

    @property
    def slice_plane_spacing(self) -> float:
        """Perpendicular gap between adjacent source-image planes, in mm."""
        value = self.spacing_slice_normal
        if value is not None and value > 1e-8:
            return float(value)
        step = np.asarray(self.slice_dir, dtype=np.float64) * float(self.spacing_slice)
        projected = abs(float(np.dot(step, self.slice_normal)))
        return projected if projected > 1e-8 else float(self.spacing_slice)

    @property
    def direction_matrix_xyz(self) -> np.ndarray:
        """Direction matrix with voxel x/y/z axes as columns.

        This layout follows the image-index convention used by ITK: physical coordinates are
        ``origin + direction_matrix_xyz @ (spacing_xyz * index_xyz)``. The
        matrix may be non-orthogonal for a gantry-tilted/sheared slice stack.
        """
        return np.column_stack([
            np.asarray(self.row_dir, dtype=np.float64),
            np.asarray(self.col_dir, dtype=np.float64),
            np.asarray(self.slice_dir, dtype=np.float64),
        ])

    @property
    def voxel_volume_mm3(self) -> float:
        """Physical voxel volume from the full affine basis, including shear."""
        basis = self.direction_matrix_xyz @ np.diag([
            float(self.spacing_col), float(self.spacing_row), float(self.spacing_slice)
        ])
        try:
            value = abs(float(np.linalg.det(basis)))
            return value if np.isfinite(value) and value > 0 else 0.0
        except Exception:
            return 0.0

    def is_anisotropic(self) -> bool:
        vals = [self.spacing_row, self.spacing_col, self.slice_plane_spacing]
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
            f"spacing={self.spacing_row:.3f}/{self.spacing_col:.3f}/{self.spacing_slice:.3f}mm (row/col/k-step)",
            f"plane-gap={self.slice_plane_spacing:.3f}mm",
            f"origin=({self.origin[0]:.1f},{self.origin[1]:.1f},{self.origin[2]:.1f})",
        ]
        if self.is_anisotropic():
            parts.append("anisotropic")
        return " | ".join(parts)


def _explicit_image_position(im) -> Optional[np.ndarray]:
    """Return an actual patient-space position, without synthetic fallbacks."""
    fm = getattr(im, "frame_meta", None) or {}
    try:
        ipp = fm.get("image_position_patient") if isinstance(fm, dict) else None
        if ipp is not None and len(ipp) >= 3:
            value = np.array([_safe_float(ipp[k], float("nan")) for k in range(3)], dtype=np.float64)
            if np.all(np.isfinite(value)):
                return value
    except Exception:
        pass
    frame_index = int(getattr(im, "frame_index", 0) or 0)
    if not frame_index:
        try:
            ds = getattr(im, "dataset", None)
            ipp = getattr(ds, "ImagePositionPatient", None) if ds is not None else None
            if ipp is not None and len(ipp) >= 3:
                value = np.array([_safe_float(ipp[k], float("nan")) for k in range(3)], dtype=np.float64)
                if np.all(np.isfinite(value)):
                    return value
        except Exception:
            pass
    return None


def _image_position(im) -> Optional[np.ndarray]:
    """Best-effort 3-D patient position (mm) for one image/frame.

    Uses per-frame ImagePositionPatient first, then the single-frame dataset
    value. SliceLocation is kept as a legacy axial-only fallback.
    """
    position = _explicit_image_position(im)
    if position is not None:
        return position
    sl = getattr(im, "slice_location", None)
    if sl is not None:
        try:
            value = float(sl)
            if np.isfinite(value):
                return np.array([0.0, 0.0, value], dtype=np.float64)
        except Exception:
            pass
    return None


def _image_orientation_patient(im) -> Optional[np.ndarray]:
    """Return a finite, non-degenerate IOP from frame, dataset, or shared FG."""
    def parse(iop):
        try:
            if iop is None or len(iop) < 6:
                return None
            value = np.asarray([_safe_float(v, float("nan")) for v in iop[:6]], dtype=np.float64)
            if (not np.all(np.isfinite(value))
                    or np.linalg.norm(value[:3]) <= 1e-8
                    or np.linalg.norm(value[3:6]) <= 1e-8
                    or np.linalg.norm(np.cross(value[:3], value[3:6])) <= 1e-8):
                return None
            return value
        except Exception:
            return None

    fm = getattr(im, "frame_meta", None) or {}
    value = parse(fm.get("image_orientation_patient") if isinstance(fm, dict) else None)
    if value is not None:
        return value
    ds = getattr(im, "dataset", None)
    try:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared:
            planes = getattr(shared[0], "PlaneOrientationSequence", None)
            if planes:
                value = parse(getattr(planes[0], "ImageOrientationPatient", None))
                if value is not None:
                    return value
    except Exception:
        pass
    value = parse(getattr(ds, "ImageOrientationPatient", None) if ds is not None else None)
    if value is not None:
        return value
    return None


def sort_images_by_patient_position(images: Iterable) -> list:
    """Sort slices/frames along the first available IOP plane normal.

    Sorting by ImagePositionPatient[2] is wrong for oblique acquisitions and
    can reverse or scramble slices when the normal is nearly transverse to Z.
    If patient positions are unavailable, retain SliceLocation/instance order
    only as a documented legacy fallback.
    """
    imgs = list(images)
    if len(imgs) < 2:
        return imgs

    orientation = next(
        (candidate for image in imgs
         if (candidate := _image_orientation_patient(image)) is not None),
        None,
    )
    if orientation is not None:
        row_dir = _normalize(np.asarray(orientation[:3], dtype=np.float64))
        col_dir = _normalize(np.asarray(orientation[3:6], dtype=np.float64))
        normal = _normalize(_cross(row_dir, col_dir))
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def stable_tie(image):
        instance = getattr(image, "instance_number", None)
        path = getattr(image, "path", "")
        return (
            int(instance) if instance is not None else 10**9,
            str(getattr(path, "name", path)),
            int(getattr(image, "frame_index", 0) or 0),
        )

    def key(image):
        position = _explicit_image_position(image)
        if position is not None:
            return (0, float(np.dot(position, normal)), *stable_tie(image))
        slice_location = getattr(image, "slice_location", None)
        # SliceLocation is only a useful projection when the source normal is
        # close to patient Z; for oblique images, preserve instance/frame order.
        try:
            location = float(slice_location)
        except Exception:
            location = float("nan")
        if np.isfinite(location) and abs(float(normal[2])) >= 0.9:
            direction = 1.0 if normal[2] >= 0 else -1.0
            return (0, location * direction, *stable_tie(image))
        return (1, *stable_tie(image))

    return sorted(imgs, key=key)


def _slice_step_from_attr(ds, attr: str) -> Optional[float]:
    try:
        v = getattr(ds, attr, None)
        if v is not None:
            val = _safe_float(v, 0.0)
            if val > 1e-6:
                return val
    except Exception:
        pass
    return None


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
    pixel_spacing_valid = True
    ps = getattr(first, "pixel_spacing", None)
    ps_pair = _usable_spacing_pair(ps)
    if ps_pair is not None:
        spacing_row, spacing_col = ps_pair
    elif ps is None:
        pixel_spacing_valid = False
        warnings.append("PixelSpacing missing; using 1.0mm")
    else:
        # Provided but unusable (0, NaN or infinite). Clamping these to a tiny
        # value would silently turn every millimetre measurement into ~0, so
        # fall back to a 1.0 mm placeholder and say so explicitly.
        pixel_spacing_valid = False
        warnings.append(
            "PixelSpacing is invalid (zero or non-finite); millimetre measurements are not reliable"
        )

    pixel_spacings = []
    for image in imgs:
        value = _usable_spacing_pair(getattr(image, "pixel_spacing", None))
        if value is not None:
            pixel_spacings.append(value)
    if pixel_spacings and len(pixel_spacings) != len(imgs):
        # Only meaningful when *some* slices have usable spacing; if none do,
        # the invalid/missing warning above already covers it.
        warnings.append("PixelSpacing missing on one or more slices; using available values")
    if pixel_spacings and any(
        not np.allclose(value, pixel_spacings[0], rtol=1e-3, atol=1e-3)
        for value in pixel_spacings[1:]
    ):
        warnings.append("PixelSpacing varies across slices; volume uses the first slice spacing")

    # Orientation: Enhanced multi-frame images may store IOP in shared/per-frame
    # PlaneOrientationSequence rather than at dataset level.
    available_orientations = [
        value for image in imgs
        if (value := _image_orientation_patient(image)) is not None
    ]
    row_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    col_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if available_orientations:
        iop = available_orientations[0]
        row_raw = np.asarray(iop[:3], dtype=np.float64)
        col_raw = np.asarray(iop[3:6], dtype=np.float64)
        row_norm = float(np.linalg.norm(row_raw))
        col_norm = float(np.linalg.norm(col_raw))
        if row_norm > 1e-8 and col_norm > 1e-8:
            row_dir = row_raw / row_norm
            col_orthogonal = col_raw - float(np.dot(col_raw, row_dir)) * row_dir
            if float(np.linalg.norm(col_orthogonal)) > 1e-8:
                col_dir = _normalize(col_orthogonal)
                if abs(float(np.dot(row_raw / row_norm, col_raw / col_norm))) > 1e-3:
                    warnings.append("ImageOrientationPatient vectors are not orthogonal; normalized for geometry")
            else:
                row_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                col_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                warnings.append("Invalid ImageOrientationPatient; assuming axial identity orientation")
        else:
            warnings.append("Invalid ImageOrientationPatient; assuming axial identity orientation")
    else:
        warnings.append("ImageOrientationPatient missing; assuming axial identity orientation")

    if len(available_orientations) != len(imgs):
        if available_orientations:
            warnings.append("ImageOrientationPatient missing on one or more slices")
    else:
        for value in available_orientations[1:]:
            candidate_row = _normalize(np.asarray(value[:3], dtype=np.float64))
            candidate_col_raw = np.asarray(value[3:6], dtype=np.float64)
            candidate_col = _normalize(candidate_col_raw - np.dot(candidate_col_raw, candidate_row) * candidate_row)
            if not (np.allclose(candidate_row, row_dir, atol=1e-4)
                    and np.allclose(candidate_col, col_dir, atol=1e-4)):
                warnings.append("Image orientation varies across slices; stack requires resampling")
                break

    # Origin and explicit positions in patient coordinates. Never infer an
    # oblique 3-D position from a Z-only SliceLocation without warning.
    positions = [_explicit_image_position(image) for image in imgs]
    slice_normal = _normalize(_cross(row_dir, col_dir))
    origin = np.zeros(3, dtype=np.float64)
    if positions and positions[0] is not None:
        origin = positions[0].copy()
    else:
        first_location = getattr(first, "slice_location", None)
        if first_location is not None:
            # SliceLocation gives only a scalar plane coordinate, not a true
            # absolute patient position. Anchor it to the plane normal so that
            # fallback geometry remains internally consistent for oblique data.
            origin = slice_normal * _safe_float(first_location, 0.0)
            warnings.append("Only SliceLocation is available; absolute patient origin is approximate")
        else:
            warnings.append("ImagePositionPatient missing; origin set to (0,0,0)")
    if any(position is None for position in positions):
        if any(position is not None for position in positions):
            warnings.append("ImagePositionPatient missing on one or more slices; spatial mapping is approximate")
        elif any(getattr(image, "slice_location", None) is not None for image in imgs):
            warnings.append("Only SliceLocation is available; oblique patient-space geometry is approximate")

    # The volume k-axis is the actual patient-space displacement between slice
    # origins. It can include in-plane shift (gantry tilt), so retain that full
    # vector instead of forcing it perpendicular to the source image plane.
    slice_dir = slice_normal.copy()
    spacing_slice = 1.0
    spacing_slice_normal = 1.0
    step_vectors = []
    duplicate_positions = 0
    if len(positions) >= 2:
        for left, right in zip(positions, positions[1:]):
            if left is None or right is None:
                continue
            delta = right - left
            if float(np.linalg.norm(delta)) > 1e-6:
                step_vectors.append(delta)
            else:
                duplicate_positions += 1
    if duplicate_positions:
        warnings.append(
            f"Duplicate adjacent image positions detected ({duplicate_positions} interval(s)); "
            "the stack may contain multiple time points or repeated slices."
        )

    if step_vectors:
        step_array = np.asarray(step_vectors, dtype=np.float64)
        vector = np.median(step_array, axis=0)
        vector_length = float(np.linalg.norm(vector))
        vector_residuals = np.linalg.norm(step_array - vector.reshape(1, 3), axis=1)
        if vector_length > 1e-6 and np.any(vector_residuals > max(0.2, vector_length * 0.05)):
            warnings.append(
                "Slice displacement vectors vary; a single affine step only approximates this stack."
            )
        if vector_length > 1e-6:
            spacing_slice = vector_length
            slice_dir = vector / vector_length
            spacing_slice_normal = abs(float(np.dot(vector, slice_normal)))
            in_plane_shift = vector - float(np.dot(vector, slice_normal)) * slice_normal
            if float(np.linalg.norm(in_plane_shift)) > max(0.05, vector_length * 0.01):
                warnings.append(
                    "In-plane shift between slices detected (gantry tilt/shear); "
                    "the full affine is retained for patient-space mapping"
                )
    else:
        # No usable per-slice positions: fall back to SliceLocation, then to
        # SpacingBetweenSlices / SliceThickness. This is less reliable for oblique data.
        locs = [
            _safe_float(getattr(image, "slice_location", None), float("nan"))
            for image in imgs
        ]
        locs = [value for value in locs if np.isfinite(value)]
        spacing_found = False
        if len(locs) >= 2:
            diffs = [abs(locs[i] - locs[i - 1]) for i in range(1, len(locs)) if abs(locs[i] - locs[i - 1]) > 1e-6]
            if diffs:
                spacing_slice = float(np.median(diffs))
                spacing_slice_normal = spacing_slice
                spacing_found = True
                warnings.append("Slice spacing estimated from SliceLocation")
        if not spacing_found:
            ds = getattr(first, "dataset", None)
            for attr in ("SpacingBetweenSlices", "SliceThickness"):
                val = _slice_step_from_attr(ds, attr) if ds is not None else None
                if val is not None:
                    spacing_slice = float(val)
                    spacing_slice_normal = spacing_slice
                    spacing_found = True
                    warnings.append(f"Slice spacing estimated from {attr}")
                    break
        if len(imgs) >= 2 and not spacing_found:
            warnings.append("Slice positions are unavailable or identical; default slice spacing used")

    # Check irregular slice spacing using consecutive patient-position steps.
    step_lengths = np.asarray(
        [float(np.linalg.norm(vector)) for vector in step_vectors], dtype=np.float64
    )
    if len(step_lengths) >= 2:
        med = float(np.median(step_lengths))
        if med > 1e-6 and float(np.max(np.abs(step_lengths - med))) > max(0.2, med * 0.05):
            warnings.append("Irregular slice spacing detected; using median spacing")

    # Orientation label reflects the image-plane normal, not a sheared k-axis.
    orientation_label = "Oblique"
    try:
        normal = slice_normal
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
        spacing_slice_normal=spacing_slice_normal,
        pixel_spacing_valid=pixel_spacing_valid,
    )


def slice_spacing_report(images: Iterable, tol_rel: float = 0.02, tol_abs: float = 0.05) -> dict:
    """Check whether slice positions along the slice axis are uniformly spaced.

    Returns a dict:
      - ``n_slices``: number of images considered
      - ``median_spacing``: median 3-D origin-step length in mm
      - ``median_normal_spacing``: median perpendicular gap between image planes
      - ``min_spacing`` / ``max_spacing``: extreme 3-D origin-step lengths
      - ``max_deviation``: largest absolute deviation from the median (mm)
      - ``uniform``: True when every step is within ``max(tol_abs, median*tol_rel)``
      - ``gaps``: list of (index, spacing_mm, delta_from_median_mm) for outliers
      - ``warnings``: human-readable messages for the UI / reports

    Positions come from ImagePositionPatient (or SliceLocation fallback). For a
    multi-frame series (shared dataset-level IPP) per-frame SliceLocation is
    used. Volume/MPR/SEG math assumes uniform spacing, so an irregular series
    must be flagged rather than silently averaged.
    """
    imgs = sort_images_by_patient_position(list(images))
    out: dict = {
        "n_slices": len(imgs),
        "median_spacing": None,
        "median_step_length": None,
        "median_normal_spacing": None,
        "min_spacing": None,
        "max_spacing": None,
        "max_deviation": None,
        "uniform": True,
        "gaps": [],
        "normal_gaps": [],
        "warnings": [],
        "used_positions": 0,
    }
    positions: list[np.ndarray | None] = []
    explicit_count = 0
    for im in imgs:
        try:
            explicit = _explicit_image_position(im)
            explicit_count += int(explicit is not None)
            positions.append(explicit if explicit is not None else _image_position(im))
        except Exception:
            positions.append(None)
    out["used_positions"] = sum(position is not None for position in positions)
    if len(positions) < 2 or out["used_positions"] < 2:
        return out
    if explicit_count < out["used_positions"]:
        out["warnings"].append(
            "SliceLocation fallback used for one or more positions; spatial spacing is approximate."
        )
    steps: list[float] = []
    step_vectors: list[np.ndarray] = []
    step_indices: list[int] = []
    missing_intervals = 0
    for i in range(1, len(positions)):
        left, right = positions[i - 1], positions[i]
        if left is None or right is None:
            missing_intervals += 1
            continue
        delta = right - left
        dist = float(np.linalg.norm(delta))
        if np.isfinite(dist):
            steps.append(dist)
            step_vectors.append(delta)
            step_indices.append(i - 1)
    if missing_intervals:
        out["uniform"] = False
        out["warnings"].append("ImagePositionPatient is missing on one or more adjacent slices.")
    if not steps:
        return out
    arr = np.asarray(steps, dtype=np.float64)
    orientation = next(
        (value for image in imgs if (value := _image_orientation_patient(image)) is not None),
        None,
    )
    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if orientation is not None:
        normal = _normalize(np.cross(orientation[:3], orientation[3:6]))
    normal_arr = np.asarray(
        [abs(float(np.dot(vector, normal))) for vector in step_vectors], dtype=np.float64
    )
    out["median_step_length"] = float(np.median(arr[arr > 1e-6])) if np.any(arr > 1e-6) else 0.0
    positive_normal = normal_arr[normal_arr > 1e-6]
    out["median_normal_spacing"] = (
        float(np.median(positive_normal)) if positive_normal.size else 0.0
    )
    positive = arr[arr > 1e-6]
    if positive.size == 0:
        out["median_spacing"] = 0.0
        out["min_spacing"] = 0.0
        out["max_spacing"] = 0.0
        out["max_deviation"] = 0.0
        out["uniform"] = False
        out["gaps"] = [(int(index), 0.0, 0.0) for index, distance in zip(step_indices, arr, strict=True)]
        out["warnings"].append("All adjacent images have duplicate positions; slice spacing is undefined.")
        return out
    med = float(np.median(positive))
    tol = max(float(tol_abs), abs(med) * float(tol_rel))
    dev = np.abs(arr - med)
    out["median_spacing"] = med
    out["min_spacing"] = float(np.min(arr))
    out["max_spacing"] = float(np.max(arr))
    out["max_deviation"] = float(np.max(dev))
    gaps = []
    for index, s, d in zip(step_indices, arr.tolist(), dev.tolist(), strict=True):
        if d > tol:
            gaps.append((int(index), float(s), float(s - med)))
    out["gaps"] = gaps
    normal_warning = None
    if positive_normal.size:
        normal_med = float(np.median(positive_normal))
        normal_tol = max(float(tol_abs), abs(normal_med) * float(tol_rel))
        normal_dev = np.abs(normal_arr - normal_med)
        for index, spacing, deviation in zip(
            step_indices, normal_arr.tolist(), normal_dev.tolist(), strict=True
        ):
            if deviation > normal_tol:
                out["normal_gaps"].append(
                    (int(index), float(spacing), float(spacing - normal_med))
                )
        if out["normal_gaps"]:
            out["uniform"] = False
            normal_warning = (
                f"Irregular slice-plane spacing: {len(out['normal_gaps'])} interval(s) differ "
                f"from the median normal gap {normal_med:.2f} mm."
            )
    if gaps:
        out["uniform"] = False
        frac = 100.0 * len(gaps) / max(1, len(arr))
        out["warnings"].append(
            f"Irregular slice spacing: {len(gaps)} of {len(arr)} intervals differ from the "
            f"median {med:.2f} mm by more than {tol:.2f} mm (range {out['min_spacing']:.2f} to "
            f"{out['max_spacing']:.2f} mm, {frac:.0f}% of intervals). Volume, MPR and segmentation "
            f"measurements assume uniform spacing and are approximate for this series."
        )
    if normal_warning:
        out["warnings"].append(normal_warning)
    return out
