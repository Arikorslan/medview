"""Physical-space loading and display-only preparation for organ NIfTIs.

All patient coordinates in this module are LPS millimeters, matching SimpleITK,
DICOM, the MedView MPR geometry, and mesh reconstruction/export. Source masks are retained
unchanged for clinical counts/volumetry; registration, resampling, optional
refinement, and isotropic conversion produce separate display-only arrays.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .io.nifti_io import load_nifti

_RAS_TO_LPS = np.diag((-1.0, -1.0, 1.0))
_ZYX_TO_XYZ = np.asarray(
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True)
class PatientGrid:
    """A 3-D voxel grid whose affine maps ``(x,y,z)`` indices to LPS mm."""

    shape_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction_xyz: np.ndarray = field(repr=False, compare=False)
    coordinate_system: str = "LPS"

    def __post_init__(self) -> None:
        shape = tuple(int(value) for value in self.shape_zyx)
        spacing = tuple(float(value) for value in self.spacing_xyz)
        origin = tuple(float(value) for value in self.origin_xyz)
        direction = np.asarray(self.direction_xyz, dtype=np.float64).reshape(3, 3).copy()
        direction.setflags(write=False)
        object.__setattr__(self, "shape_zyx", shape)
        object.__setattr__(self, "spacing_xyz", spacing)
        object.__setattr__(self, "origin_xyz", origin)
        object.__setattr__(self, "direction_xyz", direction)
        object.__setattr__(self, "coordinate_system", str(self.coordinate_system).upper())
        validate_grid(self)

    @property
    def basis_xyz(self) -> np.ndarray:
        """Physical displacement matrix for one x/y/z index step, in mm."""
        return self.direction_xyz @ np.diag(self.spacing_xyz)

    @property
    def voxel_volume_mm3(self) -> float:
        return abs(float(np.linalg.det(self.basis_xyz)))

    def point_lps(self, index_xyz) -> np.ndarray:
        index = np.asarray(index_xyz, dtype=np.float64).reshape(3)
        return np.asarray(self.origin_xyz, dtype=np.float64) + self.basis_xyz @ index


@dataclass(frozen=True, slots=True)
class OrganDisplayOptions:
    """Optional per-organ display processing; never applied to source masks."""

    isotropic_spacing_mm: float | None = None
    keep_largest_component: bool = False
    fill_holes: bool = False
    closing_radius_mm: float = 0.0
    max_display_voxels: int = 128_000_000

    def __post_init__(self) -> None:
        if self.isotropic_spacing_mm is not None:
            value = float(self.isotropic_spacing_mm)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("Isotropic display spacing must be positive and finite")
            object.__setattr__(self, "isotropic_spacing_mm", value)
        radius = float(self.closing_radius_mm)
        if not np.isfinite(radius) or radius < 0.0:
            raise ValueError("Display closing radius must be finite and non-negative")
        object.__setattr__(self, "closing_radius_mm", radius)
        limit = int(self.max_display_voxels)
        if limit <= 0:
            raise ValueError("Maximum display voxel count must be positive")
        object.__setattr__(self, "max_display_voxels", limit)


@dataclass(slots=True)
class OrganMaskData:
    """One original organ mask plus physically aligned display-only variants."""

    organ_id: str
    name: str
    source_path: str
    original_mask: np.ndarray = field(repr=False)
    original_grid: PatientGrid
    reference_grid: PatientGrid
    aligned_mask_zyx: np.ndarray = field(repr=False)
    cpu_display_mask_zyx: np.ndarray = field(repr=False)
    display_mask_zyx: np.ndarray = field(repr=False)
    display_grid: PatientGrid
    original_voxel_count: int
    original_voxel_volume_mm3: float
    original_volume_mm3: float
    display_voxel_count: int
    aligned_volume_mm3: float
    mesh_cache_key: str
    warnings: list[str] = field(default_factory=list)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def surface_spec(
        self,
        *,
        color=(0.88, 0.48, 0.28),
        opacity: float = 0.95,
        visible: bool = True,
        smoothing_iterations: int = 28,
        smoothing_passband: float = 0.1,
        decimation: float = 0.0,
    ) -> dict[str, Any]:
        """Build a geometry-preserving payload for mesh export and downstream processing."""
        return {
            "organ_id": self.organ_id,
            "name": self.name,
            "source_path": self.source_path,
            "mask_zyx": self.display_mask_zyx,
            "spacing_xyz": self.display_grid.spacing_xyz,
            "origin_xyz": self.display_grid.origin_xyz,
            "direction_xyz": self.display_grid.direction_xyz,
            "cpu_mask_zyx": self.cpu_display_mask_zyx,
            "cpu_spacing_xyz": self.reference_grid.spacing_xyz,
            "cpu_origin_xyz": self.reference_grid.origin_xyz,
            "cpu_direction_xyz": self.reference_grid.direction_xyz,
            "mesh_cache_key": self.mesh_cache_key,
            "color": color,
            "opacity": opacity,
            "visible": visible,
            "smoothing_iterations": smoothing_iterations,
            "smoothing_passband": smoothing_passband,
            "decimation": decimation,
            "original_voxel_count": self.original_voxel_count,
            "original_volume_mm3": self.original_volume_mm3,
            "original_voxel_volume_mm3": self.original_voxel_volume_mm3,
            "validation": dict(self.validation),
            "warnings": tuple(self.warnings),
        }


def validate_grid(grid: PatientGrid) -> None:
    """Reject unusable geometry without assuming an axial or right-handed grid."""
    if len(grid.shape_zyx) != 3 or any(value <= 0 for value in grid.shape_zyx):
        raise ValueError(f"Image grid must have three positive dimensions; got {grid.shape_zyx}")
    spacing = np.asarray(grid.spacing_xyz, dtype=np.float64)
    origin = np.asarray(grid.origin_xyz, dtype=np.float64)
    direction = np.asarray(grid.direction_xyz, dtype=np.float64)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0):
        raise ValueError("Image spacing must contain three positive finite values")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction)):
        raise ValueError("Image origin and direction must contain finite values")
    if grid.coordinate_system != "LPS":
        raise ValueError(
            f"Expected LPS physical coordinates after NIfTI conversion; got {grid.coordinate_system}"
        )
    basis = direction @ np.diag(spacing)
    determinant = float(np.linalg.det(basis))
    if not np.isfinite(determinant) or abs(determinant) <= 1e-8:
        raise ValueError("Image physical geometry is singular")
    if float(np.linalg.cond(basis)) > 1e8:
        raise ValueError("Image physical geometry is ill-conditioned")


def grid_from_nifti_metadata(meta: dict[str, Any], shape_zyx) -> PatientGrid:
    """Convert NIfTI metadata from SimpleITK or NiBabel into one LPS convention."""
    metadata = dict(meta or {})
    shape = tuple(int(value) for value in shape_zyx)

    affine_lps = metadata.get("affine_lps")
    affine_ras = metadata.get("affine_ras")
    affine = metadata.get("affine")
    coordinate_system = str(
        metadata.get("physical_coordinate_system")
        or metadata.get("coordinate_system")
        or ""
    ).upper()

    if affine_lps is not None or affine_ras is not None or affine is not None:
        raw_affine = np.asarray(
            affine_lps if affine_lps is not None else
            affine_ras if affine_ras is not None else affine,
            dtype=np.float64,
        ).reshape(4, 4)
        is_ras = affine_ras is not None or (
            affine_lps is None and coordinate_system == "RAS"
        ) or (
            affine_lps is None and affine_ras is None and "direction" not in metadata
        )
        affine_mm = raw_affine.copy()
        if is_ras:
            affine_mm[:3, :] = _RAS_TO_LPS @ affine_mm[:3, :]
        spatial_scale = float(metadata.get("spatial_unit_scale_to_mm", 1.0))
        if not np.isfinite(spatial_scale) or spatial_scale <= 0.0:
            raise ValueError("NIfTI spatial unit scale must be positive and finite")
        affine_mm[:3, :] *= spatial_scale
        columns = affine_mm[:3, :3]
        spacing = np.linalg.norm(columns, axis=0)
        if np.any(spacing <= 1e-8) or not np.all(np.isfinite(spacing)):
            raise ValueError("NIfTI affine contains a degenerate spatial axis")
        direction = columns / spacing[np.newaxis, :]
        origin = affine_mm[:3, 3]
    else:
        spacing_value = metadata.get("spacing_xyz")
        if spacing_value is None:
            spacing_zyx = metadata.get("spacing_zyx_mm") or metadata.get("spacing_zyx")
            if spacing_zyx is None:
                raise ValueError("NIfTI is missing physical spacing metadata")
            spacing_value = (spacing_zyx[2], spacing_zyx[1], spacing_zyx[0])
        spacing = np.asarray(spacing_value, dtype=np.float64).reshape(3)
        origin_value = metadata.get("origin_xyz_mm") or metadata.get("origin_xyz") or metadata.get("origin")
        if origin_value is None:
            raise ValueError("NIfTI is missing a physical origin")
        origin = np.asarray(origin_value, dtype=np.float64).reshape(3)
        direction_value = metadata.get("direction_xyz")
        if direction_value is not None:
            direction = np.asarray(direction_value, dtype=np.float64).reshape(3, 3)
        elif metadata.get("direction") is not None:
            direction = np.asarray(metadata["direction"], dtype=np.float64).reshape(3, 3)
        else:
            direction = np.eye(3, dtype=np.float64)
        if coordinate_system == "RAS":
            origin = _RAS_TO_LPS @ origin
            direction = _RAS_TO_LPS @ direction

    return PatientGrid(
        shape_zyx=shape,
        spacing_xyz=tuple(float(value) for value in spacing),
        origin_xyz=tuple(float(value) for value in origin),
        direction_xyz=direction,
        coordinate_system="LPS",
    )


def grid_from_volume_geometry(geometry) -> PatientGrid:
    """Adapt the DICOM/MPR VolumeGeometry object without changing its LPS basis."""
    return PatientGrid(
        shape_zyx=tuple(int(value) for value in geometry.shape),
        spacing_xyz=(
            float(geometry.spacing_col),
            float(geometry.spacing_row),
            float(geometry.spacing_slice),
        ),
        origin_xyz=tuple(float(value) for value in np.asarray(geometry.origin).reshape(3)),
        direction_xyz=np.asarray(geometry.direction_matrix_xyz, dtype=np.float64),
        coordinate_system="LPS",
    )


def grids_match(first: PatientGrid, second: PatientGrid, *, tolerance_mm: float = 1e-4) -> bool:
    """Return whether two arrays share the same voxel-for-voxel physical grid."""
    return (
        first.shape_zyx == second.shape_zyx
        and np.allclose(first.spacing_xyz, second.spacing_xyz, atol=tolerance_mm, rtol=1e-6)
        and np.allclose(first.origin_xyz, second.origin_xyz, atol=tolerance_mm, rtol=0.0)
        and np.allclose(first.direction_xyz, second.direction_xyz, atol=1e-6, rtol=0.0)
    )


def _grid_edge_corners(grid: PatientGrid, low_xyz, high_xyz) -> np.ndarray:
    lo = np.asarray(low_xyz, dtype=np.float64).reshape(3)
    hi = np.asarray(high_xyz, dtype=np.float64).reshape(3)
    return np.asarray(
        [
            np.asarray(grid.origin_xyz, dtype=np.float64) + grid.basis_xyz @ np.asarray((x, y, z))
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ],
        dtype=np.float64,
    )


def physical_bounds_lps(grid: PatientGrid, mask_zyx: np.ndarray | None = None):
    """Return an LPS-axis-aligned bound box for a grid or its occupied mask extent."""
    if mask_zyx is None:
        z_size, y_size, x_size = grid.shape_zyx
        low_xyz = (-0.5, -0.5, -0.5)
        high_xyz = (x_size - 0.5, y_size - 0.5, z_size - 0.5)
    else:
        mask = np.asarray(mask_zyx)
        if mask.ndim != 3 or tuple(mask.shape) != grid.shape_zyx:
            raise ValueError("Mask shape must match its physical grid")
        occupied = np.asarray(mask != 0)
        if not np.any(occupied):
            raise ValueError("Cannot measure physical bounds of an empty mask")
        indices = np.nonzero(occupied)
        z0, z1 = int(np.min(indices[0])), int(np.max(indices[0]))
        y0, y1 = int(np.min(indices[1])), int(np.max(indices[1]))
        x0, x1 = int(np.min(indices[2])), int(np.max(indices[2]))
        low_xyz = (x0 - 0.5, y0 - 0.5, z0 - 0.5)
        high_xyz = (x1 + 0.5, y1 + 0.5, z1 + 0.5)
    corners = _grid_edge_corners(grid, low_xyz, high_xyz)
    return np.min(corners, axis=0), np.max(corners, axis=0)


def _aabb_overlap_fraction(first_bounds, second_bounds) -> float:
    first_low, first_high = first_bounds
    second_low, second_high = second_bounds
    first_span = np.maximum(0.0, np.asarray(first_high) - np.asarray(first_low))
    second_span = np.maximum(0.0, np.asarray(second_high) - np.asarray(second_low))
    first_volume = float(np.prod(first_span))
    second_volume = float(np.prod(second_span))
    intersection_span = np.maximum(
        0.0,
        np.minimum(first_high, second_high) - np.maximum(first_low, second_low),
    )
    intersection_volume = float(np.prod(intersection_span))
    denominator = min(first_volume, second_volume)
    return intersection_volume / denominator if denominator > 1e-12 else 0.0


def resample_binary_mask(
    mask_zyx: np.ndarray,
    source_grid: PatientGrid,
    target_grid: PatientGrid,
    *,
    progress=None,
) -> np.ndarray:
    """Nearest-neighbor resample a binary mask between LPS physical grids."""
    source = np.asarray(mask_zyx)
    if source.ndim != 3 or tuple(source.shape) != source_grid.shape_zyx:
        raise ValueError("Source mask shape does not match its physical grid")
    if source.dtype.kind not in "buif":
        raise ValueError("Source mask must contain real numeric or boolean values")
    if source.dtype.kind == "f" and not np.all(np.isfinite(source)):
        raise ValueError("Source mask contains non-finite values")
    if source.dtype.kind in "iu" and np.any(source < 0):
        raise ValueError("Organ masks cannot contain negative labels")
    if grids_match(source_grid, target_grid):
        return np.ascontiguousarray(source != 0, dtype=np.uint8)

    source_binary = np.asarray(source != 0, dtype=np.uint8)
    inverse_source = np.linalg.inv(source_grid.basis_xyz)
    matrix_xyz = inverse_source @ target_grid.basis_xyz
    offset_xyz = inverse_source @ (
        np.asarray(target_grid.origin_xyz, dtype=np.float64)
        - np.asarray(source_grid.origin_xyz, dtype=np.float64)
    )
    matrix_zyx = _ZYX_TO_XYZ @ matrix_xyz @ _ZYX_TO_XYZ
    offset_zyx = _ZYX_TO_XYZ @ offset_xyz

    try:
        from scipy import ndimage
    except ImportError:
        ndimage = None
    if ndimage is not None:
        if progress:
            progress(0, 1, "Resampling organ mask in physical space...")
        result = ndimage.affine_transform(
            source_binary,
            matrix_zyx,
            offset=offset_zyx,
            output_shape=target_grid.shape_zyx,
            output=np.uint8,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        )
        if progress:
            progress(1, 1, "Physical-space organ alignment complete.")
        return np.ascontiguousarray(result)

    # Pure NumPy fallback. Work in bounded flat chunks to avoid a full coordinate
    # mesh for large CT volumes when SciPy is not installed.
    result = np.zeros(target_grid.shape_zyx, dtype=np.uint8)
    total = int(result.size)
    chunk_size = 750_000
    source_z, source_y, source_x = source_grid.shape_zyx
    flat_output = result.reshape(-1)
    for start in range(0, total, chunk_size):
        stop = min(total, start + chunk_size)
        flat_indices = np.arange(start, stop, dtype=np.int64)
        z = flat_indices // (target_grid.shape_zyx[1] * target_grid.shape_zyx[2])
        remainder = flat_indices % (target_grid.shape_zyx[1] * target_grid.shape_zyx[2])
        y = remainder // target_grid.shape_zyx[2]
        x = remainder % target_grid.shape_zyx[2]
        target_xyz = np.vstack((x, y, z)).astype(np.float64, copy=False)
        source_xyz = matrix_xyz @ target_xyz + offset_xyz[:, None]
        nearest_xyz = np.floor(source_xyz + 0.5).astype(np.int64)
        sx, sy, sz = nearest_xyz
        valid = (
            (sx >= 0) & (sx < source_x)
            & (sy >= 0) & (sy < source_y)
            & (sz >= 0) & (sz < source_z)
        )
        if np.any(valid):
            flat_output[flat_indices[valid]] = source_binary[sz[valid], sy[valid], sx[valid]]
        if progress and (start == 0 or stop == total or stop // chunk_size != start // chunk_size):
            progress(stop, total, "Resampling organ mask in physical space...")
    return result


def _largest_component(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    if count <= 1:
        return np.asarray(mask, dtype=bool)
    sizes = np.bincount(labels.reshape(-1))
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _physical_closing_structure(grid: PatientGrid, radius_mm: float) -> np.ndarray:
    basis = grid.basis_xyz
    axis_steps = np.linalg.norm(basis, axis=0)
    radii_xyz = np.ceil(radius_mm / np.maximum(axis_steps, 1e-6)).astype(int)
    x_offsets, y_offsets, z_offsets = np.meshgrid(
        np.arange(-radii_xyz[0], radii_xyz[0] + 1),
        np.arange(-radii_xyz[1], radii_xyz[1] + 1),
        np.arange(-radii_xyz[2], radii_xyz[2] + 1),
        indexing="ij",
    )
    offsets_xyz = np.stack((x_offsets, y_offsets, z_offsets), axis=-1)
    physical = offsets_xyz @ basis.T
    distance_squared = np.sum(physical * physical, axis=-1)
    structure_xyz = distance_squared <= radius_mm * radius_mm + 1e-9
    return np.transpose(structure_xyz, (2, 1, 0))


def preprocess_display_mask(
    mask_zyx: np.ndarray,
    grid: PatientGrid,
    options: OrganDisplayOptions,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine one organ independently, returning a fresh display-only uint8 mask."""
    source = np.asarray(mask_zyx)
    if source.ndim != 3 or tuple(source.shape) != grid.shape_zyx:
        raise ValueError("Display mask shape does not match its physical grid")
    if source.dtype.kind == "f" and not np.all(np.isfinite(source)):
        raise ValueError("Display mask contains non-finite values")
    result = np.array(source != 0, dtype=bool, copy=True, order="C")
    before = int(np.count_nonzero(result))
    if before == 0:
        raise ValueError("Cannot preprocess an empty organ mask")

    needs_scipy = (
        options.keep_largest_component
        or options.fill_holes
        or options.closing_radius_mm > 0.0
    )
    ndimage = None
    if needs_scipy:
        try:
            from scipy import ndimage as _ndimage
            ndimage = _ndimage
        except Exception as exc:
            raise RuntimeError(
                "Display-only component/hole/closing refinement requires SciPy"
            ) from exc
    if options.keep_largest_component:
        result = _largest_component(result)
    if options.fill_holes:
        result = ndimage.binary_fill_holes(result)
    if options.closing_radius_mm > 0.0:
        structure = _physical_closing_structure(grid, options.closing_radius_mm)
        padding = tuple((size // 2, size // 2) for size in structure.shape)
        padded = np.pad(result, padding, mode="constant", constant_values=False)
        closed = ndimage.binary_closing(padded, structure=structure)
        crop = tuple(
            slice(before, before + size)
            for (before, _after), size in zip(padding, result.shape, strict=True)
        )
        result = closed[crop]
    result = np.ascontiguousarray(result, dtype=np.uint8)
    after = int(np.count_nonzero(result))
    result.setflags(write=False)
    return result, {
        "independent_binary_preprocessing": True,
        "keep_largest_component": bool(options.keep_largest_component),
        "fill_holes": bool(options.fill_holes),
        "closing_radius_mm": float(options.closing_radius_mm),
        "voxels_before": before,
        "voxels_after": after,
    }


def _orthonormal_display_direction(direction_xyz: np.ndarray) -> np.ndarray:
    matrix = np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
    first = matrix[:, 0]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= 1e-8:
        raise ValueError("Cannot construct isotropic display orientation")
    first = first / first_norm
    second = matrix[:, 1] - float(np.dot(matrix[:, 1], first)) * first
    second_norm = float(np.linalg.norm(second))
    if second_norm <= 1e-8:
        raise ValueError("Cannot construct isotropic display orientation")
    second = second / second_norm
    third = np.cross(first, second)
    third_norm = float(np.linalg.norm(third))
    if third_norm <= 1e-8:
        raise ValueError("Cannot construct isotropic display orientation")
    third = third / third_norm
    if float(np.dot(third, matrix[:, 2])) < 0.0:
        third = -third
    return np.column_stack((first, second, third))


def isotropic_grid_for_mask(
    mask_zyx: np.ndarray,
    source_grid: PatientGrid,
    spacing_mm: float,
    *,
    max_voxels: int = 128_000_000,
) -> PatientGrid:
    """Make a tight, orthonormal, isotropic display grid around one organ."""
    mask = np.asarray(mask_zyx)
    if mask.ndim != 3 or tuple(mask.shape) != source_grid.shape_zyx:
        raise ValueError("Mask shape must match the physical source grid")
    # Axis reductions avoid three int64 coordinate arrays, each as large as the
    # number of foreground voxels, for large organs.
    occupied = [np.flatnonzero(np.any(mask, axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    if any(axis.size == 0 for axis in occupied):
        raise ValueError("Cannot construct a display grid from an empty mask")
    (z0,z1), (y0,y1), (x0,x1) = [(int(axis[0]), int(axis[-1])) for axis in occupied]
    occupied_corners = _grid_edge_corners(
        source_grid,
        (x0 - 0.5, y0 - 0.5, z0 - 0.5),
        (x1 + 0.5, y1 + 0.5, z1 + 0.5),
    )
    direction = _orthonormal_display_direction(source_grid.direction_xyz)
    projected = occupied_corners @ direction
    low = np.min(projected, axis=0)
    high = np.max(projected, axis=0)
    spacing = float(spacing_mm)
    dimensions_xyz = np.maximum(1, np.ceil((high - low) / spacing).astype(np.int64) + 2)
    voxel_count = int(np.prod(dimensions_xyz, dtype=np.int64))
    if voxel_count > int(max_voxels):
        raise ValueError(
            f"Isotropic display grid would contain {voxel_count:,} voxels "
            f"(limit {int(max_voxels):,}); choose a coarser spacing"
        )
    first_center = low - 0.5 * spacing
    origin = direction @ first_center
    shape_zyx = tuple(int(value) for value in dimensions_xyz[::-1])
    return PatientGrid(
        shape_zyx=shape_zyx,
        spacing_xyz=(spacing, spacing, spacing),
        origin_xyz=tuple(float(value) for value in origin),
        direction_xyz=direction,
        coordinate_system="LPS",
    )


def _mask_fingerprint(mask_zyx: np.ndarray, grid: PatientGrid, options: OrganDisplayOptions) -> str:
    array = np.ascontiguousarray(mask_zyx, dtype=np.uint8)
    digest = hashlib.blake2b(digest_size=20)
    digest.update(memoryview(array).cast("B"))
    digest.update(np.asarray(grid.shape_zyx, dtype=np.int64).tobytes())
    digest.update(np.asarray(grid.spacing_xyz, dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.origin_xyz, dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.direction_xyz, dtype=np.float64).tobytes())
    digest.update(repr(options).encode("utf-8"))
    return digest.hexdigest()


def _overlap_with_loaded_organs(
    organ_id: str,
    name: str,
    aligned_mask: np.ndarray,
    existing_organs: Iterable[OrganMaskData],
) -> list[str]:
    warnings: list[str] = []
    current_count = int(np.count_nonzero(aligned_mask))
    if current_count == 0:
        return warnings
    for other in existing_organs:
        if other.organ_id == organ_id:
            continue
        previous = np.asarray(other.aligned_mask_zyx) != 0
        current = np.asarray(aligned_mask) != 0
        if previous.shape != current.shape:
            warnings.append(
                f"Could not compare overlap with {other.name}: aligned masks have different shapes."
            )
            continue
        overlap = int(np.count_nonzero(previous & current))
        if overlap == 0:
            continue
        denominator = min(current_count, int(np.count_nonzero(previous)))
        fraction = overlap / max(1, denominator)
        if fraction >= 0.01 or overlap >= 100:
            warnings.append(
                f"Physical-space overlap with {other.name}: {overlap:,} CT voxels "
                f"({fraction:.1%} of the smaller organ mask)."
            )
    return warnings


def prepare_organ_mask(
    mask_zyx: np.ndarray,
    metadata: dict[str, Any],
    reference_grid: PatientGrid,
    *,
    organ_id: str,
    name: str,
    source_path: str = "",
    existing_organs: Iterable[OrganMaskData] = (),
    options: OrganDisplayOptions | None = None,
    progress=None,
) -> OrganMaskData:
    """Validate, physically align, and prepare one binary organ for display."""
    settings = options or OrganDisplayOptions()
    reference_organs = tuple(existing_organs)
    original = np.asarray(mask_zyx)
    if original.ndim != 3 or any(int(value) <= 0 for value in original.shape):
        raise ValueError(f"Organ mask must be a non-empty 3-D (z,y,x) array; got {original.shape}")
    if original.dtype.kind not in "buif":
        raise ValueError("Organ mask must contain boolean or real numeric values")
    if original.dtype.kind == "f" and not np.all(np.isfinite(original)):
        raise ValueError("Organ mask contains non-finite values")
    if original.dtype.kind in "iu" and np.any(original < 0):
        raise ValueError("Organ mask cannot contain negative labels")
    source_grid = grid_from_nifti_metadata(metadata, original.shape)
    if source_grid.coordinate_system != reference_grid.coordinate_system:
        raise ValueError("Organ mask and reference CT use different physical coordinate systems")
    original_binary = np.asarray(original != 0)
    original_count = int(np.count_nonzero(original_binary))
    if original_count == 0:
        raise ValueError(f"Organ mask {name!r} contains no foreground voxels")

    organ_bounds = physical_bounds_lps(source_grid, original_binary)
    reference_bounds = physical_bounds_lps(reference_grid)
    aabb_overlap = _aabb_overlap_fraction(organ_bounds, reference_bounds)
    if progress:
        progress(0, 4, f"Validating physical geometry for {name}...")
    aligned = resample_binary_mask(
        original_binary.astype(np.uint8, copy=False),
        source_grid,
        reference_grid,
        progress=(
            (lambda _current, _total, message: progress(1, 4, message))
            if progress else None
        ),
    )
    aligned_count = int(np.count_nonzero(aligned))
    if aligned_count == 0:
        raise ValueError(
            f"No {name} foreground voxels fall inside the source CT in physical space. "
            "Check the NIfTI LPS/RAS orientation, origin, spacing, and series identity."
        )

    warnings: list[str] = []
    if not grids_match(source_grid, reference_grid):
        warnings.append(
            "NIfTI grid differs from the source CT; display mask was nearest-neighbor "
            "resampled in LPS physical space (the original mask/grid were retained)."
        )
    if aabb_overlap < 0.5:
        warnings.append(
            f"Only about {aabb_overlap:.0%} of the organ bounding box intersects the source CT FOV."
        )
    original_volume = float(original_count * source_grid.voxel_volume_mm3)
    aligned_volume = float(aligned_count * reference_grid.voxel_volume_mm3)
    if original_volume > 1e-8:
        volume_error = abs(aligned_volume - original_volume) / original_volume
        if volume_error > 0.20:
            warnings.append(
                f"Aligned-mask voxel volume differs from source-grid volume by {volume_error:.1%}; "
                "review physical alignment and resampling resolution."
            )
    if progress:
        progress(2, 4, f"Preprocessing display mask for {name}...")

    aligned_for_display, preprocessing = preprocess_display_mask(
        aligned, reference_grid, settings
    )
    aligned.setflags(write=False)
    display_grid = reference_grid
    display_mask = aligned_for_display
    isotropic_requested = settings.isotropic_spacing_mm is not None
    if isotropic_requested:
        display_grid = isotropic_grid_for_mask(
            aligned_for_display,
            reference_grid,
            float(settings.isotropic_spacing_mm),
            max_voxels=settings.max_display_voxels,
        )
        display_mask = resample_binary_mask(
            aligned_for_display,
            reference_grid,
            display_grid,
            progress=(
                (lambda _current, _total, message: progress(3, 4, message))
                if progress else None
            ),
        )
        if not np.any(display_mask):
            raise ValueError(
                f"Isotropic display resampling produced an empty mask for {name}; "
                "try a coarser target spacing."
            )
        display_mask.setflags(write=False)
    display_count = int(np.count_nonzero(display_mask))

    overlap_warnings = _overlap_with_loaded_organs(
        str(organ_id), str(name), aligned, reference_organs
    )
    warnings.extend(overlap_warnings)
    fingerprint = _mask_fingerprint(display_mask, display_grid, settings)
    validation = {
        "physical_coordinate_system": "LPS",
        "source_grid_matches_ct": grids_match(source_grid, reference_grid),
        "source_mask_aabb_overlap_fraction": float(aabb_overlap),
        "original_voxel_count": original_count,
        "aligned_voxel_count": aligned_count,
        "original_volume_mm3": original_volume,
        "aligned_volume_mm3": aligned_volume,
        "display_grid_shape_zyx": list(display_grid.shape_zyx),
        "display_spacing_xyz_mm": list(display_grid.spacing_xyz),
        "display_isotropic": bool(isotropic_requested),
        "pairwise_overlap_warnings": list(overlap_warnings),
    }
    if progress:
        progress(4, 4, f"Display mask ready for {name}.")
    return OrganMaskData(
        organ_id=str(organ_id),
        name=str(name),
        source_path=str(source_path),
        original_mask=original,
        original_grid=source_grid,
        reference_grid=reference_grid,
        aligned_mask_zyx=aligned,
        cpu_display_mask_zyx=aligned_for_display,
        display_mask_zyx=display_mask,
        display_grid=display_grid,
        original_voxel_count=original_count,
        original_voxel_volume_mm3=float(source_grid.voxel_volume_mm3),
        original_volume_mm3=original_volume,
        display_voxel_count=display_count,
        aligned_volume_mm3=aligned_volume,
        mesh_cache_key=fingerprint,
        warnings=warnings,
        preprocessing=preprocessing,
        validation=validation,
    )


def load_organ_nifti(
    path: str | Path,
    reference_grid: PatientGrid,
    *,
    organ_id: str | None = None,
    name: str | None = None,
    existing_organs: Iterable[OrganMaskData] = (),
    options: OrganDisplayOptions | None = None,
    progress=None,
) -> OrganMaskData:
    """Load and prepare one TotalSegmentator (or other binary) organ NIfTI."""
    source = Path(path)
    if progress:
        progress(0, 100, f"Reading {source.name}...")
    array, metadata = load_nifti(source)
    if progress:
        progress(15, 100, f"Validating {source.name} in physical space...")
    resolved = str(source.resolve())
    stable_id = str(organ_id or resolved)
    display_name = str(name or source.name.removesuffix(".nii.gz").removesuffix(".nii"))

    def scaled_progress(current, total, message):
        if progress:
            denominator = max(1, int(total))
            value = 15 + int(80 * min(1.0, max(0.0, current / denominator)))
            progress(value, 100, message)

    result = prepare_organ_mask(
        array,
        metadata,
        reference_grid,
        organ_id=stable_id,
        name=display_name,
        source_path=resolved,
        existing_organs=existing_organs,
        options=options,
        progress=scaled_progress,
    )
    if progress:
        progress(100, 100, f"Loaded {display_name} in LPS physical space.")
    return result


def format_organ_report(organ: OrganMaskData) -> str:
    """Human-readable summary that distinguishes source measurements from display."""
    lines = [
        f"{organ.name}: {organ.original_voxel_count:,} original voxels",
        f"Original-grid volume: {organ.original_volume_mm3 / 1000.0:.2f} mL",
        (
            f"Original spacing (x/y/z): {organ.original_grid.spacing_xyz[0]:.3f}/"
            f"{organ.original_grid.spacing_xyz[1]:.3f}/{organ.original_grid.spacing_xyz[2]:.3f} mm"
        ),
        (
            f"Display grid: {organ.display_grid.shape_zyx} voxels at "
            f"{organ.display_grid.spacing_xyz[0]:.3f}/"
            f"{organ.display_grid.spacing_xyz[1]:.3f}/"
            f"{organ.display_grid.spacing_xyz[2]:.3f} mm"
        ),
        "Source mask and volumetry are unchanged; all resampling/refinement is display-only.",
    ]
    if organ.warnings:
        lines.extend(f"Warning: {message}" for message in organ.warnings)
    return "\n".join(lines)
