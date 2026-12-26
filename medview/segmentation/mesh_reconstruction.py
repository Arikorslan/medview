"""NIfTI mask-to-patient-space mesh reconstruction and GLB export.

The clinical mask and its NIfTI affine are treated as immutable inputs. Vertices
are generated in absolute LPS millimetres, then rotated by one documented,
origin-preserving transform into glTF's conventional Y-up axes. No organ is
independently recentered.
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .organ_reconstruction import (
    PatientGrid,
    isotropic_grid_for_mask,
    resample_binary_mask,
    validate_grid,
)

# glTF coordinates are right-handed and Y-up:
#   +X = patient Left, +Y = patient Superior, +Z = patient Anterior.
# This is a pure rotation of patient LPS: (x, y, z) -> (x, z, -y).
LPS_TO_GLTF_Y_UP = np.asarray(
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    dtype=np.float64,
)
GLTF_Y_UP_TO_LPS = LPS_TO_GLTF_Y_UP.T
_RAS_TO_LPS = np.diag((-1.0, -1.0, 1.0))
_SPATIAL_UNIT_TO_MM = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}


@dataclass(frozen=True, slots=True)
class MeshBuildOptions:
    """Display-mesh controls; none of these settings modify the source mask."""

    isotropic_spacing_mm: float | None = None
    # Opt-in SDF extraction; legacy binary-mask Marching Cubes remains default.
    surface_method: str = "binary"
    sdf_sigma_mm: float = 0.0
    max_sdf_working_bytes: int = 1_000_000_000
    smoothing_iterations: int = 22
    # Optional surface-domain Taubin pass to reduce voxel stair-stepping while
    # retaining the mesh connectivity. It is separate from scalar-field blur.
    taubin_lambda: float = 0.5
    taubin_nu: float = 0.53
    # Physical edge weighting reduces equal-neighbour bias on anisotropic meshes.
    taubin_weighting: str = "inverse_edge_length"
    taubin_iterations: int = 0
    # Optional cap for interactive smoothing; None preserves legacy scaling.
    smoothing_sigma_max_mm: float | None = None
    target_face_count: int | None = 250_000
    preserve_volume: bool = True
    reject_topology_regression: bool = False
    detail_protection: bool = False
    max_input_voxels: int = 256_000_000

    def __post_init__(self) -> None:
        if self.isotropic_spacing_mm is not None:
            spacing = float(self.isotropic_spacing_mm)
            if not np.isfinite(spacing) or spacing <= 0.0:
                raise ValueError("Isotropic spacing must be positive and finite")
            object.__setattr__(self, "isotropic_spacing_mm", spacing)
        method = str(self.surface_method).strip().lower()
        if method not in {"binary", "sdf"}:
            raise ValueError("Surface method must be 'binary' or 'sdf'")
        object.__setattr__(self, "surface_method", method)
        sdf_sigma = float(self.sdf_sigma_mm)
        if not np.isfinite(sdf_sigma) or sdf_sigma < 0.0 or sdf_sigma > 3.0:
            raise ValueError("SDF sigma must be finite and between 0 and 3 mm")
        object.__setattr__(self, "sdf_sigma_mm", sdf_sigma)
        sdf_memory = int(self.max_sdf_working_bytes)
        if sdf_memory <= 0:
            raise ValueError("Maximum SDF working memory must be positive")
        object.__setattr__(self, "max_sdf_working_bytes", sdf_memory)
        iterations = int(self.smoothing_iterations)
        if not 0 <= iterations <= 100:
            raise ValueError("Smoothing level must be between 0 and 100")
        object.__setattr__(self, "smoothing_iterations", iterations)
        taubin_iterations = int(self.taubin_iterations)
        if not 0 <= taubin_iterations <= 120:
            raise ValueError("Taubin smoothing iterations must be between 0 and 120")
        object.__setattr__(self, "taubin_iterations", taubin_iterations)
        if self.smoothing_sigma_max_mm is not None:
            sigma_cap = float(self.smoothing_sigma_max_mm)
            if not np.isfinite(sigma_cap) or sigma_cap < 0 or sigma_cap > 3:
                raise ValueError("Smoothing sigma cap must be between 0 and 3 mm")
            object.__setattr__(self, "smoothing_sigma_max_mm", sigma_cap)
        for name in ("taubin_lambda", "taubin_nu"): 
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, value)
        weighting = str(self.taubin_weighting).strip().lower()
        if weighting not in {"equal", "inverse_edge_length"}:
            raise ValueError("Taubin weighting must be 'equal' or 'inverse_edge_length'")
        object.__setattr__(self, "taubin_weighting", weighting)
        if self.target_face_count is not None:
            target = int(self.target_face_count)
            if target < 100:
                raise ValueError("Target mesh face count must be at least 100")
            object.__setattr__(self, "target_face_count", target)
        limit = int(self.max_input_voxels)
        if limit <= 0:
            raise ValueError("Maximum input voxel count must be positive")
        object.__setattr__(self, "max_input_voxels", limit)


@dataclass(slots=True)
class OrganMeshAsset:
    """One validated GLB mesh plus physical-space provenance and quality stats."""

    organ_id: str
    name: str
    glb_bytes: bytes = field(repr=False)
    cache_key: str
    vertex_count: int
    face_count: int
    source_voxel_count: int
    watertight: bool
    bounds_lps_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    source_grid: PatientGrid = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = False

    def metadata_json(self) -> str:
        # Geometry warnings belong to the current source, not the geometry-only
        # cache key: the same mesh can be reused with different provenance.
        warnings = [str(value) for value in self.metadata.get("warnings", [])]
        provenance = self.metadata.get("input", {})
        if isinstance(provenance, dict):
            for key in ("qform_sform_warning", "orientation_warning", "spatial_unit_warning"):
                message = provenance.get(key)
                if message and str(message) not in warnings:
                    warnings.append(str(message))
        payload = {
            **self.metadata,
            "warnings": warnings,
            "organ_id": self.organ_id,
            "name": self.name,
            "mesh_vertex_count": self.vertex_count,
            "mesh_face_count": self.face_count,
            "source_voxel_count": self.source_voxel_count,
            "watertight": self.watertight,
            "cache_hit": self.cache_hit,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def preview_mesh_options(grid: PatientGrid) -> MeshBuildOptions:
    """Return a balanced, display-only smoothing profile for segmentation previews."""
    finest_spacing_mm = min(float(value) for value in grid.spacing_xyz)
    isotropic_spacing = max(0.6, min(1.0, finest_spacing_mm))
    coarsest_spacing_mm = max(float(value) for value in grid.spacing_xyz)
    return MeshBuildOptions(
        isotropic_spacing_mm=isotropic_spacing,
        surface_method="sdf",
        sdf_sigma_mm=min(2.5, max(1.5, 0.5 * coarsest_spacing_mm)),
        taubin_iterations=20,
    )


def build_preview_organ_glb(
    mask_zyx: np.ndarray,
    grid: PatientGrid,
    *,
    organ_id: str,
    name: str | None = None,
    options: MeshBuildOptions,
    cache_dir: str | Path | None = None,
    progress=None,
) -> OrganMeshAsset:
    """Build one preview surface, retrying thin-organ SDF smoothing safely.

    Small TotalSegmentator labels can disappear at the default SDF blur. When
    that happens, retry progressively lower sigma values through an unsmoothed
    field so one fragile organ does not prevent the rest of a multi-organ scene.
    If the SDF working-memory guard rejects a large mask, use its unsmoothed
    binary surface instead of exceeding the configured resource limit.
    """
    try:
        return build_organ_glb(
            mask_zyx, grid, organ_id=organ_id, name=name, options=options,
            cache_dir=cache_dir, progress=progress,
        )
    except ValueError as exc:
        if (
            options.surface_method == "sdf"
            and "sdf working-memory estimate" in str(exc).casefold()
        ):
            fallback_options = replace(
                options,
                surface_method="binary",
                sdf_sigma_mm=0.0,
                smoothing_iterations=0,
                smoothing_sigma_max_mm=0.0,
            )
            if progress:
                progress(
                    0,
                    5,
                    f"SDF memory limit reached for {name or organ_id}; "
                    "retrying with a binary surface and the configured mesh smoothing...",
                )
            asset = build_organ_glb(
                mask_zyx, grid, organ_id=organ_id, name=name,
                options=fallback_options, cache_dir=cache_dir, progress=progress,
            )
            asset.metadata["requested_surface_method"] = options.surface_method
            asset.metadata["preview_fallback_reason"] = "sdf_working_memory_limit"
            warnings = asset.metadata.setdefault("warnings", [])
            warnings.append(
                "SDF preview exceeded the configured working-memory limit; a binary "
                "surface was generated on the same display grid with the configured "
                "mesh-smoothing passes. Compare it with the original segmentation and "
                "source slices."
            )
            return asset
        if options.surface_method != "sdf" or "zero-level surface" not in str(exc).casefold():
            raise
        sigma = float(options.sdf_sigma_mm)
        retries: list[float] = []
        while sigma > 0.05:
            sigma = max(0.0, sigma / 2.0)
            retries.append(sigma)
        if not retries or retries[-1] != 0.0:
            retries.append(0.0)
        last_error: Exception = exc
        for retry_sigma in retries:
            try:
                return build_organ_glb(
                    mask_zyx, grid, organ_id=organ_id, name=name,
                    options=replace(options, sdf_sigma_mm=retry_sigma),
                    cache_dir=cache_dir, progress=progress,
                )
            except Exception as retry_error:
                last_error = retry_error
        raise last_error


def _load_nifti_lps(path: str | Path) -> tuple[np.ndarray, PatientGrid, dict[str, Any]]:
    """Read NIfTI data and its full sform/qform affine through NiBabel.

    NiBabel is intentionally preferred in the new mesh pipeline because it
    exposes the selected NIfTI affine directly, including obliquity and shear.
    SimpleITK remains the application's broader NIfTI/MPR IO implementation.
    """
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - exercised in dependency-light installs
        raise RuntimeError(
            "NIfTI mesh reconstruction requires NiBabel. Install the "
            "optional mesh requirements before loading NIfTI masks."
        ) from exc

    source_path = Path(path)
    image = nib.load(str(source_path))
    data_xyz = np.asanyarray(image.dataobj)
    if data_xyz.ndim != 3:
        raise ValueError(f"Expected a 3-D binary NIfTI mask; got shape {data_xyz.shape}")
    if data_xyz.dtype.kind not in "buif":
        raise ValueError("NIfTI mask must contain boolean or real numeric values")
    if data_xyz.dtype.kind == "f" and not np.all(np.isfinite(data_xyz)):
        raise ValueError("NIfTI mask contains non-finite values")

    affine_ras = np.asarray(image.affine, dtype=np.float64).reshape(4, 4).copy()
    spatial_unit, _time_unit = image.header.get_xyzt_units()
    unit_scale = _SPATIAL_UNIT_TO_MM.get(str(spatial_unit).lower(), 1.0)
    affine_ras[:3, :] *= unit_scale
    affine_lps = affine_ras.copy()
    affine_lps[:3, :] = _RAS_TO_LPS @ affine_ras[:3, :]
    basis_lps = affine_lps[:3, :3]
    spacing_xyz = np.linalg.norm(basis_lps, axis=0)
    if not np.all(np.isfinite(spacing_xyz)) or np.any(spacing_xyz <= 1e-8):
        raise ValueError("NIfTI affine has a degenerate or non-finite spatial axis")
    direction_xyz = basis_lps / spacing_xyz[np.newaxis, :]
    mask_zyx = np.transpose(data_xyz, (2, 1, 0))
    grid = PatientGrid(
        shape_zyx=tuple(int(value) for value in mask_zyx.shape),
        spacing_xyz=tuple(float(value) for value in spacing_xyz),
        origin_xyz=tuple(float(value) for value in affine_lps[:3, 3]),
        direction_xyz=direction_xyz,
        coordinate_system="LPS",
    )
    validate_grid(grid)
    metadata = {
        "source_path": str(source_path.resolve()),
        "nifti_spatial_unit": str(spatial_unit or "unknown"),
        "nifti_axis_codes": [str(code or "?") for code in nib.aff2axcodes(affine_ras)],
        "spatial_unit_scale_to_mm": float(unit_scale),
        "qform_code": int(image.header["qform_code"]),
        "sform_code": int(image.header["sform_code"]),
        "affine_ras_mm": affine_ras.tolist(),
        "affine_lps_mm": affine_lps.tolist(),
        "coordinate_system": "LPS",
        "shape_zyx": list(grid.shape_zyx),
        "spacing_xyz_mm": list(grid.spacing_xyz),
        "origin_lps_mm": list(grid.origin_xyz),
        "direction_xyz": grid.direction_xyz.tolist(),
        "direction_determinant": float(np.linalg.det(grid.direction_xyz)),
        "direction_gram_error": float(
            np.linalg.norm(grid.direction_xyz.T @ grid.direction_xyz - np.eye(3))
        ),
    }
    # qform and sform can encode different reference spaces. Never silently
    # treat the preferred sform as an undisputed patient-space transform.
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if int(qcode) > 0 and int(scode) > 0:
        q_mm = np.asarray(qform, dtype=np.float64).copy()
        s_mm = np.asarray(sform, dtype=np.float64).copy()
        q_mm[:3, :] *= unit_scale
        s_mm[:3, :] *= unit_scale
        corners = np.asarray([
            (x, y, z, 1.0)
            for x in (0, image.shape[0] - 1)
            for y in (0, image.shape[1] - 1)
            for z in (0, image.shape[2] - 1)
        ], dtype=np.float64)
        max_difference = float(np.linalg.norm(
            (corners @ q_mm.T)[:, :3] - (corners @ s_mm.T)[:, :3], axis=1
        ).max())
        metadata["qform_ras_mm"] = q_mm.tolist()
        metadata["sform_ras_mm"] = s_mm.tolist()
        metadata["qform_sform_max_corner_difference_mm"] = max_difference
        if max_difference > 1e-3:
            metadata["qform_sform_warning"] = (
                "Coded qform and sform differ by up to "
                f"{max_difference:.3f} mm at image corners. The sform was selected "
                "by NiBabel; verify the correct reference before reconstruction."
            )
    if str(spatial_unit or "unknown").lower() not in _SPATIAL_UNIT_TO_MM:
        metadata["spatial_unit_warning"] = (
            "NIfTI spatial units are unknown or unsupported; affine values were "
            "interpreted as millimetres. Confirm physical measurements before use."
        )
    if int(image.header["qform_code"]) == 0 and int(image.header["sform_code"]) == 0:
        metadata["orientation_warning"] = (
            "Neither qform nor sform is coded; NiBabel's fallback affine was used. "
            "Confirm the physical origin/orientation before clinical interpretation."
        )
    return mask_zyx, grid, metadata


def _validate_binary_mask(mask_zyx: np.ndarray) -> np.ndarray:
    """Return a fresh uint8 mask, rejecting multi-label maps in bounded chunks."""
    source = np.asarray(mask_zyx)
    if source.ndim != 3 or any(int(size) <= 0 for size in source.shape):
        raise ValueError(f"Expected a non-empty 3-D (z,y,x) mask; got {source.shape}")
    if source.dtype.kind not in "buif":
        raise ValueError("Mask must contain boolean or real numeric values")
    foreground_value = None
    flat = source.reshape(-1)
    chunk_size = 8_000_000
    for start in range(0, flat.size, chunk_size):
        chunk = flat[start:start + chunk_size]
        if source.dtype.kind == "f" and not np.all(np.isfinite(chunk)):
            raise ValueError("Mask contains non-finite values")
        if np.any(chunk < 0):
            raise ValueError("Mask labels cannot be negative")
        foreground = chunk[chunk != 0]
        if foreground.size == 0:
            continue
        value = foreground[0]
        if foreground_value is None:
            foreground_value = value
        if np.any(foreground != foreground_value):
            raise ValueError(
                "Expected a binary mask with background 0 and one foreground value; "
                "found multiple distinct foreground values."
            )
    if foreground_value is None:
        raise ValueError("Organ mask is empty")
    binary = np.ascontiguousarray(source != 0, dtype=np.uint8)
    binary.setflags(write=False)
    return binary


def _cache_directory(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "MedView" / "Cache" / "mesh-cache"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "medview" / "mesh-cache"


def _mesh_cache_key(
    mask: np.ndarray,
    grid: PatientGrid,
    options: MeshBuildOptions,
) -> str:
    digest = hashlib.sha256()
    # Bump when reconstruction or safety-diagnostic semantics change.
    digest.update(b"medview-organ-mesh-v11-component-qa\0")
    digest.update(memoryview(np.ascontiguousarray(mask, dtype=np.uint8)).cast("B"))
    digest.update(np.asarray(grid.shape_zyx, dtype=np.int64).tobytes())
    digest.update(np.asarray(grid.spacing_xyz, dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.origin_xyz, dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.direction_xyz, dtype=np.float64).tobytes())
    digest.update(json.dumps(asdict(options), sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def _asset_from_cache(
    glb_path: Path,
    metadata_path: Path,
    *,
    organ_id: str,
    name: str,
    cache_key: str,
    mask: np.ndarray,
    grid: PatientGrid,
    input_metadata: dict[str, Any],
) -> OrganMeshAsset | None:
    if not glb_path.is_file() or not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload = glb_path.read_bytes()
        if (len(payload) < 12 or payload[:4] != b"glTF"
                or hashlib.sha256(payload).hexdigest() != metadata.get("glb_sha256")):
            return None
        return OrganMeshAsset(
            organ_id=str(organ_id),
            name=str(name),
            glb_bytes=payload,
            cache_key=cache_key,
            vertex_count=int(metadata.get("mesh_vertex_count", metadata.get("vertex_count"))),
            face_count=int(metadata.get("mesh_face_count", metadata.get("face_count"))),
            source_voxel_count=int(metadata["source_voxel_count"]),
            watertight=bool(metadata["watertight"]),
            bounds_lps_mm=tuple(
                tuple(float(value) for value in axis)
                for axis in metadata["bounds_lps_mm"]
            ),
            source_grid=grid,
            metadata={
                **metadata,
                "organ_id": str(organ_id),
                "name": str(name),
                "input": input_metadata,
            },
            cache_hit=True,
        )
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def build_organ_glb(
    mask_zyx: np.ndarray,
    grid: PatientGrid,
    *,
    organ_id: str,
    name: str | None = None,
    options: MeshBuildOptions | None = None,
    cache_dir: str | Path | None = None,
    input_metadata: dict[str, Any] | None = None,
    progress=None,
) -> OrganMeshAsset:
    """Extract, smooth, validate, and export one patient-positioned GLB mesh."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:  # pragma: no cover - exercised in dependency-light installs
        raise RuntimeError("scikit-image is required for marching-cubes reconstruction") from exc
    try:
        import trimesh
        from trimesh import repair, smoothing
    except ImportError as exc:  # pragma: no cover - exercised in dependency-light installs
        raise RuntimeError("Trimesh is required for smoothing and GLB export") from exc

    settings = options or MeshBuildOptions()
    validate_grid(grid)
    source = _validate_binary_mask(mask_zyx)
    if tuple(source.shape) != tuple(grid.shape_zyx):
        raise ValueError(
            f"Mask shape {tuple(source.shape)} does not match NIfTI grid {grid.shape_zyx}"
        )
    if source.size > settings.max_input_voxels:
        raise ValueError(
            f"Mask has {source.size:,} voxels; configured limit is "
            f"{settings.max_input_voxels:,}."
        )
    organ_name = str(name or organ_id)
    source_voxels = int(np.count_nonzero(source))
    provenance = dict(input_metadata or {})
    cache_key = _mesh_cache_key(source, grid, settings)
    cache_root = _cache_directory(cache_dir)
    glb_path = cache_root / f"{cache_key}.glb"
    metadata_path = cache_root / f"{cache_key}.json"
    cached = _asset_from_cache(
        glb_path,
        metadata_path,
        organ_id=organ_id,
        name=organ_name,
        cache_key=cache_key,
        mask=source,
        grid=grid,
        input_metadata=provenance,
    )
    if cached is not None:
        if progress:
            progress(1, 1, f"Reusing cached {organ_name} GLB mesh.")
        return cached

    if progress:
        progress(0, 5, f"Preparing {organ_name} display mask…")
    display_mask = np.asarray(source, dtype=np.uint8)
    display_grid = grid
    if settings.isotropic_spacing_mm is not None:
        display_grid = isotropic_grid_for_mask(
            display_mask,
            grid,
            float(settings.isotropic_spacing_mm),
            max_voxels=settings.max_input_voxels,
        )
        display_mask = resample_binary_mask(display_mask, grid, display_grid, progress=progress)
        if not np.any(display_mask):
            raise ValueError(
                f"Isotropic resampling produced an empty mesh mask for {organ_name}."
            )
    if progress:
        progress(1, 5, f"Extracting {organ_name} polygon surface ({settings.surface_method.upper()})…")

    # Restrict all field work to an organ ROI. The binary path keeps its legacy
    # physical Gaussian treatment; the SDF path computes Euclidean distances in
    # millimetres and extracts the zero level. Source voxels remain untouched.
    occupied = [np.flatnonzero(np.any(display_mask, axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    sigma_cap = settings.smoothing_sigma_max_mm
    if sigma_cap is None:
        sigma_cap = 0.5 if settings.detail_protection else 3.0
    legacy_sigma_mm = float(sigma_cap) * min(settings.smoothing_iterations, 30) / 30.0
    work_sigma_mm = settings.sdf_sigma_mm if settings.surface_method == "sdf" else legacy_sigma_mm
    sigma_zyx = work_sigma_mm / np.asarray(display_grid.spacing_xyz[::-1], dtype=np.float64)
    margin = np.maximum(2, np.ceil(4 * sigma_zyx).astype(int) + 2)
    lo = np.maximum(0, np.asarray([c[0] for c in occupied]) - margin)
    hi = np.minimum(np.asarray(display_mask.shape), np.asarray([c[-1] + 1 for c in occupied]) + margin)
    cropped = display_mask[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))]
    border = tuple((int(m), int(m)) for m in margin)
    padded_voxels = math.prod(int(n) + 2 * int(m) for n, m in zip(cropped.shape, margin))
    if padded_voxels > settings.max_input_voxels:
        raise ValueError("Display reconstruction ROI exceeds the configured voxel limit")
    padded = np.pad(cropped, border, mode="constant", constant_values=0)
    offset_zyx = lo - margin
    field = padded.astype(np.float32, copy=False)
    component_qa_available = False
    source_component_count = None
    display_field_component_count = None
    component_qa_backend = None
    label_components = None
    # Component QA is observational, not a hidden smoothing guard: explicit
    # user-selected smoothing still runs, but users get evidence if it merges
    # or removes a 6-connected component. Bound the auxiliary label volume.
    if settings.surface_method == "binary" and padded.size <= 8_000_000:
        try:
            from scipy.ndimage import label as label_components
            source_component_count = int(label_components(padded)[1])
            component_qa_available = True
            component_qa_backend = "scipy.ndimage.label (6-connected)"
        except ImportError:
            label_components = None

    def surface(volume, surface_grid, *, level=0.5, offset_zyx=(0.0, 0.0, 0.0)):
        zyx, triangles, _, _ = marching_cubes(
            np.ascontiguousarray(volume, dtype=np.float32), level=level,
            spacing=(1.0, 1.0, 1.0), gradient_direction="descent", step_size=1,
            allow_degenerate=False, method="lewiner")
        zyx += np.asarray(offset_zyx, dtype=np.float64)
        xyz = zyx[:, ::-1]
        points_lps = (np.asarray(surface_grid.origin_xyz, dtype=np.float64)[None, :]
            + (xyz * np.asarray(surface_grid.spacing_xyz, dtype=np.float64)[None, :])
            @ np.asarray(surface_grid.direction_xyz, dtype=np.float64).T)
        if not np.all(np.isfinite(points_lps)):
            raise ValueError("Marching Cubes produced non-finite physical-space vertices")
        result = trimesh.Trimesh(vertices=points_lps @ LPS_TO_GLTF_Y_UP.T,
            faces=np.asarray(triangles, dtype=np.int64), process=True, validate=True)
        result.update_faces(result.unique_faces())
        result.update_faces(result.nondegenerate_faces())
        result.remove_unreferenced_vertices()
        return result

    original_mesh = surface(field, display_grid, offset_zyx=offset_zyx)
    sdf_field = None
    if settings.surface_method == "sdf":
        try:
            from .engine3d.signed_distance import build_signed_distance_field
        except ImportError as exc:
            raise RuntimeError("SDF reconstruction requires SciPy") from exc
        # A one-voxel exterior frame ensures even a solid rectangular ROI has
        # an explicit outside class. The SDF builder adds its own metric padding.
        sdf_mask = np.pad(cropped, 1, mode="constant", constant_values=0)
        crop_origin = display_grid.point_lps(lo[::-1] - 1)
        crop_grid = PatientGrid(
            shape_zyx=tuple(int(value) for value in sdf_mask.shape),
            spacing_xyz=display_grid.spacing_xyz,
            origin_xyz=tuple(float(value) for value in crop_origin),
            direction_xyz=display_grid.direction_xyz,
        )
        sdf_field = build_signed_distance_field(
            sdf_mask, crop_grid, sigma_mm=settings.sdf_sigma_mm,
            max_working_bytes=settings.max_sdf_working_bytes,
        )
        mesh = surface(sdf_field.values_zyx, sdf_field.grid, level=0.0)
        sigma_mm = float(sdf_field.sigma_mm)
    else:
        mesh = original_mesh.copy()
        sigma_mm = legacy_sigma_mm
    requested_sigma_mm = sigma_mm
    guard_reason = None
    guard_adjustment = None
    guard_components_checked = False
    if sigma_mm > 0 and settings.surface_method == "binary":
        try:
            from scipy.ndimage import gaussian_filter
            source_count = source_component_count
            guard_components_checked = component_qa_available if settings.detail_protection else False
            v0 = abs(float(original_mesh.volume)) if original_mesh.is_watertight else 0.0
            mesh = original_mesh.copy()
            # Retry gentler sigmas before returning the unsmoothed surface.
            attempts = 3 if settings.detail_protection else 1
            for attempt in range(attempts):
                if progress:
                    progress(2, 5, f"Checking detail-preserving smoothing for {organ_name}…")
                trial_sigma = requested_sigma_mm * (0.5 ** attempt)
                field = gaussian_filter(padded.astype(np.float32),
                    sigma=trial_sigma / np.asarray(display_grid.spacing_xyz[::-1],dtype=np.float64),
                    mode="constant", cval=0.0)
                reason = None
                if not np.any(field >= 0.5):
                    reason = "smoothing removed the structure"
                    candidate = None
                else:
                    candidate = surface(field, display_grid, offset_zyx=offset_zyx)
                if settings.detail_protection and candidate is not None:
                    v1 = abs(float(candidate.volume)) if candidate.is_watertight else 0.0
                    if source_count is not None and source_count != int(label_components(field >= 0.5)[1]):
                        reason = "detected a component-count change"
                    elif candidate.euler_number != original_mesh.euler_number:
                        reason = "detected a topology change"
                    elif not v0 or not v1 or abs(v1-v0)/v0 > 0.01:
                        reason = "mesh volume changed by over 1% or could not be verified"
                if reason is None:
                    mesh = candidate
                    sigma_mm = trial_sigma
                    if attempt:
                        guard_adjustment = f"Detail guard reduced smoothing to {trial_sigma:.3f} mm after detecting a change at the requested level."
                    guard_reason = None
                    break
                if not settings.detail_protection:
                    raise ValueError("Smoothing would remove the entire structure; choose a lower setting")
                guard_reason = reason
            else:
                sigma_mm = 0.0
                mesh = original_mesh.copy()
        except ImportError as exc:
            raise RuntimeError("Surface smoothing requires scipy") from exc
    elif settings.surface_method == "binary":
        mesh = original_mesh
    if component_qa_available:
        if guard_reason and sigma_mm == 0.0:
            display_field_component_count = source_component_count
        else:
            display_field_component_count = int(label_components(field >= 0.5)[1])
    if settings.taubin_iterations:
        # Taubin's alternating positive/negative Laplacian passes suppress
        # voxel-scale stair steps with much less net shrinkage than naive
        # Laplacian smoothing. Connectivity stays fixed; geometry QA below
        # still reports topology, volume and displacement changes.
        remaining = settings.taubin_iterations
        completed_passes = 0
        # Trimesh's fast default treats every adjacent vertex equally. On
        # anisotropic physical meshes that can move a boundary by more than
        # expected along long through-plane edges. Weight neighbours by inverse
        # physical edge length by default; keep equal weighting as an explicit
        # compatibility option. Build once and reuse for the cancellation-sized
        # chunks so both weighting modes share the same fixed operator.
        laplacian_operator = smoothing.laplacian_calculation(
            mesh, equal_weight=(settings.taubin_weighting == "equal")
        ).tocsr()
        while remaining > 0:
            # Short chunks let a superseded interactive rebuild observe its
            # cancellation token promptly instead of tying up a worker through
            # the full high-smoothing pass count.
            chunk = min(8, remaining)
            smoothing.filter_taubin(mesh, lamb=settings.taubin_lambda,
                nu=settings.taubin_nu, iterations=chunk,
                laplacian_operator=laplacian_operator)
            completed_passes += chunk
            remaining -= chunk
            if progress:
                progress(2, 5, f"Smoothing display surface ({completed_passes}/{settings.taubin_iterations})…")
        try:
            repair.fix_normals(mesh, multibody=True)
        except (ValueError, RuntimeError, IndexError):
            pass
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("Taubin smoothing produced non-finite mesh geometry")
    if mesh.is_empty or len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError("Marching Cubes did not produce a usable polygon mesh")

    quality_warnings: list[str] = []
    if component_qa_available and display_field_component_count != source_component_count:
        quality_warnings.append(
            f"Display-field smoothing changed the six-connected component count "
            f"from {source_component_count} to {display_field_component_count}; "
            "this selected smoothing level was applied. Inspect thin structures and source slices."
        )
    elif not component_qa_available and settings.surface_method == "binary":
        quality_warnings.append(
            "Six-connected component QA was unavailable for this binary display-field ROI; "
            "small structures may have merged or disappeared."
        )
    if guard_adjustment:
        quality_warnings.append(guard_adjustment)
    if settings.taubin_iterations:
        quality_warnings.append(f"Applied {settings.taubin_iterations} Taubin mesh-smoothing passes ({settings.taubin_weighting} edge weighting); display geometry may shift, so compare with the immutable source segmentation and slices.")
    if guard_reason:
        quality_warnings.append("Detail guard " + guard_reason + "; displaying the original unsmoothed surface instead. Equal topology and volume do not guarantee anatomical detail.")
    boundary_faces = [
        name for name, plane in (
            ("z-min", source[0, :, :]), ("z-max", source[-1, :, :]),
            ("y-min", source[:, 0, :]), ("y-max", source[:, -1, :]),
            ("x-min", source[:, :, 0]), ("x-max", source[:, :, -1]),
        ) if np.any(plane)
    ]
    if (settings.surface_method == "binary" and settings.detail_protection
            and sigma_mm and not guard_components_checked and not guard_reason):
        quality_warnings.append("Component counting skipped for this large mask; small-component preservation is not verified.")
    if boundary_faces:
        quality_warnings.append(
            "Mask touches image boundaries (" + ", ".join(boundary_faces) + "); "
            "the zero padding creates artificial caps and the anatomy may be truncated."
        )
    try:
        repair.fix_normals(mesh, multibody=True)
    except (ValueError, RuntimeError, IndexError) as exc:
        quality_warnings.append(f"Normal orientation repair reported: {exc}")
    if progress:
        progress(2, 5, f"Checking smoothed surface for {organ_name}…")

    # Compare against the original unsmoothed surface, not the source mask's
    # voxel centres. Sampling makes this a nearest-vertex approximation.
    vertices_before_smoothing = np.asarray(original_mesh.vertices, dtype=np.float64).copy()
    smoothing_volume_before = (
        abs(float(original_mesh.volume)) if original_mesh.is_watertight else float("nan")
    )
    field_smoothing_applied = (
        settings.surface_method == "binary" and settings.smoothing_iterations > 0
    ) or (settings.surface_method == "sdf" and settings.sdf_sigma_mm > 0)
    if field_smoothing_applied and not guard_reason:
        quality_warnings.append(
            "Display-only field smoothing (Display smoothing) can remove small structures or alter boundaries; "
            "compare with the original segmentation and slices."
        )
    if settings.surface_method == "sdf":
        quality_warnings.append(
            "SDF zero-level extraction is display geometry only; it does not add anatomical "
            "information beyond the source mask or acquisition."
        )
        if settings.detail_protection and settings.sdf_sigma_mm > 0:
            quality_warnings.append(
                "The explicitly selected SDF sigma was honored; the binary-path detail guard "
                "does not adjust SDF sigma. Inspect small structures and source slices."
            )
    if (settings.surface_method == "sdf" or field_smoothing_applied or settings.taubin_iterations) and mesh.euler_number != original_mesh.euler_number:
        quality_warnings.append(
            "Surface topology changed or differs from the unsmoothed binary reference; small components, "
            "holes or connections may have changed. Inspect source slices."
        )

    smoothing_volume_after = (
        abs(float(mesh.volume)) if mesh.is_watertight else float("nan")
    )
    volume_scale = 1.0
    if (
        settings.preserve_volume and not settings.detail_protection
        and np.isfinite(smoothing_volume_before)
        and np.isfinite(smoothing_volume_after)
        and smoothing_volume_before > 1e-9
        and smoothing_volume_after > 1e-9
    ):
        volume_scale = float((smoothing_volume_before / smoothing_volume_after) ** (1.0 / 3.0))
        if np.isfinite(volume_scale) and 0.85 <= volume_scale <= 1.18:
            center = np.asarray(mesh.centroid, dtype=np.float64)
            mesh.vertices = (mesh.vertices - center) * volume_scale + center
        else:
            quality_warnings.append(
                "Surface smoothing changed enclosed volume beyond the safe global-scale "
                "correction range; no scale correction was applied."
            )
            volume_scale = 1.0
    # Per-vertex movement is useful context, not an anatomical accuracy measure.
    if settings.smoothing_iterations or settings.sdf_sigma_mm > 0 or settings.taubin_iterations:
        from scipy.spatial import cKDTree
        displacement = cKDTree(vertices_before_smoothing).query(
            np.asarray(mesh.vertices), k=1, workers=1)[0]
    else:
        displacement = np.zeros(len(mesh.vertices), dtype=np.float64)
    max_displacement_mm = float(np.max(displacement)) if displacement.size else 0.0
    p95_displacement_mm = float(np.percentile(displacement, 95)) if displacement.size else 0.0
    final_smoothing_volume = abs(float(mesh.volume)) if mesh.is_watertight else float("nan")
    volume_change_percent = (
        100.0 * (final_smoothing_volume - smoothing_volume_before) / smoothing_volume_before
        if np.isfinite(final_smoothing_volume) and np.isfinite(smoothing_volume_before)
        and smoothing_volume_before > 1e-9 else None
    )
    if p95_displacement_mm > 2.0:
        quality_warnings.append(
            f"5% of display vertices are more than approximately {p95_displacement_mm:.1f} mm from an original surface vertex; "
            "compare with the source mask before interpreting boundaries."
        )
    if volume_change_percent is not None and abs(volume_change_percent) > 2.0:
        quality_warnings.append(
            f"Display surface volume changed {volume_change_percent:+.1f}% after smoothing; "
            "measure the original mask instead of the display mesh."
        )
    if progress:
        progress(3, 5, f"Optimizing and validating {organ_name} mesh…")

    if settings.target_face_count is not None and len(mesh.faces) > settings.target_face_count:
        source_watertight = bool(mesh.is_watertight)
        source_winding_consistent = bool(mesh.is_winding_consistent)
        try:
            simplified = mesh.simplify_quadric_decimation(
                face_count=settings.target_face_count
            )
            if not simplified.is_empty:
                if settings.reject_topology_regression and source_watertight and not simplified.is_watertight:
                    raise RuntimeError(
                        "Decimation opened a previously watertight surface. "
                        "Disable decimation or choose a less aggressive target."
                    )
                if settings.reject_topology_regression and source_winding_consistent and not simplified.is_winding_consistent:
                    raise RuntimeError(
                        "Decimation produced inconsistent triangle winding. "
                        "Disable decimation or choose a less aggressive target."
                    )
                mesh = simplified
        except (ModuleNotFoundError, ImportError) as exc:
            raise RuntimeError(
                "This mask exceeds the configured polygon limit. Install "
                "fast-simplification to safely decimate the display mesh."
            ) from exc
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"Could not reduce {organ_name} below the configured face limit: {exc}"
            ) from exc
        if len(mesh.faces) > settings.target_face_count:
            raise RuntimeError(
                f"Mesh for {organ_name} still has {len(mesh.faces):,} faces, above the "
                f"configured limit of {settings.target_face_count:,}."
            )
    mesh.remove_unreferenced_vertices()
    try:
        repair.fix_normals(mesh, multibody=True)
    except (ValueError, RuntimeError, IndexError) as exc:
        quality_warnings.append(f"Final normal repair reported: {exc}")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.all(np.isfinite(vertices))
        or np.any(triangles < 0)
        or np.any(triangles >= len(vertices))
    ):
        raise ValueError("Mesh failed finite-vertex or triangle-index validation")
    if not np.all(np.isfinite(np.asarray(mesh.vertex_normals))):
        raise ValueError("Mesh contains non-finite vertex normals")
    if not mesh.is_watertight:
        quality_warnings.append(
            "The exported surface is not watertight; inspect mask boundaries and mesh repair."
        )
    if not mesh.is_winding_consistent:
        quality_warnings.append(
            "Mesh triangle winding is inconsistent; inspect normals before clinical use."
        )

    bounds_lps_vertices = vertices @ GLTF_Y_UP_TO_LPS.T
    bounds_lps = (
        tuple(float(value) for value in np.min(bounds_lps_vertices, axis=0)),
        tuple(float(value) for value in np.max(bounds_lps_vertices, axis=0)),
    )
    glb_payload = mesh.export(file_type="glb", include_normals=True)
    if not isinstance(glb_payload, (bytes, bytearray)) or not glb_payload:
        raise RuntimeError("Trimesh did not return a valid binary GLB payload")
    glb_bytes = bytes(glb_payload)

    metadata = {
        "schema": "medview.mesh.organ-mesh.v1",
        "glb_sha256": hashlib.sha256(glb_bytes).hexdigest(),
        "organ_id": str(organ_id),
        "name": organ_name,
        "coordinate_system_input": "LPS mm",
        "coordinate_system_glb": "glTF Y-up mm; +X=Left, +Y=Superior, +Z=Anterior",
        "lps_to_gltf_y_up": LPS_TO_GLTF_Y_UP.tolist(),
        "gltf_y_up_to_lps": GLTF_Y_UP_TO_LPS.tolist(),
        "source_affine_lps_mm": (
            np.block([
                [grid.direction_xyz @ np.diag(grid.spacing_xyz), np.asarray(grid.origin_xyz)[:, None]],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ]).tolist()
        ),
        "display_grid": {
            "shape_zyx": list(display_grid.shape_zyx),
            "spacing_xyz_mm": list(display_grid.spacing_xyz),
            "origin_lps_mm": list(display_grid.origin_xyz),
            "direction_xyz": display_grid.direction_xyz.tolist(),
        },
        "source_voxel_count": source_voxels,
        "mesh_vertex_count": len(mesh.vertices),
        "mesh_face_count": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "volume_mm3_before_smoothing": (
            float(smoothing_volume_before) if np.isfinite(smoothing_volume_before) else None
        ),
        "volume_mm3_after_smoothing": (
            float(smoothing_volume_after) if np.isfinite(smoothing_volume_after) else None
        ),
        "volume_correction_scale": float(volume_scale),
        "surface_method": settings.surface_method,
        "sdf_sigma_mm": float(settings.sdf_sigma_mm) if settings.surface_method == "sdf" else None,
        "sdf_grid_shape_zyx": list(sdf_field.grid.shape_zyx) if sdf_field is not None else None,
        "sdf_estimated_peak_bytes": int(sdf_field.estimated_peak_bytes) if sdf_field is not None else None,
        "smoothing_method": (
            ("physical signed-distance field + Taubin surface smoothing"
             if settings.taubin_iterations else "physical signed-distance field zero-level extraction")
            if settings.surface_method == "sdf" else
            ("gaussian scalar field + Taubin surface smoothing"
             if settings.smoothing_iterations and settings.taubin_iterations else
             "gaussian scalar field" if settings.smoothing_iterations else
             "Taubin surface smoothing" if settings.taubin_iterations else
             "binary surface extraction")
        ) + "; nearest original surface vertex displacement approximation",
        "taubin_iterations": int(settings.taubin_iterations),
        "smoothing_sigma_mm": float(sigma_mm),
        "requested_smoothing_sigma_mm": float(requested_sigma_mm),
        "detail_guard_fallback": bool(guard_reason),
        "detail_guard_component_count_checked": guard_components_checked,
        "component_qa_available": component_qa_available,
        "source_components_6_connected": source_component_count,
        "display_field_components_6_connected": display_field_component_count,
        "component_qa_backend": component_qa_backend,
        "smoothing_displacement_max_mm": max_displacement_mm,
        "smoothing_displacement_p95_mm": p95_displacement_mm,
        "smoothing_volume_change_percent": volume_change_percent,
        "bounds_lps_mm": [list(bounds_lps[0]), list(bounds_lps[1])],
        "source_mask_boundary_faces": boundary_faces,
        "options": asdict(settings),
        "warnings": quality_warnings,
        "input": provenance,
    }

    if progress:
        progress(4, 5, f"Caching {organ_name} GLB asset…")
    temp_glb = temp_json = None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        # Distinct tasks may build the same mesh in the same process.
        suffix = f".{os.getpid()}.{uuid.uuid4().hex}"
        temp_glb = glb_path.with_suffix(f"{suffix}.glb.tmp")
        temp_json = metadata_path.with_suffix(f"{suffix}.json.tmp")
        temp_glb.write_bytes(glb_bytes)
        temp_json.write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(temp_glb, glb_path)
        os.replace(temp_json, metadata_path)
    except OSError:
        # The mesh remains usable even if the user's cache directory is read-only.
        quality_warnings.append("Persistent GLB cache could not be written.")
        metadata["warnings"] = quality_warnings
    finally:
        for temporary in (temp_glb, temp_json):
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    if progress:
        progress(5, 5, f"{organ_name} GLB is ready.")
    return OrganMeshAsset(
        organ_id=str(organ_id),
        name=organ_name,
        glb_bytes=glb_bytes,
        cache_key=cache_key,
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
        source_voxel_count=source_voxels,
        watertight=bool(mesh.is_watertight),
        bounds_lps_mm=bounds_lps,
        source_grid=grid,
        metadata=metadata,
        cache_hit=False,
    )


def build_organ_glb_from_nifti(
    path: str | Path,
    *,
    organ_id: str | None = None,
    name: str | None = None,
    options: MeshBuildOptions | None = None,
    cache_dir: str | Path | None = None,
    progress=None,
) -> OrganMeshAsset:
    """Read one individual TotalSegmentator NIfTI and build its GLB surface."""
    data_zyx, grid, metadata = _load_nifti_lps(path)
    source = Path(path)
    return build_organ_glb(
        data_zyx,
        grid,
        organ_id=str(organ_id or source.stem.removesuffix(".nii")),
        name=str(name or source.name.removesuffix(".nii.gz").removesuffix(".nii")),
        options=options,
        cache_dir=cache_dir,
        input_metadata=metadata,
        progress=progress,
    )
