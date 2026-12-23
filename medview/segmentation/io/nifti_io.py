"""NIfTI labelmap/volume IO.

Uses SimpleITK when available, falls back to nibabel for reading/writing basic NIfTI.
Preserves spacing/origin/direction when metadata is provided.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

_LOGGER = logging.getLogger(__name__)


def _require_volume(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume (z,y,x), got shape {arr.shape}")
    return arr


def _itk_direction(rd, cd, sd) -> tuple[float, ...]:
    """ITK direction matrix (row-major) from volume axis direction vectors.

    ITK stores direction cosines row-major with the image-axis directions as
    **columns**: ``physical = origin + D @ (spacing * index)``. ``row_dir`` /
    ``col_dir`` / ``slice_dir`` are those columns (voxel x/y/z axes), so the
    flat row-major list is their transpose.
    """
    return (
        float(rd[0]), float(cd[0]), float(sd[0]),
        float(rd[1]), float(cd[1]), float(sd[1]),
        float(rd[2]), float(cd[2]), float(sd[2]),
    )


def _geometry_to_sitk(geometry: dict | None, shape_zyx: tuple[int, int, int]):
    spacing_zyx = (1.0, 1.0, 1.0)
    origin_xyz = (0.0, 0.0, 0.0)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    if geometry:
        sp = geometry.get("spacing_zyx_mm") or geometry.get("spacing_zyx") or spacing_zyx
        spacing_zyx = (float(sp[0]), float(sp[1]), float(sp[2]))
        org = geometry.get("origin_xyz_mm") or geometry.get("origin") or origin_xyz
        origin_xyz = (float(org[0]), float(org[1]), float(org[2]))
        rd = geometry.get("row_dir_xyz") or [1.0, 0.0, 0.0]
        cd = geometry.get("col_dir_xyz") or [0.0, 1.0, 0.0]
        sd = geometry.get("slice_dir_xyz") or [0.0, 0.0, 1.0]
        direction = _itk_direction(rd, cd, sd)
    spacing_xyz = (float(spacing_zyx[2]), float(spacing_zyx[1]), float(spacing_zyx[0]))
    return spacing_xyz, origin_xyz, direction


def save_nifti(path: str | Path, volume_zyx: np.ndarray, *, geometry: dict | None = None, metadata: dict | None = None) -> str:
    """Save a 3D volume/mask as NIfTI (.nii or .nii.gz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _require_volume(volume_zyx)

    # Prefer SimpleITK for correct spacing/origin/direction handling.
    try:
        import SimpleITK as sitk  # type: ignore
        img = sitk.GetImageFromArray(arr.astype(np.float32))
        spacing_xyz, origin_xyz, direction = _geometry_to_sitk(geometry, arr.shape)
        img.SetSpacing(spacing_xyz)
        img.SetOrigin(origin_xyz)
        img.SetDirection(direction)
        # Store compact metadata in NIfTI header comments where possible.
        if metadata:
            try:
                img.SetMetaData("medview_metadata_json", json.dumps(metadata))
            except Exception:
                _LOGGER.debug("Could not embed optional MedView NIfTI metadata.", exc_info=True)
        sitk.WriteImage(img, str(path))
        return str(path)
    except Exception:
        _LOGGER.debug("SimpleITK NIfTI write failed; trying nibabel.", exc_info=True)

    # Fallback: nibabel (affine approximation)
    try:
        import nibabel as nib  # type: ignore
        # NIfTI expects (x,y,z) data; our array is (z,y,x)
        data_xyz = np.transpose(arr, (2, 1, 0))
        affine = np.eye(4, dtype=np.float32)
        spacing_xyz, origin_xyz, direction = _geometry_to_sitk(geometry, arr.shape)
        # NIfTI/NiBabel affine coordinates are RAS+, while MedView's geometry
        # contract is LPS. Convert LPS physical coordinates to RAS for writing.
        lps_to_ras = np.diag((-1.0, -1.0, 1.0)).astype(np.float32)
        direction_matrix = np.asarray(direction, dtype=np.float32).reshape(3, 3)
        affine_lps = np.eye(4, dtype=np.float32)
        affine_lps[:3, 0] = direction_matrix[:, 0] * spacing_xyz[0]
        affine_lps[:3, 1] = direction_matrix[:, 1] * spacing_xyz[1]
        affine_lps[:3, 2] = direction_matrix[:, 2] * spacing_xyz[2]
        affine_lps[:3, 3] = np.asarray(origin_xyz, dtype=np.float32)
        affine[:3, :] = lps_to_ras @ affine_lps[:3, :]
        img = nib.Nifti1Image(data_xyz, affine)
        nib.save(img, str(path))
        # Sidecar metadata
        if metadata or geometry:
            sidecar = {"geometry": geometry, "metadata": metadata}
            Path(str(path) + ".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        return str(path)
    except Exception as e:
        raise RuntimeError(f"Cannot save NIfTI (install SimpleITK or nibabel): {e}") from e


def _attach_medview_sidecars(path: Path, meta: dict[str, Any]) -> None:
    """Attach optional MedView JSON sidecars without making them mandatory."""
    candidates = (Path(str(path) + ".summary.json"), Path(str(path) + ".json"))
    for sidecar in candidates:
        if not sidecar.is_file():
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                if "medview_export_summary" in payload and isinstance(payload.get("labels"), list):
                    meta["medview_summary"] = payload
                elif "geometry" in payload or "metadata" in payload:
                    meta["sidecar"] = payload
        except (OSError, TypeError, ValueError) as exc:
            _LOGGER.debug("Could not read optional NIfTI sidecar %s: %s", sidecar, exc)


def load_nifti(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load NIfTI as (volume_zyx, meta)."""
    path = Path(path)
    try:
        import SimpleITK as sitk  # type: ignore
        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # z,y,x
        spacing_xyz = tuple(float(x) for x in img.GetSpacing())
        origin_xyz = tuple(float(x) for x in img.GetOrigin())
        direction = tuple(float(x) for x in img.GetDirection())
        meta = {
            "format": "nifti",
            "path": str(path),
            "spacing_xyz": list(spacing_xyz),
            "origin_xyz": list(origin_xyz),
            "direction": list(direction),
            "direction_xyz": np.asarray(direction, dtype=np.float64).reshape(3, 3).tolist(),
            "spacing_zyx_mm": [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]],
            "origin_xyz_mm": list(origin_xyz),
            "coordinate_system": "LPS",
            "physical_coordinate_system": "LPS",
        }
        # Recover embedded metadata and MedView export summary sidecar so label
        # names/colors can be restored when a multi-label mask is re-imported.
        try:
            md = img.GetMetaData("medview_metadata_json")
            if md:
                meta["medview_metadata"] = json.loads(md)
        except (RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Could not read optional MedView NIfTI metadata: %s", exc)
        _attach_medview_sidecars(path, meta)
        return arr, meta
    except Exception:
        _LOGGER.debug("SimpleITK NIfTI read failed; trying nibabel.", exc_info=True)

    try:
        import nibabel as nib  # type: ignore
        img = nib.load(str(path))
        data = np.asarray(img.get_fdata()).astype(np.float32)
        # (x,y,z) -> (z,y,x)
        if data.ndim == 3:
            arr = np.transpose(data, (2, 1, 0))
        else:
            arr = data
        affine_ras = np.asarray(img.affine, dtype=np.float64)
        try:
            spatial_unit = img.header.get_xyzt_units()[0]
        except (AttributeError, IndexError, TypeError, ValueError):
            spatial_unit = None
        unit_scale = {
            "meter": 1000.0,
            "mm": 1.0,
            "micron": 0.001,
        }.get(str(spatial_unit).lower(), 1.0)
        affine_ras_mm = affine_ras.copy()
        affine_ras_mm[:3, :] *= unit_scale
        lps_to_ras = np.diag((-1.0, -1.0, 1.0))
        affine_lps = affine_ras_mm.copy()
        affine_lps[:3, :] = lps_to_ras @ affine_ras_mm[:3, :]
        columns_lps = affine_lps[:3, :3]
        spacing_xyz = np.sqrt((columns_lps ** 2).sum(axis=0))
        if np.any(spacing_xyz <= 0.0) or not np.all(np.isfinite(spacing_xyz)):
            raise ValueError("NIfTI affine contains invalid spatial spacing")
        direction_xyz = columns_lps / spacing_xyz[np.newaxis, :]
        origin_xyz = affine_lps[:3, 3]
        meta = {
            "format": "nifti",
            "path": str(path),
            "spacing_xyz": [float(x) for x in spacing_xyz],
            "origin_xyz": [float(x) for x in origin_xyz],
            "origin_xyz_mm": [float(x) for x in origin_xyz],
            "direction_xyz": direction_xyz.tolist(),
            "direction": direction_xyz.reshape(-1).tolist(),
            "affine": affine_ras.tolist(),
            "affine_ras": affine_ras_mm.tolist(),
            "affine_lps": affine_lps.tolist(),
            "coordinate_system": "LPS",
            "physical_coordinate_system": "LPS",
            "spatial_unit_scale_to_mm": 1.0,
            "nifti_spatial_unit": str(spatial_unit or "unknown"),
            "spacing_zyx_mm": [float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])],
        }
        _attach_medview_sidecars(path, meta)
        return arr.astype(np.float32), meta
    except Exception as e:
        raise RuntimeError(f"Cannot load NIfTI (install SimpleITK or nibabel): {e}") from e


def export_labelmap_nifti(path: str | Path, labels_zyx: np.ndarray, *, geometry: dict | None = None, metadata: dict | None = None) -> str:
    return save_nifti(path, np.asarray(labels_zyx).astype(np.uint16), geometry=geometry, metadata=metadata)


def import_labelmap_nifti(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    arr, meta = load_nifti(path)
    return arr.astype(np.int16), meta
