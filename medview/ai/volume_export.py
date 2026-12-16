"""Export current DICOM volume for the local AI service.

Writes a volume file (NPZ; NIfTI if SimpleITK available) plus a JSON geometry manifest.
The AI service reads the volume path and validates against the manifest.

Privacy: the manifest is written into a temporary directory that is handed to
the (local) AI service, so it must not contain direct patient identifiers. The
patient ID is never included; DICOM UIDs (study/series/SOP/Frame of Reference)
are replaced by truncated SHA-256 fingerprints so jobs and results can still be
correlated without exposing identifiers that could be resolved back to a
patient. The voxel data itself is required for inference and stays on the
local machine (the service binds 127.0.0.1 by default).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json
import numpy as np


def _safe_list3(v, default=(0.0, 0.0, 0.0)):
    try:
        return [float(v[0]), float(v[1]), float(v[2])]
    except Exception:
        return [float(default[0]), float(default[1]), float(default[2])]


def _fingerprint(value: Any, length: int = 16) -> str:
    """Non-reversible pseudonym for a DICOM identifier (empty stays empty)."""
    s = str(value or "").strip()
    if not s:
        return ""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:length]


def itk_direction_cosines(row_dir, col_dir, slice_dir) -> list[float]:
    """ITK/NIfTI direction matrix (row-major) from volume axis directions.

    ITK direction cosines are stored row-major where the **columns** are the
    physical directions of the image axes: ``physical = origin + D @ (spacing * index)``.
    ``row_dir`` / ``col_dir`` / ``slice_dir`` are the physical unit vectors of
    the voxel x (column), y (row) and z (slice) axes, i.e. the columns of D.
    A row-major flat list of those three vectors would be D^T — for oblique
    acquisitions that silently transposes the orientation, so this helper
    returns the transpose explicitly.
    """
    rd = _safe_list3(row_dir, (1.0, 0.0, 0.0))
    cd = _safe_list3(col_dir, (0.0, 1.0, 0.0))
    sd = _safe_list3(slice_dir, (0.0, 0.0, 1.0))
    # D = [[rd_x, cd_x, sd_x], [rd_y, cd_y, sd_y], [rd_z, cd_z, sd_z]]
    return [
        float(rd[0]), float(cd[0]), float(sd[0]),
        float(rd[1]), float(cd[1]), float(sd[1]),
        float(rd[2]), float(cd[2]), float(sd[2]),
    ]


def build_geometry_manifest(images: list, volume_zyx: np.ndarray, geometry=None) -> dict[str, Any]:
    """Build a PHI-free geometry manifest from loaded DICOM images / VolumeGeometry.

    Identifiers are fingerprinted, not copied: the manifest is used for the AI
    hand-off and written next to exports, and must not carry patient identity.
    """
    shape = [int(x) for x in volume_zyx.shape]
    spacing_zyx = [1.0, 1.0, 1.0]
    origin_xyz = [0.0, 0.0, 0.0]
    row_dir = [1.0, 0.0, 0.0]
    col_dir = [0.0, 1.0, 0.0]
    slice_dir = [0.0, 0.0, 1.0]
    orientation_label = ""
    frame_of_reference_uid = ""
    series_uid = ""
    study_uid = ""
    modality = ""
    sop_uids: list[str] = []
    rescale_slope = None
    rescale_intercept = None

    if geometry is not None:
        try:
            spacing_zyx = [float(geometry.spacing_slice), float(geometry.spacing_row), float(geometry.spacing_col)]
        except Exception:
            pass
        try:
            origin_xyz = _safe_list3(getattr(geometry, "origin", origin_xyz))
        except Exception:
            pass
        try:
            row_dir = _safe_list3(getattr(geometry, "row_dir", row_dir))
        except Exception:
            pass
        try:
            col_dir = _safe_list3(getattr(geometry, "col_dir", col_dir))
        except Exception:
            pass
        try:
            slice_dir = _safe_list3(getattr(geometry, "slice_dir", slice_dir))
        except Exception:
            pass
        try:
            orientation_label = str(getattr(geometry, "orientation_label", "") or "")
        except Exception:
            pass

    if images:
        first = images[0]
        modality = str(getattr(first, "modality", "") or "")
        study_uid = str(getattr(first, "study_uid", "") or "")
        series_uid = str(getattr(first, "series_uid", "") or "")
        try:
            rescale_slope = float(getattr(first, "slope", 1.0))
            rescale_intercept = float(getattr(first, "intercept", 0.0))
        except Exception:
            pass
        try:
            frame_of_reference_uid = str(getattr(getattr(first, "dataset", None), "FrameOfReferenceUID", "") or "")
        except Exception:
            pass
        for im in images:
            try:
                uid = str(getattr(im, "sop_instance_uid", "") or "")
                if uid:
                    sop_uids.append(uid)
            except Exception:
                pass

    return {
        "space": "LPS",
        "shape_zyx": shape,
        "spacing_zyx_mm": spacing_zyx,
        "origin_xyz_mm": origin_xyz,
        "row_dir_xyz": row_dir,
        "col_dir_xyz": col_dir,
        "slice_dir_xyz": slice_dir,
        # Axis direction vectors as rows: [row_dir, col_dir, slice_dir].
        # Note: this is NOT the ITK/NIfTI direction layout — ITK stores the
        # transpose (axis directions as columns). Use itk_direction_cosines()
        # when building a SimpleITK / NIfTI direction matrix.
        # Used to validate imported mask orientation against this volume.
        "direction_cosines": (
            list(row_dir) + list(col_dir) + list(slice_dir)
        ),
        "orientation_label": orientation_label,
        # Identifiers are fingerprinted (pseudonymous), never stored verbatim.
        "source_study_fingerprint": _fingerprint(study_uid),
        "source_series_fingerprint": _fingerprint(series_uid),
        "source_frame_of_reference_fingerprint": _fingerprint(frame_of_reference_uid),
        "source_sop_fingerprints": [_fingerprint(u) for u in sop_uids],
        "source_image_count": int(len(sop_uids)),
        "rescale_slope": rescale_slope,
        "rescale_intercept": rescale_intercept,
        "modality": modality,
        "identifiers_stripped": True,
    }


def export_volume_for_ai(volume_zyx: np.ndarray, images: list, geometry, out_dir: str | Path) -> dict[str, Any]:
    """Export volume + manifest for AI service.

    Returns dict with input_path and geometry manifest.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = build_geometry_manifest(images, volume_zyx, geometry)
    vol = np.asarray(volume_zyx)

    # Prefer NIfTI when SimpleITK is available; otherwise NPZ.
    input_path = out / "input_volume.npz"
    used_format = "npz"
    try:
        import SimpleITK as sitk  # type: ignore
        img = sitk.GetImageFromArray(vol)  # z,y,x
        sz, sy, sx = manifest["spacing_zyx_mm"]
        img.SetSpacing((float(sx), float(sy), float(sz)))
        ox, oy, oz = manifest["origin_xyz_mm"]
        img.SetOrigin((float(ox), float(oy), float(oz)))
        # ITK direction matrix: columns are the physical directions of the
        # image axes (x=col/row_dir, y=row/col_dir, z=slice/slice_dir).
        # See itk_direction_cosines() for why this is the transpose of the
        # (row_dir, col_dir, slice_dir) triple.
        img.SetDirection(itk_direction_cosines(
            manifest["row_dir_xyz"], manifest["col_dir_xyz"], manifest["slice_dir_xyz"]
        ))
        nifti_path = out / "input_volume.nii.gz"
        sitk.WriteImage(img, str(nifti_path))
        input_path = nifti_path
        used_format = "nifti"
    except Exception:
        np.savez_compressed(str(input_path), volume=vol, metadata=json.dumps(manifest))

    manifest_path = out / "geometry_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "input_path": str(input_path),
        "manifest_path": str(manifest_path),
        "geometry": manifest,
        "format": used_format,
    }
