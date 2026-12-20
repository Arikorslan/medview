"""NRRD segmentation IO.

Uses SimpleITK for NRRD read/write (widely available in medical imaging setups).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import numpy as np


def save_nrrd(path: str | Path, volume_zyx: np.ndarray, *, geometry: dict | None = None, metadata: dict | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(volume_zyx)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume (z,y,x), got shape {arr.shape}")
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Cannot save NRRD: SimpleITK is required ({e})") from e

    img = sitk.GetImageFromArray(arr.astype(np.float32))
    if geometry:
        sp = geometry.get("spacing_zyx_mm") or geometry.get("spacing_zyx") or [1.0, 1.0, 1.0]
        org = geometry.get("origin_xyz_mm") or geometry.get("origin") or [0.0, 0.0, 0.0]
        rd = geometry.get("row_dir_xyz") or [1.0, 0.0, 0.0]
        cd = geometry.get("col_dir_xyz") or [0.0, 1.0, 0.0]
        sd = geometry.get("slice_dir_xyz") or [0.0, 0.0, 1.0]
        img.SetSpacing((float(sp[2]), float(sp[1]), float(sp[0])))
        img.SetOrigin((float(org[0]), float(org[1]), float(org[2])))
        # ITK direction matrix: columns are the physical directions of the
        # image axes (x=row_dir, y=col_dir, z=slice_dir) — the transpose of
        # the (row_dir, col_dir, slice_dir) triple.
        img.SetDirection((
            float(rd[0]), float(cd[0]), float(sd[0]),
            float(rd[1]), float(cd[1]), float(sd[1]),
            float(rd[2]), float(cd[2]), float(sd[2]),
        ))
    if metadata:
        try:
            img.SetMetaData("medview_metadata_json", json.dumps(metadata))
        except Exception:
            pass
    sitk.WriteImage(img, str(path))
    return str(path)


def load_nrrd(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    path = Path(path)
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Cannot load NRRD: SimpleITK is required ({e})") from e
    # Specify the reader explicitly so valid NRRD data still loads when an
    # upload has been given a misleading suffix (for example .nrrd.png).
    img = sitk.ReadImage(str(path), imageIO="NrrdImageIO")
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    spacing_xyz = tuple(float(x) for x in img.GetSpacing())
    origin_xyz = tuple(float(x) for x in img.GetOrigin())
    direction = tuple(float(x) for x in img.GetDirection())
    meta = {
        "format": "nrrd",
        "path": str(path),
        "spacing_xyz": list(spacing_xyz),
        "origin_xyz": list(origin_xyz),
        "direction": list(direction),
        "spacing_zyx_mm": [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]],
        "origin_xyz_mm": list(origin_xyz),
    }
    try:
        md = img.GetMetaData("medview_metadata_json")
        if md:
            meta["medview_metadata"] = json.loads(md)
    except Exception:
        pass
    return arr, meta
