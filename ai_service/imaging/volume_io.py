"""Volume I/O for AI service.

Prefers NIfTI via SimpleITK (good geometry support). Falls back to NPZ.
All arrays are in (z, y, x) order.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import numpy as np


def save_volume_npz(path: str | Path, volume_zyx: np.ndarray, metadata: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(metadata or {}, ensure_ascii=False)
    # Store metadata as a plain unicode array (no pickle required).
    np.savez_compressed(str(path), volume=np.asarray(volume_zyx), metadata=np.array(meta))
    return path


def load_volume_npz(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    path = Path(path)
    # Pickle-free loading only. Legacy object-array NPZ metadata is unsafe to unpickle.
    try:
        data_ctx = np.load(str(path), allow_pickle=False)
    except ValueError as e:
        raise ValueError(
            "NPZ volume uses legacy pickle/object arrays and cannot be loaded safely. "
            "Re-export the volume with the current MedView/AI service version."
        ) from e
    with data_ctx as data:
        volume = np.asarray(data["volume"])
        meta = {}
        if "metadata" in data:
            try:
                meta_raw = data["metadata"]
                # 0-d numpy string/bytes scalar
                if getattr(meta_raw, 'shape', None) == ():
                    meta_raw = meta_raw.item()
                elif hasattr(meta_raw, "tolist"):
                    meta_raw = meta_raw.tolist()
                if isinstance(meta_raw, list) and meta_raw:
                    meta_raw = meta_raw[0]
                if isinstance(meta_raw, bytes):
                    meta_raw = meta_raw.decode("utf-8", errors="replace")
                if isinstance(meta_raw, str):
                    meta = json.loads(meta_raw)
                elif isinstance(meta_raw, dict):
                    meta = meta_raw
            except Exception:
                meta = {}
    return volume, meta


def save_volume_nifti(path: str | Path, volume_zyx: np.ndarray, spacing_zyx_mm: list[float] | tuple[float, ...],
                      origin_xyz_mm: list[float] | tuple[float, ...] | None = None,
                      direction: list[float] | None = None) -> Path:
    """Save (z,y,x) volume as NIfTI using SimpleITK if available.

    SimpleITK expects array in (z,y,x) for GetImageFromArray and spacing in (x,y,z).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as e:
        # fallback
        return save_volume_npz(path.with_suffix(".npz"), volume_zyx, {
            "spacing_zyx_mm": list(spacing_zyx_mm),
            "origin_xyz_mm": list(origin_xyz_mm or [0, 0, 0]),
            "direction": direction,
            "format_fallback": "npz",
            "nifti_error": str(e),
        })

    arr = np.asarray(volume_zyx)
    img = sitk.GetImageFromArray(arr)  # z,y,x
    sz, sy, sx = [float(v) for v in spacing_zyx_mm]
    img.SetSpacing((sx, sy, sz))
    if origin_xyz_mm is not None:
        ox, oy, oz = [float(v) for v in origin_xyz_mm]
        img.SetOrigin((ox, oy, oz))
    if direction is not None and len(direction) == 9:
        img.SetDirection([float(v) for v in direction])
    sitk.WriteImage(img, str(path))
    return path


def load_volume(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load volume from NIfTI/NPZ/NRRD (best effort). Returns (z,y,x), metadata."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return load_volume_npz(path)
    if suffix == ".npy":
        # The jobs API explicitly allows NPY inputs. Load them without pickle
        # support and reject mislabeled NPZ/object files rather than attempting
        # to interpret arbitrary Python objects as image data.
        try:
            loaded = np.load(str(path), allow_pickle=False)
        except Exception as e:
            raise ValueError(f"Unable to load NPY volume safely: {e}") from e
        if not isinstance(loaded, np.ndarray):
            try:
                loaded.close()
            except Exception:
                pass
            raise ValueError("Expected a single NPY array, not an NPZ archive")
        return loaded, {"format": "npy", "shape_zyx": list(loaded.shape)}

    # Try SimpleITK
    try:
        import SimpleITK as sitk  # type: ignore
        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img)  # z,y,x
        spacing_xyz = img.GetSpacing()
        origin_xyz = img.GetOrigin()
        direction = img.GetDirection()
        size_xyz = img.GetSize()
        meta = {
            "spacing_xyz_mm": list(spacing_xyz),
            "spacing_zyx_mm": [float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0])],
            "origin_xyz_mm": list(origin_xyz),
            "direction": list(direction),
            "size_xyz": list(size_xyz),
            "shape_zyx": list(arr.shape),
            "format": suffix.lstrip('.'),
        }
        return np.asarray(arr), meta
    except Exception:
        pass

    # Try nibabel
    try:
        import nibabel as nib  # type: ignore
        img = nib.load(str(path))
        arr = np.asarray(img.get_fdata())
        # nibabel gives (x,y,z,...) usually; convert to z,y,x if 3D
        if arr.ndim == 3:
            arr = np.transpose(arr, (2, 1, 0))
        meta = {"format": "nifti", "shape_zyx": list(arr.shape)}
        return arr, meta
    except Exception as e:
        raise RuntimeError(f"Unable to load volume '{path}': {e}") from e


def save_mask(path: str | Path, mask_zyx: np.ndarray, metadata: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return save_volume_npz(path, np.asarray(mask_zyx), metadata)
    # Prefer nifti
    if path.suffix.lower() in {".nii", ".gz"} or str(path).endswith(".nii.gz"):
        spacing = (metadata or {}).get("spacing_zyx_mm", [1.0, 1.0, 1.0])
        origin = (metadata or {}).get("origin_xyz_mm", [0.0, 0.0, 0.0])
        direction = (metadata or {}).get("direction")
        try:
            return save_volume_nifti(path, np.asarray(mask_zyx).astype(np.uint8), spacing_zyx_mm=spacing, origin_xyz_mm=origin, direction=direction)
        except Exception:
            return save_volume_npz(path.with_suffix(".npz"), np.asarray(mask_zyx).astype(np.uint8), metadata)
    # default npz
    return save_volume_npz(path.with_suffix(".npz"), np.asarray(mask_zyx), metadata)
