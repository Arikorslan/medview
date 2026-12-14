"""DICOM loading and pixel pipeline.

Responsibilities:
- Read DICOM files via pydicom
- Extract metadata for display
- Convert pixel data to an 8-bit display buffer using:
  Modality LUT (Rescale Slope/Intercept) -> VOI LUT (Window/Level) ->
  MONOCHROME1 inversion -> uint8 grayscale

The pipeline is intentionally pure-numpy so it can be unit-tested without Qt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pydicom
from pydicom.dataset import FileDataset


@dataclass(eq=False)
class DicomImage:
    """A single loaded DICOM instance (one image/frame for this MVP)."""

    path: Path
    dataset: FileDataset

    # Pixel / display
    rows: int
    cols: int
    bits_allocated: int
    bits_stored: int
    pixel_representation: int  # 0=unsigned, 1=signed
    samples_per_pixel: int
    photometric: str
    slope: float
    intercept: float
    window_center: float
    window_width: float
    pixel_spacing: tuple[float, float] | None  # (row_mm, col_mm)
    slice_location: Optional[float] = None
    instance_number: Optional[int] = None
    number_of_frames: int = 1

    # Derived (may be None when pixels are deferred)
    modality_pixels: Optional[np.ndarray] = field(repr=False, default=None)  # float32 HU/modality values
    min_value: float = 0.0
    max_value: float = 0.0
    pixels_loaded: bool = False

    # Convenience metadata
    patient_name: str = ""
    patient_id: str = ""
    modality: str = ""
    study_description: str = ""
    series_description: str = ""
    study_date: str = ""
    body_part_examined: str = ""
    series_uid: str = ""
    study_uid: str = ""
    sop_instance_uid: str = ""
    transfer_syntax: str = ""

    @property
    def display_name(self) -> str:
        parts = [self.series_description or self.modality or "Image"]
        if self.instance_number is not None:
            parts.append(f"#{self.instance_number}")
        return " ".join(parts)


def _safe_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return default
        # pydicom MultiValue: take first
        if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
            value = value[0]
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def _pixel_spacing(ds: FileDataset) -> tuple[float, float] | None:
    sp = getattr(ds, "PixelSpacing", None)
    if sp and len(sp) >= 2:
        try:
            return (float(sp[0]), float(sp[1]))
        except Exception:
            return None
    return None


def _slice_location(ds: FileDataset) -> Optional[float]:
    # Prefer ImagePositionPatient Z, then SliceLocation, then InstanceNumber
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp and len(ipp) >= 3:
        try:
            return float(ipp[2])
        except Exception:
            pass
    sl = getattr(ds, "SliceLocation", None)
    if sl is not None:
        try:
            return float(sl)
        except Exception:
            pass
    return None


def _extract_metadata(ds: FileDataset, path: Path) -> dict:
    rows = int(getattr(ds, "Rows", 0) or 0)
    cols = int(getattr(ds, "Columns", 0) or 0)
    bits_allocated = int(getattr(ds, "BitsAllocated", 16) or 16)
    bits_stored = int(getattr(ds, "BitsStored", bits_allocated) or bits_allocated)
    pixel_representation = int(getattr(ds, "PixelRepresentation", 0) or 0)
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip()
    slope = _safe_float(getattr(ds, "RescaleSlope", 1.0), 1.0)
    intercept = _safe_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)

    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    window_center = _safe_float(wc, 0.0) if wc is not None else None
    window_width = _safe_float(ww, 0.0) if ww is not None else None

    ts = ""
    try:
        ts = str(ds.file_meta.TransferSyntaxUID)
    except Exception:
        ts = ""

    return {
        "rows": rows,
        "cols": cols,
        "bits_allocated": bits_allocated,
        "bits_stored": bits_stored,
        "pixel_representation": pixel_representation,
        "samples_per_pixel": samples_per_pixel,
        "photometric": photometric,
        "slope": slope,
        "intercept": intercept,
        "window_center": window_center,
        "window_width": window_width,
        "pixel_spacing": _pixel_spacing(ds),
        "slice_location": _slice_location(ds),
        "instance_number": _safe_int(getattr(ds, "InstanceNumber", None)),
        "number_of_frames": int(getattr(ds, "NumberOfFrames", 1) or 1),
        "transfer_syntax": ts,
        "patient_name": str(getattr(ds, "PatientName", "") or ""),
        "patient_id": str(getattr(ds, "PatientID", "") or ""),
        "modality": str(getattr(ds, "Modality", "") or ""),
        "study_description": str(getattr(ds, "StudyDescription", "") or ""),
        "series_description": str(getattr(ds, "SeriesDescription", "") or ""),
        "study_date": str(getattr(ds, "StudyDate", "") or ""),
        "body_part_examined": str(getattr(ds, "BodyPartExamined", "") or ""),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "") or ""),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "") or ""),
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "") or ""),
    }


def _decode_pixels(ds: FileDataset, meta: dict) -> tuple[np.ndarray, float, float, float, float]:
    """Return (modality_pixels, min_v, max_v, window_center, window_width)."""
    rows = meta["rows"]
    cols = meta["cols"]
    if rows <= 0 or cols <= 0:
        raise ValueError("Invalid image dimensions")

    arr = ds.pixel_array
    samples_per_pixel = meta["samples_per_pixel"]
    slope = meta["slope"]
    intercept = meta["intercept"]
    window_center = meta["window_center"]
    window_width = meta["window_width"]
    number_of_frames = meta["number_of_frames"]

    # Handle multi-frame: take first frame for MVP display, but keep info
    if arr.ndim == 3 and samples_per_pixel == 1 and number_of_frames > 1:
        arr = arr[0]
    elif arr.ndim == 3 and samples_per_pixel > 1:
        # Color image (rows, cols, samples) - keep as-is
        pass

    # Convert to modality values (float32)
    if samples_per_pixel == 1:
        modality = arr.astype(np.float32) * float(slope) + float(intercept)
        min_v = float(np.min(modality))
        max_v = float(np.max(modality))
        if window_center is None or window_width is None or window_width <= 0:
            window_center = (min_v + max_v) / 2.0
            window_width = max(1.0, (max_v - min_v))
    else:
        modality = arr.astype(np.float32)
        min_v = float(np.min(modality))
        max_v = float(np.max(modality))
        if window_center is None:
            window_center = 127.5
        if window_width is None or window_width <= 0:
            window_width = 255.0

    return modality, min_v, max_v, float(window_center), float(window_width)


def load_dicom(path: str | Path, defer_pixels: bool = False) -> DicomImage:
    """Load a DICOM file.

    If defer_pixels=True, reads metadata and stops before pixel decode (fast).
    Pixel data can be loaded later with ensure_pixels_loaded().
    """
    path = Path(path)
    ds = pydicom.dcmread(str(path), force=True, stop_before_pixels=defer_pixels)

    meta = _extract_metadata(ds, path)
    rows = meta["rows"]
    cols = meta["cols"]
    if rows <= 0 or cols <= 0:
        # Some non-image DICOMs have no rows/cols
        if "PixelData" not in ds and not defer_pixels:
            raise ValueError(f"No PixelData found in: {path.name}")
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid image dimensions in: {path.name}")

    if not defer_pixels and "PixelData" not in ds:
        raise ValueError(f"No PixelData found in: {path.name}")

    modality = None
    min_v = 0.0
    max_v = 0.0
    pixels_loaded = False
    window_center = meta["window_center"]
    window_width = meta["window_width"]

    if not defer_pixels:
        modality, min_v, max_v, window_center, window_width = _decode_pixels(ds, meta)
        pixels_loaded = True
    else:
        # Reasonable defaults when pixel data not decoded
        if window_center is None:
            window_center = 0.0
        if window_width is None or window_width <= 0:
            window_width = 4096.0

    return DicomImage(
        path=path,
        dataset=ds,
        rows=rows,
        cols=cols,
        bits_allocated=meta["bits_allocated"],
        bits_stored=meta["bits_stored"],
        pixel_representation=meta["pixel_representation"],
        samples_per_pixel=meta["samples_per_pixel"],
        photometric=meta["photometric"],
        slope=meta["slope"],
        intercept=meta["intercept"],
        window_center=float(window_center),
        window_width=float(window_width),
        pixel_spacing=meta["pixel_spacing"],
        slice_location=meta["slice_location"],
        instance_number=meta["instance_number"],
        number_of_frames=meta["number_of_frames"],
        modality_pixels=modality,
        min_value=min_v,
        max_value=max_v,
        pixels_loaded=pixels_loaded,
        patient_name=meta["patient_name"],
        patient_id=meta["patient_id"],
        modality=meta["modality"],
        study_description=meta["study_description"],
        series_description=meta["series_description"],
        study_date=meta["study_date"],
        body_part_examined=meta["body_part_examined"],
        series_uid=meta["series_uid"],
        study_uid=meta["study_uid"],
        sop_instance_uid=meta["sop_instance_uid"],
        transfer_syntax=meta["transfer_syntax"],
    )


def ensure_pixels_loaded(image: DicomImage) -> DicomImage:
    """Load pixel data into a DicomImage if not already loaded. Mutates and returns it."""
    if image.pixels_loaded and image.modality_pixels is not None:
        return image

    ds = pydicom.dcmread(str(image.path), force=True)
    meta = _extract_metadata(ds, image.path)
    modality, min_v, max_v, window_center, window_width = _decode_pixels(ds, meta)

    image.dataset = ds
    image.modality_pixels = modality
    image.min_value = min_v
    image.max_value = max_v
    image.window_center = window_center
    image.window_width = window_width
    image.pixels_loaded = True
    # Update fields that may only be accurate after full read
    image.rows = meta["rows"]
    image.cols = meta["cols"]
    image.photometric = meta["photometric"]
    image.slope = meta["slope"]
    image.intercept = meta["intercept"]
    image.pixel_spacing = meta["pixel_spacing"] or image.pixel_spacing
    image.number_of_frames = meta["number_of_frames"]
    return image


def apply_window_level(
    image: DicomImage,
    window_center: float,
    window_width: float,
    invert: bool = False,
) -> np.ndarray:
    """Return an 8-bit display array (H,W) for grayscale or (H,W,3) for color.

    This applies VOI LUT (linear) and MONOCHROME1 inversion.
    """
    if image.modality_pixels is None:
        raise ValueError("Pixel data not loaded. Call ensure_pixels_loaded() first.")

    ww = max(1.0, float(window_width))
    wc = float(window_center)
    low = wc - ww / 2.0
    high = wc + ww / 2.0

    arr = image.modality_pixels

    if image.samples_per_pixel > 1:
        # Color/RGB: simple clip/scale
        out = np.clip(arr, low, high)
        out = (out - low) / (high - low) * 255.0
        out = out.astype(np.uint8)
        if invert:
            out = 255 - out
        # Ensure 3 channels
        if out.ndim == 2:
            out = np.stack([out, out, out], axis=-1)
        if out.shape[-1] == 4:
            out = out[..., :3]
        return np.ascontiguousarray(out)

    # Grayscale
    # Linear VOI LUT
    out = np.clip(arr, low, high)
    out = (out - low) / (high - low) * 255.0
    out = out.astype(np.uint8)

    # MONOCHROME1: lowest values should be displayed as white
    if image.photometric.upper() == "MONOCHROME1":
        out = 255 - out

    if invert:
        out = 255 - out

    return np.ascontiguousarray(out)


def numpy_to_qimage(arr: np.ndarray):
    """Convert a contiguous uint8 numpy array to a QImage.

    Returns a QImage. The caller must keep `arr` alive as long as the QImage
    uses its buffer (we also attach it to the QImage via ._ndarray).
    """
    from PySide6.QtGui import QImage

    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)

    if arr.ndim == 2:
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        h, w, _ = arr.shape
        qimg = QImage(arr.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    else:
        raise ValueError(f"Unsupported array shape for QImage: {arr.shape}")

    # Prevent Python from GC'ing the buffer while QImage references it.
    qimg._ndarray = arr  # type: ignore[attr-defined]
    return qimg


def format_dicom_date(value: str) -> str:
    v = (value or "").strip()
    if len(v) == 8 and v.isdigit():
        return f"{v[0:4]}-{v[4:6]}-{v[6:8]}"
    return v


def get_tag_value(ds: FileDataset, name: str, default: str = "") -> str:
    try:
        val = getattr(ds, name, default)
        if val is None:
            return default
        s = str(val).strip()
        return s if s else default
    except Exception:
        return default


def orientation_labels(ds) -> dict[str, str] | None:
    """Return basic orientation labels {left,right,top,bottom} from ImageOrientationPatient.

    This is a simplified mapping based on dominant cosine directions.
    Returns None if IOP is missing/invalid.
    """
    try:
        iop = getattr(ds, "ImageOrientationPatient", None)
        if not iop or len(iop) < 6:
            return None
        row = [float(iop[0]), float(iop[1]), float(iop[2])]
        col = [float(iop[3]), float(iop[4]), float(iop[5])]
    except Exception:
        return None

    def axis_label(v):
        # v is direction vector for increasing pixel index along this axis
        ax = max(range(3), key=lambda i: abs(v[i]))
        sign = 1 if v[ax] >= 0 else -1
        # DICOM patient coordinate system:
        # X increases toward patient's left (L)
        # Y increases toward patient's posterior (P)
        # Z increases toward patient's head (S)
        labels_pos = ['L', 'P', 'S']
        labels_neg = ['R', 'A', 'I']
        pos = labels_pos[ax] if sign > 0 else labels_neg[ax]
        neg = labels_neg[ax] if sign > 0 else labels_pos[ax]
        return pos, neg

    # row cosines = direction of increasing column index (screen right)
    right_label, left_label = axis_label(row)
    # col cosines = direction of increasing row index (screen down)
    bottom_label, top_label = axis_label(col)
    return {"left": left_label, "right": right_label, "top": top_label, "bottom": bottom_label}
