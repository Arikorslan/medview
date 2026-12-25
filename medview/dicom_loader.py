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

import math
import threading
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pydicom
from pydicom.dataset import FileDataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, UID


@dataclass(eq=False)
class DicomImage:
    """A single displayable DICOM image.

    For ordinary single-frame instances this maps 1:1 to a file. For multi-frame
    instances (the usual layout for PET and nuclear-medicine / SPECT files, and
    for enhanced multi-frame CT/MR) one DicomImage is created per frame; all
    frames share the same source file and dataset, and `frame_index` selects
    which frame this image represents.
    """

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
    # 0-based index of the frame within the source file (0 for single-frame files)
    frame_index: int = 0
    # Per-frame overrides from functional groups (slice_location, slope, ...)
    frame_meta: dict = field(default_factory=dict)
    # Units of the stored/modality values, e.g. "BQML", "CNTS" (0054,1001)
    units: str = ""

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
    voi_lut_function: str = "LINEAR"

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


def _valid_pixel_spacing(value: Any) -> tuple[float, float] | None:
    """Return (row, col) spacing, or ``None`` when it is not physically usable.

    Real-world files routinely carry ``PixelSpacing = 0\\0`` (several
    anonymisers zero it out), a single zero column, or ``NaN``/``inf`` after a
    lossy rewrite.  Any of those values would silently rescale every
    millimetre measurement, so an unusable spacing is reported as *unknown*
    (``None``) instead of being coerced into a number.  Callers already treat
    ``None`` as "no mm available" and fall back to pixel units.
    """
    if value is None:
        return None
    try:
        if len(value) < 2:  # type: ignore[arg-type]
            return None
        row = float(value[0])  # type: ignore[index]
        col = float(value[1])  # type: ignore[index]
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(row) and math.isfinite(col)):
        return None
    if row <= 0.0 or col <= 0.0:
        return None
    return row, col


def _pixel_spacing(ds: FileDataset) -> tuple[float, float] | None:
    sp = getattr(ds, "PixelSpacing", None)
    if sp and len(sp) >= 2:
        validated = _valid_pixel_spacing(sp)
        if validated is not None:
            return validated
        # An unusable top-level value must not stop us looking in the shared
        # functional group, where Enhanced objects carry the real spacing.
    # Enhanced multi-frame objects carry Pixel Spacing in the shared functional group.
    try:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared:
            measures = getattr(shared[0], "PixelMeasuresSequence", None)
            if measures:
                sp = getattr(measures[0], "PixelSpacing", None)
                if sp and len(sp) >= 2:
                    return _valid_pixel_spacing(sp)
    except Exception:
        pass
    return None


def _shared_functional_group_item(ds, sequence_name: str, item_index: int = 0):
    """Return the first item of a shared functional-group sequence if present."""
    try:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if not shared:
            return None
        sequence = getattr(shared[0], sequence_name, None)
        if sequence and len(sequence) > item_index:
            return sequence[item_index]
    except Exception:
        pass
    return None


def _image_orientation(ds) -> tuple[float, ...] | None:
    """Read IOP from Enhanced shared groups before the classic top-level tag."""
    plane = _shared_functional_group_item(ds, "PlaneOrientationSequence")
    iop = getattr(plane, "ImageOrientationPatient", None) if plane is not None else None
    if iop is None:
        iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return None
    try:
        values = tuple(float(value) for value in iop[:6])
        vector = np.asarray(values, dtype=np.float64)
        if (not np.all(np.isfinite(vector))
                or np.linalg.norm(vector[:3]) <= 1e-8
                or np.linalg.norm(vector[3:6]) <= 1e-8
                or np.linalg.norm(np.cross(vector[:3], vector[3:6])) <= 1e-8):
            return None
        return values
    except Exception:
        return None


def _shared_pixel_value_transformation(ds) -> tuple[float, float] | None:
    """Read the Enhanced shared PixelValueTransformationSequence, if any."""
    item = _shared_functional_group_item(ds, "PixelValueTransformationSequence")
    if item is None:
        return None
    slope = getattr(item, "RescaleSlope", None)
    intercept = getattr(item, "RescaleIntercept", None)
    if slope is None and intercept is None:
        return None
    return (_safe_float(slope, 1.0), _safe_float(intercept, 0.0))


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


def _units(ds) -> str:
    """Return the value units code, e.g. BQML / CNTS / GML (0054,1001)."""
    try:
        v = getattr(ds, "Units", None)
        if v:
            return str(v).strip().upper()
    except Exception:
        pass
    return ""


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

    meta = {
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
        "voi_lut_function": str(getattr(ds, "VOILUTFunction", "LINEAR") or "LINEAR").strip().upper(),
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
        "units": _units(ds),
    }

    return meta


_PIXEL_DATA_KEYWORDS = ("PixelData", "FloatPixelData", "DoubleFloatPixelData")

# --- Pre-decode sanity limits ------------------------------------------------
# A DICOM file is just a header: nothing in the file has to match what the
# header declares, and pydicom allocates from the declaration. A 694-byte file
# declaring Rows=Columns=40000 made the decoder attempt a 3.2 GB read (measured:
# MemoryError). These limits reject that class of file *before* any buffer is
# allocated. They are deliberately far above real clinical data so no legitimate
# study is refused:
#   - largest real single frame: 4096x4096 digital mammography = 16.8 MP
#   - largest real total volume: enhanced CT/PET, ~1000 frames x 512^2 ~ 260 M
_MAX_PIXELS_PER_FRAME = 100_000_000
_MAX_TOTAL_VOXELS = 1_000_000_000
# Compressed syntaxes legitimately shrink payloads by 10-50x; anything claiming
# more than this ratio is not a plausible image of that size.
_MAX_DECOMPRESSED_RATIO = 1000


def _declared_size_error(ds, meta: dict, path: Path) -> str | None:
    """Return a rejection message when the declared image size is implausible.

    Checked against the header alone, so it also protects the metadata-only scan
    path (``defer_pixels=True``), where the pixel data is never read.
    """
    rows = int(meta.get("rows") or 0)
    cols = int(meta.get("cols") or 0)
    if rows <= 0 or cols <= 0:
        return None  # reported separately as invalid dimensions
    samples = max(1, int(meta.get("samples_per_pixel") or 1))
    frames = max(1, int(meta.get("number_of_frames") or 1))
    bits = max(1, int(meta.get("bits_allocated") or 16))

    pixels_per_frame = rows * cols * samples
    if pixels_per_frame > _MAX_PIXELS_PER_FRAME:
        return (
            f"declared frame size {cols}x{rows} ({pixels_per_frame:,} samples) "
            f"exceeds the supported maximum of {_MAX_PIXELS_PER_FRAME:,}"
        )
    total_voxels = pixels_per_frame * frames
    if total_voxels > _MAX_TOTAL_VOXELS:
        return (
            f"declared volume {frames} frame(s) x {cols}x{rows} "
            f"({total_voxels:,} voxels) exceeds the supported maximum of "
            f"{_MAX_TOTAL_VOXELS:,}"
        )

    # Reconcile the declaration with what is actually on disk. An uncompressed
    # payload cannot be larger than its file; a compressed one can, but only by
    # a bounded factor.
    declared_bytes = (total_voxels * bits + 7) // 8
    try:
        file_size = int(path.stat().st_size)
    except OSError:
        file_size = 0
    if file_size > 0:
        allowance = max(file_size * _MAX_DECOMPRESSED_RATIO, file_size + 1024 * 1024)
        if declared_bytes > allowance:
            declared_text = (
                f"{declared_bytes / 1e9:.1f} GB" if declared_bytes >= 1e9
                else f"{declared_bytes / 1e6:.1f} MB"
            )
            file_text = (
                f"{file_size / 1e9:.2f} GB" if file_size >= 1e9
                else f"{file_size / 1e3:.0f} kB"
            )
            return (
                f"header declares {declared_text} of pixel data "
                f"({frames} frame(s) x {cols}x{rows} x {bits} bit) but the file is "
                f"only {file_text}; refusing to allocate"
            )
    return None


def _pixel_data_present(ds) -> bool:
    """True if the in-memory dataset actually carries pixel data (not deferred)."""
    for kw in _PIXEL_DATA_KEYWORDS:
        try:
            if kw in ds:
                return True
        except Exception:
            continue
    return False


def _fallback_transfer_syntax_uids(ds) -> list[str]:
    """Guess candidate transfer syntaxes for files with no file meta header.

    Legacy (pre-DICOM-3-Part-10) files - common for old nuclear-medicine
    exports - have no File Meta Information group, so pydicom cannot tell the
    transfer syntax from the file header. The encoding flags pydicom inferred
    while force-reading the dataset give a good first guess.
    """
    candidates: list[str] = []
    is_implicit = bool(getattr(ds, "is_implicit_VR", True))
    is_little = bool(getattr(ds, "is_little_endian", True))
    if is_implicit:
        candidates.append(str(ImplicitVRLittleEndian))
    elif is_little:
        candidates.append(str(ExplicitVRLittleEndian))
    else:
        from pydicom.uid import ExplicitVRBigEndian
        candidates.append(str(ExplicitVRBigEndian))
    # Add the other common syntax as a last resort.
    for ts in (ExplicitVRLittleEndian, ImplicitVRLittleEndian):
        if str(ts) not in candidates:
            candidates.append(str(ts))
    return candidates


def _has_file_meta(ds) -> bool:
    try:
        fm = getattr(ds, "file_meta", None)
        return bool(fm) and ("TransferSyntaxUID" in fm)
    except Exception:
        return False


def _slice_frame(arr: np.ndarray, meta: dict, frame_index: int) -> np.ndarray:
    """Pick one frame out of a fully-decoded (stacked) multi-frame array."""
    arr = np.asarray(arr)
    n_frames = max(1, int(meta.get("number_of_frames") or 1))
    if n_frames > 1 and arr.ndim >= 3 and arr.shape[0] == n_frames:
        return arr[min(frame_index, n_frames - 1)]
    if arr.ndim == 4 and arr.shape[0] > 1:
        return arr[min(frame_index, arr.shape[0] - 1)]
    return arr


def _tolerant_decode_kwargs(meta: dict) -> list[dict]:
    """Extra ``pixel_array`` kwargs to try when the standard decode fails.

    Real-world ultrasound exports are often inconsistent about colour metadata:

    - ``PhotometricInterpretation`` = ``YBR_FULL_422`` without the required
      ``(0028,0006) PlanarConfiguration`` element (pydicom refuses to decode);
    - ``YBR_FULL_422`` in the header but the pixels are actually packed as
      3 bytes/pixel ``YBR_FULL`` (pydicom rejects the byte count as "a third
      larger than expected").

    Explicit overrides recover these frames. They are only ever attempted after
    the normal decode has raised, so well-formed files are unaffected.
    """
    photo = str(meta.get("photometric") or "").strip().upper()
    samples = int(meta.get("samples_per_pixel") or 1)
    if samples <= 1 and not photo.startswith("YBR"):
        return []

    attempts: list[dict] = []
    if photo.startswith("YBR"):
        # Missing (0028,0006): interlaced (planar config 0) is what US uses.
        attempts.append({"planar_configuration": 0})
    if photo != "YBR_FULL":
        # Mislabelled 4:2:2 / RGB stored as packed 3 bytes/pixel YBR.
        attempts.append({"photometric_interpretation": "YBR_FULL"})
    if photo != "RGB":
        # Last colour guess: treat the bytes as plain RGB.
        attempts.append({"photometric_interpretation": "RGB"})
    if photo == "YBR_FULL_422":
        attempts.append({"photometric_interpretation": "YBR_FULL", "planar_configuration": 0})
    return attempts


def _decode_image_bytes(data: bytes) -> Optional[np.ndarray]:
    """Decode a standalone encoded image (JPEG, PNG, ...) to a uint8 array.

    Tries Qt's image reader first (PySide6 is a hard dependency of MedView and
    ``QImage`` decodes without a ``QApplication``), then Pillow if installed.
    Returns ``(H, W)`` grayscale or ``(H, W, 3)`` RGB, or ``None``.
    """
    if not data:
        return None
    try:
        from PySide6.QtGui import QImage

        img = QImage.fromData(bytes(data))
        if not img.isNull():
            gray = bool(img.isGrayscale())
            fmt = QImage.Format.Format_Grayscale8 if gray else QImage.Format.Format_RGB888
            img = img.convertToFormat(fmt)
            w, h = img.width(), img.height()
            if w > 0 and h > 0:
                bpl = img.bytesPerLine()
                buf = np.frombuffer(img.constBits(), dtype=np.uint8)
                rows = buf[: bpl * h].reshape(h, bpl)
                if gray:
                    # Copy: the QImage buffer is released when `img` goes away.
                    return np.array(rows[:, :w], dtype=np.uint8, copy=True)
                return np.array(
                    rows[:, : w * 3].reshape(h, w, 3), dtype=np.uint8, copy=True
                )
    except Exception:
        pass
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(bytes(data))) as im:
            converted = im.convert("L" if im.mode in ("L", "1") else "RGB")
            return np.array(converted, dtype=np.uint8, copy=True)
    except Exception:
        pass
    return None


def _decode_encapsulated_frame_image(
    ds, meta: dict, frame_index: int, path: Optional[Path]
) -> Optional[np.ndarray]:
    """Last-resort decode for encapsulated (compressed) frames as images.

    When no pydicom codec plugin is installed (no pylibjpeg / GDCM), frames
    compressed as standalone images (e.g. JPEG Baseline ultrasound cine loops)
    can still be displayed by handing the raw frame bytes from the
    encapsulation to Qt's image reader (or Pillow). Only used after the normal
    pydicom decode attempts failed, and only for compressed transfer syntaxes.
    """
    ts = str(meta.get("transfer_syntax") or "")
    try:
        if not ts or not UID(ts).is_compressed:
            return None
    except Exception:
        return None

    buffer = None
    try:
        if _pixel_data_present(ds):
            buffer = ds.PixelData
        elif path is not None:
            fresh = pydicom.dcmread(str(path), force=True, specific_tags=["PixelData"])
            buffer = getattr(fresh, "PixelData", None)
    except Exception:
        buffer = None
    if not buffer:
        return None

    n_frames = max(1, int(meta.get("number_of_frames") or 1))
    frame_index = max(0, min(int(frame_index), n_frames - 1))
    try:
        from pydicom.encaps import get_frame

        frame_bytes = bytes(get_frame(buffer, frame_index, number_of_frames=n_frames))
    except Exception:
        return None
    return _decode_image_bytes(frame_bytes)


def _decode_frame_fallbacks(
    ds, meta: dict, frame_index: int, path: Optional[Path]
) -> Optional[np.ndarray]:
    """Best-effort retries for a frame the standard pydicom decode rejected."""
    try:
        from pydicom import pixels as _px
    except Exception:
        _px = None

    if _px is not None:
        for kwargs in _tolerant_decode_kwargs(meta):
            if _pixel_data_present(ds):
                try:
                    return _px.pixel_array(ds, index=frame_index, **kwargs)
                except Exception:
                    pass
            if path is not None:
                try:
                    return _px.pixel_array(str(path), index=frame_index, **kwargs)
                except Exception:
                    pass

    return _decode_encapsulated_frame_image(ds, meta, frame_index, path)


def _decode_one_frame(ds, meta: dict, frame_index: int, path: Optional[Path]) -> np.ndarray:
    """Decode a single frame, with tolerant fallbacks for odd real-world files."""
    try:
        return _decode_one_frame_strict(ds, meta, frame_index, path)
    except Exception as first_err:
        arr = _decode_frame_fallbacks(ds, meta, frame_index, path)
        if arr is not None:
            return arr
        raise first_err


def _decode_one_frame_strict(ds, meta: dict, frame_index: int, path: Optional[Path]) -> np.ndarray:
    """Decode a single frame, avoiding a full multi-frame decode when possible."""
    n_frames = max(1, int(meta.get("number_of_frames") or 1))
    frame_index = max(0, min(int(frame_index), n_frames - 1))

    # Preferred: pydicom's indexed-array API decodes exactly one frame.
    try:
        from pydicom import pixels as _px  # pydicom >= 2.4
    except Exception:  # pragma: no cover - very old pydicom
        _px = None

    # 1) In-memory dataset with pixel data present.
    if _pixel_data_present(ds):
        if _px is not None:
            try:
                return _px.pixel_array(ds, index=frame_index)
            except Exception:
                pass
        # Fall back to legacy full decode + slice.
        try:
            return _slice_frame(ds.pixel_array, meta, frame_index)
        except Exception:
            pass

    # 2) Decode from the file: for native transfer syntaxes pydicom reads only
    #    the headers plus the requested frame - no full pixel buffer in memory.
    if path is not None and _px is not None:
        last_err: Exception | None = None
        try:
            return _px.pixel_array(str(path), index=frame_index)
        except Exception as e:
            last_err = e
        # Files with no File Meta header: retry with guessed transfer syntaxes.
        if not _has_file_meta(ds):
            for ts_uid in _fallback_transfer_syntax_uids(ds):
                try:
                    return _px.pixel_array(str(path), index=frame_index, transfer_syntax_uid=ts_uid)
                except Exception:
                    continue
        # Last resort: full decode then pick the frame.
        try:
            d2 = pydicom.dcmread(str(path), force=True)
            return _slice_frame(d2.pixel_array, meta, frame_index)
        except Exception:
            pass
        if last_err is not None:
            raise last_err
    elif path is not None:
        # Legacy pydicom without the pixels sub-module.
        d2 = pydicom.dcmread(str(path), force=True)
        return _slice_frame(d2.pixel_array, meta, frame_index)

    # 3) Final attempt with the in-memory dataset (lets the caller see the error).
    if _px is not None:
        return _px.pixel_array(ds, index=frame_index)
    return _slice_frame(ds.pixel_array, meta, frame_index)


def _apply_palette_lut(arr: np.ndarray, ds) -> Optional[np.ndarray]:
    """Convert palette-colour indices to RGB using the embedded colour LUT."""
    if arr.ndim != 2:
        return None
    try:
        from pydicom import pixels as _px
        rgb = _px.apply_color_lut(arr, ds)
        if rgb is None:
            return None
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            return None
        if rgb.dtype.itemsize > 1:
            # pydicom returns uint16 in 0..65535; scale to 0..255 for display.
            rgb = rgb.astype(np.float32) * (255.0 / 65535.0)
        return rgb.astype(np.float32)
    except Exception:
        return None


def _apply_modality_transform(arr: np.ndarray, ds, slope: float, intercept: float) -> np.ndarray:
    """Apply a DICOM Modality LUT or Rescale Slope/Intercept (never both)."""
    if getattr(ds, "ModalityLUTSequence", None):
        try:
            from pydicom.pixels import apply_modality_lut
        except Exception as exc:
            raise RuntimeError("pydicom Modality LUT support is unavailable") from exc
        try:
            return np.asarray(apply_modality_lut(arr, ds), dtype=np.float32)
        except Exception as exc:
            raise ValueError(f"Unable to apply DICOM Modality LUT: {exc}") from exc
    return np.asarray(arr, dtype=np.float32) * float(slope) + float(intercept)


def _decode_pixels(
    ds: FileDataset,
    meta: dict,
    frame_index: int = 0,
    path: Optional[Path] = None,
) -> tuple[np.ndarray, float, float, float, float]:
    """Return (modality_pixels, min_v, max_v, window_center, window_width) for one frame."""
    rows = meta["rows"]
    cols = meta["cols"]
    if rows <= 0 or cols <= 0:
        raise ValueError("Invalid image dimensions")

    samples_per_pixel = meta["samples_per_pixel"]
    slope = meta["slope"]
    intercept = meta["intercept"]
    window_center = meta["window_center"]
    window_width = meta["window_width"]

    arr = _decode_one_frame(ds, meta, frame_index, path)
    photometric_upper = str(meta.get("photometric") or "").upper()

    # Palette colour (common in nuclear medicine): indices -> RGB through the LUT.
    if photometric_upper == "PALETTE COLOR" and arr.ndim == 2:
        rgb = _apply_palette_lut(arr, ds)
        if rgb is not None:
            modality = rgb
            min_v = float(np.min(modality))
            max_v = float(np.max(modality))
            if window_center is None:
                window_center = 127.5
            if window_width is None or window_width <= 0:
                window_width = 255.0
            return modality, min_v, max_v, float(window_center), float(window_width)

    # Convert to modality values (float32)
    if samples_per_pixel == 1 and arr.ndim == 2:
        modality = _apply_modality_transform(arr, ds, slope, intercept)
        min_v = float(np.min(modality))
        max_v = float(np.max(modality))
        if window_center is None or window_width is None or window_width <= 0:
            window_center = (min_v + max_v) / 2.0
            window_width = max(1.0, (max_v - min_v))
    else:
        # Color image (rows, cols, samples)
        modality = arr.astype(np.float32)
        min_v = float(np.min(modality))
        max_v = float(np.max(modality))
        if window_center is None:
            window_center = 127.5
        if window_width is None or window_width <= 0:
            window_width = 255.0

    return modality, min_v, max_v, float(window_center), float(window_width)


def _per_frame_metadata(ds, n_frames: int) -> list[dict]:
    """Extract per-frame overrides (position, scaling) from functional groups.

    Enhanced multi-frame objects (enhanced PET, enhanced MR, some NM) store
    slice position and rescale values per frame in
    PerFrameFunctionalGroupsSequence rather than at dataset level.
    """
    per_frame: list[dict] = [{} for _ in range(max(1, n_frames))]
    try:
        groups = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    except Exception:
        groups = None
    if not groups:
        return per_frame
    for i in range(min(n_frames, len(groups))):
        g = groups[i]
        entry: dict = {}
        try:
            content = getattr(g, "FrameContentSequence", None)
            if content:
                frame_content = content[0]
                for source_name, target_name in (
                    ("TemporalPositionIndex", "temporal_position_index"),
                    ("FrameAcquisitionNumber", "acquisition_number"),
                    ("FrameReferenceDateTime", "frame_reference_datetime"),
                ):
                    value = getattr(frame_content, source_name, None)
                    if value is not None:
                        entry[target_name] = str(value) if source_name.endswith("DateTime") else value
                dimension_values = getattr(frame_content, "DimensionIndexValues", None)
                if dimension_values is not None:
                    try:
                        if hasattr(dimension_values, "__iter__") and not isinstance(
                            dimension_values, (str, bytes)
                        ):
                            raw_dimension_values = dimension_values
                        else:
                            # pydicom returns a scalar for a single DimensionIndexValue
                            # even though the DICOM attribute has VM 1-n.
                            raw_dimension_values = (dimension_values,)
                        entry["dimension_index_values"] = tuple(
                            int(value) for value in raw_dimension_values
                        )
                        dimensions = getattr(ds, "DimensionIndexSequence", None)
                        if dimensions:
                            for dim_index, dimension in enumerate(dimensions):
                                if dim_index >= len(entry["dimension_index_values"]):
                                    break
                                pointer = getattr(dimension, "DimensionIndexPointer", None)
                                pointer_text = str(pointer)
                                indexed_value = entry["dimension_index_values"][dim_index]
                                if pointer_text == "(0020, 9128)":
                                    entry.setdefault("temporal_position_index", indexed_value)
                                elif pointer_text == "(0018, 0086)":
                                    entry.setdefault("echo_number", indexed_value)
                                elif pointer_text == "(0020, 9156)":
                                    entry.setdefault("acquisition_number", indexed_value)
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            echo_sequence = getattr(g, "MREchoSequence", None)
            if echo_sequence:
                echo = echo_sequence[0]
                echo_number = getattr(echo, "EchoNumbers", None)
                echo_time = getattr(echo, "EffectiveEchoTime", None)
                if echo_number is not None:
                    entry["echo_number"] = echo_number
                if echo_time is not None:
                    entry["echo_time"] = echo_time
        except Exception:
            pass
        try:
            cardiac = getattr(g, "CardiacSynchronizationSequence", None)
            if cardiac:
                trigger_time = getattr(cardiac[0], "TriggerTime", None)
                if trigger_time is not None:
                    entry["trigger_time"] = trigger_time
        except Exception:
            pass
        try:
            orientation = getattr(g, "PlaneOrientationSequence", None)
            if orientation:
                iop = getattr(orientation[0], "ImageOrientationPatient", None)
                if iop is not None and len(iop) >= 6:
                    entry["image_orientation_patient"] = tuple(float(v) for v in iop[:6])
        except Exception:
            pass
        try:
            plane = getattr(g, "PlanePositionSequence", None)
            if plane:
                ipp = getattr(plane[0], "ImagePositionPatient", None)
                if ipp is not None and len(ipp) >= 3:
                    entry["slice_location"] = float(ipp[2])
                    # Keep the full 3-D per-frame position: the dataset-level
                    # ImagePositionPatient is shared by every frame of a
                    # multi-frame file, so volume geometry must use this one.
                    try:
                        entry["image_position_patient"] = (
                            float(ipp[0]), float(ipp[1]), float(ipp[2])
                        )
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            pvt = getattr(g, "PixelValueTransformationSequence", None)
            if pvt:
                entry["slope"] = _safe_float(getattr(pvt[0], "RescaleSlope", None), None)
                entry["intercept"] = _safe_float(getattr(pvt[0], "RescaleIntercept", None), None)
        except Exception:
            pass
        try:
            measures = getattr(g, "PixelMeasuresSequence", None)
            if measures:
                sp = getattr(measures[0], "PixelSpacing", None)
                if sp and len(sp) >= 2:
                    validated = _valid_pixel_spacing(sp)
                    if validated is not None:
                        entry["pixel_spacing"] = validated
        except Exception:
            pass
        per_frame[i] = entry
    return per_frame


def _shared_pixel_spacing(ds) -> tuple[float, float] | None:
    try:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared:
            measures = getattr(shared[0], "PixelMeasuresSequence", None)
            if measures:
                sp = getattr(measures[0], "PixelSpacing", None)
                if sp and len(sp) >= 2:
                    return _valid_pixel_spacing(sp)
    except Exception:
        pass
    return None


def _shared_image_orientation(ds) -> tuple[float, ...] | None:
    """Read shared Enhanced orientation when it is not overridden per frame."""
    try:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared:
            planes = getattr(shared[0], "PlaneOrientationSequence", None)
            if planes:
                iop = getattr(planes[0], "ImageOrientationPatient", None)
                if iop is not None and len(iop) >= 6:
                    return tuple(float(value) for value in iop[:6])
    except Exception:
        pass
    return None


def _build_image(
    path: Path,
    ds: FileDataset,
    meta: dict,
    frame_index: int,
    number_of_frames: int,
    frame_meta: Optional[dict],
    defer_pixels: bool,
) -> DicomImage:
    """Create a DicomImage for one frame of a dataset."""
    fm = frame_meta or {}
    shared_transform = _shared_pixel_value_transformation(ds)
    slope = (
        fm.get("slope") if fm.get("slope") is not None
        else shared_transform[0] if shared_transform is not None
        else meta["slope"]
    )
    intercept = (
        fm.get("intercept") if fm.get("intercept") is not None
        else shared_transform[1] if shared_transform is not None
        else meta["intercept"]
    )
    pixel_spacing = fm.get("pixel_spacing") or meta["pixel_spacing"]
    slice_location = fm.get("slice_location")
    if slice_location is None:
        slice_location = meta["slice_location"]

    frame_meta_for_decode = dict(meta)
    frame_meta_for_decode["slope"] = slope
    frame_meta_for_decode["intercept"] = intercept
    frame_meta_for_decode["number_of_frames"] = number_of_frames
    if frame_meta_for_decode.get("orientation") is None:
        frame_meta_for_decode["orientation"] = _image_orientation(ds)
    if frame_meta_for_decode.get("shared_slope_intercept") is None:
        frame_meta_for_decode["shared_slope_intercept"] = _shared_pixel_value_transformation(ds)

    window_center = meta["window_center"]
    window_width = meta["window_width"]
    modality = None
    min_v = 0.0
    max_v = 0.0
    pixels_loaded = False

    if not defer_pixels:
        try:
            modality, min_v, max_v, window_center, window_width = _decode_pixels(
                ds, frame_meta_for_decode, frame_index=frame_index, path=path
            )
            pixels_loaded = True
        except Exception:
            # Frame 0 failing means the file itself is undecodable - propagate.
            if frame_index == 0:
                raise
            # Other frames stay deferred; ensure_pixels_loaded() will retry (and
            # report) when the user navigates to that frame.
    else:
        if window_center is None:
            window_center = 0.0
        if window_width is None or window_width <= 0:
            window_width = 4096.0

    return DicomImage(
        path=path,
        dataset=ds,
        rows=meta["rows"],
        cols=meta["cols"],
        bits_allocated=meta["bits_allocated"],
        bits_stored=meta["bits_stored"],
        pixel_representation=meta["pixel_representation"],
        samples_per_pixel=meta["samples_per_pixel"],
        photometric=meta["photometric"],
        slope=float(slope),
        intercept=float(intercept),
        window_center=float(window_center),
        window_width=float(window_width),
        pixel_spacing=pixel_spacing,
        slice_location=slice_location,
        instance_number=meta["instance_number"],
        number_of_frames=number_of_frames,
        frame_index=int(frame_index),
        frame_meta=dict(fm),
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
        units=meta.get("units", ""),
        voi_lut_function=meta.get("voi_lut_function", "LINEAR"),
    )


def load_dicom_frames(path: str | Path, defer_pixels: bool = False) -> list[DicomImage]:
    """Load a DICOM file and return one DicomImage per frame.

    Single-frame files give a 1-element list. Multi-frame files (PET, nuclear
    medicine / SPECT, enhanced CT/MR) give one DicomImage per frame, all
    sharing the source dataset. With defer_pixels=True the pixel data is
    decoded lazily one frame at a time (see ensure_pixels_loaded) so huge
    multi-frame files do not need to sit in memory in full.
    """
    path = Path(path)
    ds = pydicom.dcmread(str(path), force=True, stop_before_pixels=defer_pixels)

    meta = _extract_metadata(ds, path)
    rows = meta["rows"]
    cols = meta["cols"]
    # Reject implausible declarations before pydicom allocates from them.
    size_error = _declared_size_error(ds, meta, path)
    if size_error is not None:
        raise ValueError(f"Unusable image size in {path.name}: {size_error}")
    has_pixels = _pixel_data_present(ds)
    if rows <= 0 or cols <= 0 or (not defer_pixels and not has_pixels):
        if not defer_pixels and not has_pixels:
            raise ValueError(f"No PixelData found in: {path.name}")
        raise ValueError(f"Invalid image dimensions in: {path.name}")

    number_of_frames = max(1, int(meta["number_of_frames"] or 1))
    per_frame = _per_frame_metadata(ds, number_of_frames)
    shared_orientation = _shared_image_orientation(ds)
    if shared_orientation is not None:
        for frame in per_frame:
            frame.setdefault("image_orientation_patient", shared_orientation)
    images = [
        _build_image(
            path,
            ds,
            meta,
            frame_index=fi,
            number_of_frames=number_of_frames,
            frame_meta=per_frame[fi] if fi < len(per_frame) else None,
            defer_pixels=defer_pixels,
        )
        for fi in range(number_of_frames)
    ]
    return images


def load_dicom(path: str | Path, defer_pixels: bool = False) -> DicomImage:
    """Load a DICOM file and return its first frame as a DicomImage.

    If defer_pixels=True, reads metadata and stops before pixel decode (fast).
    Pixel data can be loaded later with ensure_pixels_loaded().
    Use load_dicom_frames() to get every frame of a multi-frame file.
    """
    images = load_dicom_frames(path, defer_pixels=defer_pixels)
    return images[0]


# Per-image decode locks.  Cine prefetch decodes slices on a background thread
# while the GUI thread may need the same slice; serialising per image avoids two
# threads decoding (and half-populating) the same DicomImage at once.  Weak
# references mean locks disappear with the images they protect.
_IMAGE_DECODE_LOCKS: "weakref.WeakKeyDictionary[DicomImage, threading.Lock]" = weakref.WeakKeyDictionary()
_IMAGE_DECODE_LOCKS_GUARD = threading.Lock()


def _decode_lock_for(image: "DicomImage") -> threading.Lock:
    with _IMAGE_DECODE_LOCKS_GUARD:
        lock = _IMAGE_DECODE_LOCKS.get(image)
        if lock is None:
            lock = threading.Lock()
            _IMAGE_DECODE_LOCKS[image] = lock
        return lock


def ensure_pixels_loaded(image: DicomImage) -> DicomImage:
    """Load pixel data for this image (one frame) if not already loaded.

    Mutates and returns the image. Multi-frame files are decoded one frame at a
    time from the source file, so navigating a 300-frame PET/NM study never
    decodes the whole stack.

    Safe to call from the cine prefetch thread and the GUI thread at once: a
    per-image lock serialises decoding and the flag is re-checked after it.
    """
    if image.pixels_loaded and image.modality_pixels is not None:
        return image
    with _decode_lock_for(image):
        if image.pixels_loaded and image.modality_pixels is not None:
            return image

        ds = image.dataset
        if ds is None:
            ds = pydicom.dcmread(str(image.path), force=True, stop_before_pixels=True)
            image.dataset = ds

        meta = _extract_metadata(ds, image.path)
        fm = getattr(image, "frame_meta", None) or {}
        shared_transform = _shared_pixel_value_transformation(ds)
        if fm.get("slope") is not None:
            meta["slope"] = float(fm["slope"])
        elif shared_transform is not None:
            meta["slope"] = float(shared_transform[0])
        if fm.get("intercept") is not None:
            meta["intercept"] = float(fm["intercept"])
        elif shared_transform is not None:
            meta["intercept"] = float(shared_transform[1])
        if fm.get("pixel_spacing"):
            # Per-frame overrides are sanitised the same way as dataset values:
            # a per-frame 0/NaN must not reach the measurement pipeline either.
            validated = _valid_pixel_spacing(fm["pixel_spacing"])
            if validated is not None:
                meta["pixel_spacing"] = validated
        if getattr(image, "frame_meta", None) is None:
            image.frame_meta = {}
        meta["number_of_frames"] = max(
            int(image.number_of_frames or 1), int(meta.get("number_of_frames") or 1)
        )

        modality, min_v, max_v, window_center, window_width = _decode_pixels(
            ds, meta, frame_index=int(getattr(image, "frame_index", 0) or 0), path=image.path
        )

        image.min_value = min_v
        image.max_value = max_v
        image.window_center = window_center
        image.window_width = window_width
        image.modality_pixels = modality
        # Update fields that may only be accurate after full read
        image.rows = meta["rows"]
        image.cols = meta["cols"]
        image.photometric = meta["photometric"]
        image.slope = meta["slope"]
        image.intercept = meta["intercept"]
        image.pixel_spacing = meta["pixel_spacing"] or image.pixel_spacing
        image.number_of_frames = meta["number_of_frames"]
        image.pixels_loaded = True
    return image


def _apply_voi_lut_u8(arr: np.ndarray, dataset) -> np.ndarray | None:
    """Apply the first DICOM VOI LUT and scale its declared output depth to u8."""
    sequence = getattr(dataset, "VOILUTSequence", None) if dataset is not None else None
    if not sequence:
        return None
    try:
        from pydicom.pixels import apply_voi_lut
        # VOI LUT input indexes are integer values; modality samples are kept
        # float32 for downstream measurement, so truncate only for LUT lookup.
        lut_input = np.trunc(np.asarray(arr)).astype(np.int64)
        transformed = np.asarray(
            apply_voi_lut(lut_input, dataset, index=0, prefer_lut=True), dtype=np.float64
        )
        descriptor = getattr(sequence[0], "LUTDescriptor", None)
        if descriptor is None or len(descriptor) < 3:
            return None
        bits = int(descriptor[2])
        if bits < 1 or bits > 16:
            return None
        max_value = float((1 << bits) - 1)
        transformed = np.clip(transformed, 0.0, max_value)
        return np.ascontiguousarray(np.rint(transformed * (255.0 / max_value)).astype(np.uint8))
    except Exception:
        return None


def apply_window_level_array(
    arr: np.ndarray,
    window_center: float,
    window_width: float,
    *,
    photometric: str = "MONOCHROME2",
    invert: bool = False,
    voi_lut_function: str = "LINEAR",
    dataset=None,
    use_voi_lut: bool = False,
) -> np.ndarray:
    """Map modality values to uint8 using DICOM VOI/window semantics.

    ``use_voi_lut`` is explicit so callers can use the stored VOI LUT for the
    default presentation while still allowing an interactive WC/WW override.
    For ``LINEAR``, the DICOM half-unit and width-minus-one rule is applied;
    ``LINEAR_EXACT`` and ``SIGMOID`` are also supported.
    """
    source = np.asarray(arr)
    photo = str(photometric or "MONOCHROME2").strip().upper()
    if source.ndim == 3 or photo == "PALETTE COLOR":
        ww = max(1.0, float(window_width))
        wc = float(window_center)
        low, high = wc - ww / 2.0, wc + ww / 2.0
        scaled = np.clip(source.astype(np.float64), low, high)
        out = np.rint((scaled - low) * (255.0 / max(high - low, 1e-12))).astype(np.uint8)
        if out.ndim == 2:
            out = np.stack([out, out, out], axis=-1)
        if out.shape[-1] == 4:
            out = out[..., :3]
        if invert:
            out = 255 - out
        return np.ascontiguousarray(out)

    if use_voi_lut and dataset is not None:
        lut = _apply_voi_lut_u8(source, dataset)
        if lut is not None:
            out = lut
        else:
            out = None
    else:
        out = None

    if out is None:
        wc = float(window_center)
        ww = max(1.0, float(window_width))
        values = source.astype(np.float64)
        function = str(voi_lut_function or "LINEAR").strip().upper()
        if function == "SIGMOID":
            exponent = np.clip(-4.0 * (values - wc) / ww, -60.0, 60.0)
            mapped = 255.0 / (1.0 + np.exp(exponent))
        elif function == "LINEAR_EXACT":
            low = wc - ww / 2.0
            high = wc + ww / 2.0
            mapped = np.clip((values - low) * (255.0 / ww), 0.0, 255.0)
        else:
            # DICOM default VOI LUT Function: LINEAR.
            if ww <= 1.0:
                mapped = np.where(values <= wc - 0.5, 0.0, 255.0)
            else:
                low = wc - 0.5 - (ww - 1.0) / 2.0
                high = wc - 0.5 + (ww - 1.0) / 2.0
                mapped = np.clip((values - low) * (255.0 / (ww - 1.0)), 0.0, 255.0)
        out = np.ascontiguousarray(np.rint(mapped).astype(np.uint8))

    # MONOCHROME1: low modality values are white. Apply the user inversion
    # independently so toggling it reverses either photometric presentation.
    if photo == "MONOCHROME1":
        out = 255 - out
    if invert:
        out = 255 - out
    return np.ascontiguousarray(out)


def _uses_default_window(image: DicomImage, window_center: float, window_width: float) -> bool:
    """Allow integer W/L sliders to retain a non-integer DICOM default LUT."""
    try:
        return (
            abs(float(window_center) - float(image.window_center)) <= 0.5
            and abs(float(window_width) - float(image.window_width)) <= 0.5
        )
    except Exception:
        return False


def apply_window_level(
    image: DicomImage,
    window_center: float,
    window_width: float,
    invert: bool = False,
) -> np.ndarray:
    """Return an 8-bit display array (H,W) for grayscale or (H,W,3) for color.

    Applies an available VOI LUT for the default presentation, DICOM VOI
    Window Center/Width function, then MONOCHROME1 and user inversion.
    """
    if image.modality_pixels is None:
        raise ValueError("Pixel data not loaded. Call ensure_pixels_loaded() first.")

    arr = image.modality_pixels
    if image.photometric.upper() == "PALETTE COLOR" and arr.ndim == 3:
        # Palette LUT colours are already final RGB in 0..255 - show as-is.
        out = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        if invert:
            out = 255 - out
        if out.shape[-1] == 4:
            out = out[..., :3]
        return np.ascontiguousarray(out)

    has_voi_lut = bool(getattr(image.dataset, "VOILUTSequence", None))
    return apply_window_level_array(
        arr,
        window_center,
        window_width,
        photometric=image.photometric,
        invert=invert,
        voi_lut_function=getattr(image, "voi_lut_function", "LINEAR"),
        dataset=image.dataset,
        use_voi_lut=has_voi_lut and _uses_default_window(image, window_center, window_width),
    )


_UNITS_LABELS = {
    "BQML": "Bq/ml",
    "CNTS": "cnts",
    "GML": "g/ml",
    "PCT": "%",
    "CPS": "cps",
}


def value_units_label(image: "DicomImage") -> str:
    """Short label for the cursor/ROI value, e.g. HU, Bq/ml, cnts or Val."""
    mod = (getattr(image, "modality", "") or "").upper()
    if mod == "CT":
        return "HU"
    units = (getattr(image, "units", "") or "").upper()
    if units in _UNITS_LABELS:
        return _UNITS_LABELS[units]
    return "Val"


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
        iop = _image_orientation(ds)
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
