"""Series/study grouping for local DICOM files.

Supports loading from files, folders, ZIP archives, and DICOMDIR.
Includes duplicate detection (by SOPInstanceUID/path) and error reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
import tempfile
import zipfile

import pydicom

from .dicom_loader import DicomImage, load_dicom_frames


@dataclass
class SeriesNode:
    series_uid: str
    description: str
    modality: str
    images: list[DicomImage] = field(default_factory=list)

    @property
    def label(self) -> str:
        name = self.description or self.modality or "Series"
        return f"{name} ({len(self.images)})"


@dataclass
class StudyNode:
    study_uid: str
    description: str
    date: str
    series: dict[str, SeriesNode] = field(default_factory=dict)

    @property
    def label(self) -> str:
        name = self.description or "Study"
        return name


@dataclass
class PatientNode:
    patient_id: str
    patient_name: str
    studies: dict[str, StudyNode] = field(default_factory=dict)

    @property
    def label(self) -> str:
        name = self.patient_name or "Unknown patient"
        pid = self.patient_id or "—"
        return f"{name}  [{pid}]"


class SeriesManager:
    """In-memory index of loaded DICOM images."""

    def __init__(self):
        self.patients: dict[str, PatientNode] = {}
        self.all_images: list[DicomImage] = []
        self._seen_sop_uids: set[str] = set()
        self._seen_paths: set[str] = set()
        self.duplicates_skipped: int = 0

    def clear(self) -> None:
        self.patients.clear()
        self.all_images.clear()
        self._seen_sop_uids.clear()
        self._seen_paths.clear()
        self.duplicates_skipped = 0

    def add_image(self, image: DicomImage) -> bool:
        """Add image if not duplicate. Returns True if added."""
        path_key = str(image.path.resolve()) if image.path.exists() else str(image.path)
        frame = int(getattr(image, "frame_index", 0) or 0)
        # Multi-frame instances share one file and one SOPInstanceUID across all
        # their frames, so the duplicate key must include the frame index.
        instance_key = (path_key, frame) if frame else path_key
        sop = (image.sop_instance_uid or "").strip()
        sop_key = f"{sop}#{frame}" if (sop and frame) else sop

        if sop and sop_key in self._seen_sop_uids:
            self.duplicates_skipped += 1
            return False
        if instance_key in self._seen_paths:
            self.duplicates_skipped += 1
            return False

        if sop:
            self._seen_sop_uids.add(sop_key)
        self._seen_paths.add(instance_key)

        self.all_images.append(image)
        patient_key = image.patient_id or image.patient_name or "unknown"
        study_key = image.study_uid or f"study:{image.study_description}"
        series_key = image.series_uid or f"series:{image.series_description}:{image.path.parent}"

        patient = self.patients.get(patient_key)
        if patient is None:
            patient = PatientNode(patient_id=image.patient_id, patient_name=image.patient_name)
            self.patients[patient_key] = patient

        study = patient.studies.get(study_key)
        if study is None:
            study = StudyNode(
                study_uid=study_key,
                description=image.study_description,
                date=image.study_date,
            )
            patient.studies[study_key] = study

        series = study.series.get(series_key)
        if series is None:
            series = SeriesNode(
                series_uid=series_key,
                description=image.series_description,
                modality=image.modality,
            )
            study.series[series_key] = series

        series.images.append(image)
        return True

    def sort_all(self) -> None:
        for patient in self.patients.values():
            for study in patient.studies.values():
                for series in study.series.values():
                    series.images.sort(key=_instance_sort_key)

    def load_paths(self, paths: Iterable[str | Path], defer_pixels: bool = False) -> tuple[list[DicomImage], list[tuple[Path, str]]]:
        """Load multiple paths. Returns (loaded_images, errors).

        Multi-frame files (PET, nuclear medicine / SPECT, enhanced CT/MR) are
        expanded into one DicomImage per frame so every frame can be browsed.
        """
        loaded: list[DicomImage] = []
        errors: list[tuple[Path, str]] = []
        for p in paths:
            path = Path(p)
            try:
                for img in load_dicom_frames(path, defer_pixels=defer_pixels):
                    if self.add_image(img):
                        loaded.append(img)
            except Exception as e:
                errors.append((path, str(e)))
        self.sort_all()
        return loaded, errors


def _instance_sort_key(img: DicomImage):
    # Prefer spatial location, then instance number, then filename, then frame
    loc = img.slice_location if img.slice_location is not None else float("inf")
    inst = img.instance_number if img.instance_number is not None else 10**9
    return (loc, inst, img.path.name, int(getattr(img, "frame_index", 0) or 0))


def is_probably_dicom(path: Path) -> bool:
    """Cheap check to avoid obvious non-DICOM files."""
    if not path.is_file():
        return False
    name = path.name.lower()
    if name.startswith("."):
        return False
    if name == "dicomdir":
        return True
    if name.endswith((".dcm", ".dicom")):
        return True
    if name.endswith(".zip"):
        return False  # handled separately
    if "." in name:
        if name.endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp", ".txt", ".md", ".py", ".json", ".xml", ".csv", ".pdf", ".exe", ".dll", ".ds_store", ".html", ".js", ".css")):
            return False
    # Try header sniff
    try:
        with path.open("rb") as f:
            prefix = f.read(132)
        if len(prefix) >= 132 and prefix[128:132] == b"DICM":
            return True
    except Exception:
        return False
    # Legacy files with no Part-10 preamble (common for older nuclear-medicine
    # and PET exports, usually extensionless). Sniff a leading group 0002/0008
    # element and confirm with a metadata-only pydicom read.
    if "." in name:
        return False
    return _looks_like_legacy_dicom(path)


_LEGACY_ELEMENT_GROUPS = (0x0002, 0x0008)
_EXPLICIT_VRS = {b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FL", b"FD", b"IS",
                 b"LO", b"LT", b"OB", b"OF", b"OW", b"PN", b"SH", b"SL", b"SQ", b"SS",
                 b"ST", b"TM", b"UI", b"UL", b"UN", b"US", b"UT"}


def _looks_like_legacy_dicom(path: Path) -> bool:
    """Heuristic check for a DICOM dataset stored without the DICM preamble."""
    try:
        file_size = path.stat().st_size
        if file_size < 64:
            return False
        with path.open("rb") as f:
            head = f.read(16)
        if len(head) < 12:
            return False
        import struct
        group, elem = struct.unpack("<HH", head[:4])
        if group not in _LEGACY_ELEMENT_GROUPS:
            return False
        vr = head[4:6]
        if vr in _EXPLICIT_VRS:
            (length,) = struct.unpack("<H", head[6:8])
        else:
            # Implicit VR: element length is a 4-byte value, must be sane.
            (length,) = struct.unpack("<I", head[4:8])
        if length != 0xFFFFFFFF and length > file_size:
            return False
    except Exception:
        return False
    # Confirm: metadata-only read must produce image geometry or a modality.
    try:
        ds = pydicom.dcmread(str(path), force=True, stop_before_pixels=True)
        if int(getattr(ds, "Rows", 0) or 0) > 0 and int(getattr(ds, "Columns", 0) or 0) > 0:
            return True
        if getattr(ds, "Modality", None) or getattr(ds, "SOPInstanceUID", None):
            return True
    except Exception:
        return False
    # A readable dataset without pixel geometry is not an image; skip it.
    return False


def collect_dicom_files(root: Path) -> list[Path]:
    """Recursively collect likely DICOM files from a folder/file/zip/DICOMDIR."""
    root = Path(root)
    if root.is_file():
        if root.name.lower().endswith(".zip"):
            return _collect_from_zip(root)
        if root.name.upper() == "DICOMDIR" or root.name.lower() == "dicomdir":
            return _collect_from_dicomdir(root)
        return [root]

    files: list[Path] = []
    # If folder contains DICOMDIR, prefer it (common for CD imports)
    dicomdir = root / "DICOMDIR"
    if not dicomdir.exists():
        # case-insensitive search
        for p in root.iterdir():
            if p.is_file() and p.name.lower() == "dicomdir":
                dicomdir = p
                break
    if dicomdir.exists():
        try:
            files = _collect_from_dicomdir(dicomdir)
            if files:
                return files
        except Exception:
            # Fall back to recursive scan
            files = []

    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name.lower().endswith(".zip"):
            files.extend(_collect_from_zip(p))
        elif is_probably_dicom(p):
            files.append(p)
    return files


def _safe_extract_zip(zip_path: Path, extract_dir: Path, *, max_files: int = 20000, max_total_bytes: int = 2 * 1024 * 1024 * 1024) -> None:
    """Safely extract a ZIP file, preventing zip-slip/path traversal and basic zip bombs."""
    extract_dir = Path(extract_dir).resolve()
    extract_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    file_count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"ZIP contains too many entries ({len(infos)} > {max_files})")
        for info in infos:
            name = info.filename or ""
            # Reject absolute paths and drive-letter style paths.
            if name.startswith("/") or name.startswith("\\"):
                raise ValueError(f"Unsafe ZIP entry (absolute path): {name!r}")
            # Normalize and ensure target stays within extract_dir.
            target = (extract_dir / name).resolve()
            try:
                target.relative_to(extract_dir)
            except Exception as err:
                raise ValueError(f"Unsafe ZIP entry (path traversal): {name!r}") from err
            # Skip directory entries after validation.
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            # Best-effort symlink rejection (Unix symlink mode in external attrs).
            mode = (int(getattr(info, 'external_attr', 0) or 0) >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Unsafe ZIP entry (symlink): {name!r}")
            file_count += 1
            if file_count > max_files:
                raise ValueError(f"ZIP contains too many files ({file_count} > {max_files})")
            # Guard against absurd declared sizes (zip bomb / corrupted metadata).
            declared = int(getattr(info, "file_size", 0) or 0)
            if declared < 0:
                raise ValueError(f"Unsafe ZIP entry size: {name!r}")
            total_bytes += declared
            if total_bytes > max_total_bytes:
                raise ValueError("ZIP extracted size exceeds safety limit")
            target.parent.mkdir(parents=True, exist_ok=True)
            # Extract file contents ourselves (no extractall).
            with zf.open(info, "r") as src, open(target, "wb") as out:
                written = 0
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max(0, declared) + (1024 * 1024) and declared > 0:
                        # Allow small metadata mismatch, but not huge overrun.
                        pass
                    if (total_bytes - declared + written) > max_total_bytes:
                        raise ValueError("ZIP extracted size exceeds safety limit")
                    out.write(chunk)
                # adjust total_bytes to actual bytes when declaration was missing/underreported
                if declared == 0:
                    total_bytes += written
                elif written != declared:
                    total_bytes += (written - declared)


def _collect_from_zip(zip_path: Path) -> list[Path]:
    """Extract ZIP to a temp directory and collect DICOM files."""
    extract_dir = Path(tempfile.mkdtemp(prefix="medview_zip_"))
    try:
        _safe_extract_zip(zip_path, extract_dir)
    except Exception:
        return []
    files: list[Path] = []
    for p in sorted(extract_dir.rglob("*")):
        if is_probably_dicom(p):
            files.append(p)
    return files


def _collect_from_dicomdir(dicomdir_path: Path) -> list[Path]:
    """Parse DICOMDIR and return referenced file paths."""
    try:
        ds = pydicom.dcmread(str(dicomdir_path), force=True)
    except Exception:
        return []

    base = dicomdir_path.parent
    files: list[Path] = []
    seen: set[str] = set()

    records = getattr(ds, "DirectoryRecordSequence", None)
    if not records:
        return []

    for rec in records:
        ref = getattr(rec, "ReferencedFileID", None)
        if not ref:
            continue
        # ReferencedFileID can be a list of path components
        try:
            parts = [str(x) for x in ref]
        except Exception:
            parts = [str(ref)]
        # Try as-is
        candidate = base.joinpath(*parts)
        if not candidate.exists():
            # Try case-insensitive match
            candidate = _case_insensitive_path(base, parts)
        if candidate and candidate.exists() and candidate.is_file():
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                files.append(candidate)
    return files


def _case_insensitive_path(base: Path, parts: list[str]) -> Path | None:
    cur = base
    for part in parts:
        if not cur.exists() or not cur.is_dir():
            return None
        match = None
        lower = part.lower()
        for child in cur.iterdir():
            if child.name.lower() == lower:
                match = child
                break
        if match is None:
            return None
        cur = match
    return cur
