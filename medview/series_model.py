"""Series/study grouping for local DICOM files.

Supports loading from files, folders, ZIP archives, and DICOMDIR.
Includes duplicate detection (by SOPInstanceUID/path) and error reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
import atexit
import os
import shutil
import tempfile
import threading
import time
import zipfile

import numpy as np
import pydicom

from .dicom_loader import DicomImage, load_dicom_frames


@dataclass
class SeriesNode:
    series_uid: str
    description: str
    modality: str
    images: list[DicomImage] = field(default_factory=list)
    base_description: str = ""
    dimension_label: str = ""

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


def _dimension_value(image: DicomImage, dimension: str):
    frame_meta = getattr(image, "frame_meta", None) or {}
    dataset = getattr(image, "dataset", None)
    if dimension == "temporal_position":
        value = frame_meta.get("temporal_position_index")
        if value is None:
            value = getattr(dataset, "TemporalPositionIdentifier", None)
    elif dimension == "echo_number":
        value = frame_meta.get("echo_number")
        if value is None:
            value = getattr(dataset, "EchoNumbers", None)
        if value is None:
            value = getattr(dataset, "EchoNumber", None)
    elif dimension == "echo_time":
        value = frame_meta.get("echo_time")
        if value is None:
            value = getattr(dataset, "EchoTime", None)
    elif dimension == "acquisition_number":
        value = frame_meta.get("acquisition_number")
        if value is None:
            value = getattr(dataset, "AcquisitionNumber", None)
    elif dimension == "trigger_time":
        value = frame_meta.get("trigger_time")
        if value is None:
            value = getattr(dataset, "TriggerTime", None)
    else:
        value = None
    if value is None:
        return None
    try:
        if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
            values = tuple(value)
            return tuple(round(float(item), 6) if isinstance(item, float) else str(item) for item in values)
        if isinstance(value, bytes):
            return value.decode(errors="replace").strip()
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (float,)):
            return round(float(value), 6)
        return int(value)
    except Exception:
        return str(value).strip()


def _partition_acquisition_dimensions(images: list[DicomImage]):
    """Split repeated spatial coverage only when DICOM dimensions prove it.

    A varying AcquisitionNumber (or similar tag) by itself is not sufficient:
    some scanners assign it per slice. Candidate partitions must each contain
    one frame per plane and have strongly overlapping spatial coverage. Exact
    coverage matches and nested/near-nested reconstructions are supported; a
    dimension whose groups only touch at a few planes remains ambiguous and is
    not used to split the stack.
    """
    groups: list[tuple[dict[str, object], list[DicomImage]]] = [({}, list(images))]
    dimensions = (
        "temporal_position",
        "echo_number",
        "echo_time",
        "acquisition_number",
        "trigger_time",
    )

    def plane_coordinates(members: list[DicomImage]) -> list[float] | None:
        if not members:
            return None
        try:
            from .mpr.volume_geometry import (
                _explicit_image_position,
                _image_orientation_patient,
            )
            from .mpr.volume_geometry import _normalize as normalize
        except Exception:
            return None
        orientation = next(
            (candidate for image in members
             if (candidate := _image_orientation_patient(image)) is not None),
            None,
        )
        if orientation is None:
            normal = (0.0, 0.0, 1.0)
        else:
            normal = normalize(np.cross(orientation[:3], orientation[3:6]))
        positions = [_explicit_image_position(image) for image in members]
        if all(position is not None for position in positions):
            return sorted(float(np.dot(position, normal)) for position in positions)
        if any(position is not None for position in positions):
            return None
        coords: list[float] = []
        for image in members:
            frame_meta = getattr(image, "frame_meta", None) or {}
            location = frame_meta.get("slice_location", getattr(image, "slice_location", None))
            try:
                value = float(location)
            except Exception:
                return None
            if not np.isfinite(value):
                return None
            coords.append(value)
        return sorted(coords)

    def overlap_count(left: list[float], right: list[float], tolerance_mm: float) -> int:
        """Count one-to-one matching slice planes in two sorted coordinate lists."""
        left_index = right_index = matches = 0
        while left_index < len(left) and right_index < len(right):
            difference = left[left_index] - right[right_index]
            if abs(difference) <= tolerance_mm:
                matches += 1
                left_index += 1
                right_index += 1
            elif difference < 0:
                left_index += 1
            else:
                right_index += 1
        return matches

    def proves_repeated_coverage(parts: list[list[DicomImage]]) -> bool:
        if len(parts) < 2 or any(len(part) < 2 for part in parts):
            return False

        # Require one frame per spatial plane within each candidate stack.
        # DICOM decimal rounding is allowed, but duplicates inside a partition
        # mean that another acquisition dimension is still unresolved.
        tolerance_mm = 0.1
        coverages: list[list[float]] = []
        for part in parts:
            coordinates = plane_coordinates(part)
            if coordinates is None or len(coordinates) != len(part):
                return False
            coordinates = sorted(coordinates)
            if any(
                right - left <= tolerance_mm
                for left, right in zip(coordinates, coordinates[1:])
            ):
                return False
            coverages.append(coordinates)

        # Some systems put a short reconstruction and a longer reconstruction
        # in one SeriesInstanceUID. Requiring identical extents rejects those
        # valid, metadata-separated stacks. Accept a nested/near-nested pair
        # only when >=95% of the smaller stack's planes match (with at least
        # all planes for a two-slice stack). Mere adjacency or sparse overlap
        # is not enough to infer separate acquisitions.
        for left_index, left in enumerate(coverages):
            for right in coverages[left_index + 1:]:
                smaller = min(len(left), len(right))
                required_overlap = max(2, int(np.ceil(0.95 * smaller)))
                if overlap_count(left, right, tolerance_mm) < required_overlap:
                    return False
        return True

    for dimension in dimensions:
        next_groups = []
        for values, members in groups:
            keys = [_dimension_value(image, dimension) for image in members]
            if not members or any(value is None for value in keys) or len(set(keys)) <= 1:
                next_groups.append((values, members))
                continue
            split: dict[object, list[DicomImage]] = {}
            for image, key in zip(members, keys, strict=True):
                split.setdefault(key, []).append(image)
            parts = list(split.values())
            if not proves_repeated_coverage(parts):
                next_groups.append((values, members))
                continue
            for key, part in split.items():
                updated = dict(values)
                updated[dimension] = key
                next_groups.append((updated, part))
        groups = next_groups
    return groups


def _dimension_label(values: dict[str, object]) -> str:
    names = {
        "temporal_position": "time",
        "echo_number": "echo",
        "echo_time": "echo ms",
        "acquisition_number": "acquisition",
        "trigger_time": "trigger ms",
    }
    return " · ".join(f"{names.get(key, key)} {value}" for key, value in values.items())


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
        # Slice order must follow the ImageOrientationPatient plane normal,
        # not simply patient Z. Split clearly identified temporal/echo/acquisition
        # stacks so later volume preparation cannot interleave them.
        try:
            from .mpr.volume_geometry import sort_images_by_patient_position
        except Exception:
            sort_images_by_patient_position = None
        for patient in self.patients.values():
            for study in patient.studies.values():
                base_groups: dict[str, list[SeriesNode]] = {}
                for series in study.series.values():
                    base_groups.setdefault(series.series_uid, []).append(series)
                rebuilt: dict[str, SeriesNode] = {}
                for base_uid, nodes in base_groups.items():
                    images = [image for node in nodes for image in node.images]
                    if sort_images_by_patient_position is not None:
                        images = sort_images_by_patient_position(images)
                    else:
                        images.sort(key=_instance_sort_key)
                    base_description = next(
                        (node.base_description for node in nodes if node.base_description),
                        nodes[0].description,
                    )
                    modality = nodes[0].modality
                    partitions = _partition_acquisition_dimensions(images)
                    for values, group_images in partitions:
                        if sort_images_by_patient_position is not None:
                            group_images = sort_images_by_patient_position(group_images)
                        label = _dimension_label(values)
                        description = base_description
                        if label:
                            description = f"{base_description or modality or 'Series'} · {label}"
                        node = SeriesNode(
                            series_uid=base_uid,
                            description=description,
                            modality=modality,
                            images=list(group_images),
                            base_description=base_description,
                            dimension_label=label,
                        )
                        key = base_uid if not label else f"{base_uid}::{label}"
                        rebuilt[key] = node
                study.series = rebuilt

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


def collect_dicom_files(
    root: Path,
    *,
    progress: Callable[[int, int, str], None] | None = None,
    errors: list[tuple[Path, str]] | None = None,
) -> list[Path]:
    """Recursively collect likely DICOM files from a folder/file/zip/DICOMDIR.

    ``progress`` is optional and may raise a cooperative cancellation
    exception. Directory traversal is streamed instead of materializing a
    sorted recursive glob, allowing a worker to report progress and stop
    promptly on very large folders.
    """
    root = Path(root)

    def report(value: int, text: str, maximum: int = 0) -> None:
        if progress is not None:
            progress(value, maximum, text)

    if root.is_file():
        if root.name.lower().endswith(".zip"):
            return _collect_from_zip(root, progress=progress, errors=errors)
        if root.name.upper() == "DICOMDIR" or root.name.lower() == "dicomdir":
            return _collect_from_dicomdir(root, progress=progress)
        return [root]

    files: list[Path] = []
    # If folder contains DICOMDIR, prefer it (common for CD imports).
    dicomdir = root / "DICOMDIR"
    if not dicomdir.exists():
        for p in root.iterdir():
            if p.is_file() and p.name.lower() == "dicomdir":
                dicomdir = p
                break
    if dicomdir.exists():
        try:
            files = _collect_from_dicomdir(dicomdir, progress=progress)
            if files:
                return files
        except Exception:
            # Fall back to recursive scan. Task cancellation derives from
            # BaseException so it is not swallowed by this recovery path.
            files = []

    inspected = 0
    for current, dirs, names in os.walk(root):
        dirs.sort()
        names.sort()
        for name in names:
            p = Path(current) / name
            if p.is_file() and name.lower().endswith(".zip"):
                files.extend(_collect_from_zip(p, progress=progress, errors=errors))
            elif is_probably_dicom(p):
                files.append(p)
            inspected += 1
            if inspected % 25 == 0:
                report(inspected, f"Scanning {p.name} ({inspected} files checked)")
    files.sort()
    report(inspected, f"Found {len(files)} DICOM file(s)")
    return files


# Archive (ZIP) extraction lifecycle -------------------------------------------------
# Extracted files ARE the source paths of the DicomImage objects, so they must
# outlive the load; they cannot be deleted on return. Nothing used to delete
# them at all, so every archive opened leaked its full extracted tree (~6.5 MB
# for the bundled sample ZIP) for the lifetime of the OS temp directory. Dirs are
# now tracked and removed on exit, and leftovers from a crashed run are swept on
# the next start.
_ARCHIVE_TMP_PREFIX = "medview_zip_"
_extracted_archive_dirs: "set[Path]" = set()
_extracted_archive_lock = threading.Lock()


def _register_archive_dir(path: Path) -> None:
    with _extracted_archive_lock:
        _extracted_archive_dirs.add(path)


def cleanup_extracted_archives() -> int:
    """Remove every archive temp dir created by this process. Returns the count."""
    with _extracted_archive_lock:
        pending = list(_extracted_archive_dirs)
        _extracted_archive_dirs.clear()
    removed = 0
    for path in pending:
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            removed += 1
    return removed


def sweep_stale_archive_dirs(max_age_hours: float = 24.0) -> int:
    """Delete archive temp dirs left behind by earlier (e.g. crashed) runs.

    Age-based rather than pid-based on purpose: probing another process's
    liveness is not portable (``os.kill(pid, 0)`` terminates on Windows). Dirs
    owned by a currently-running MedView are recent, so the age window protects
    them while still reclaiming abandoned trees.
    """
    root = Path(tempfile.gettempdir())
    if not root.is_dir():
        return 0
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0
    with _extracted_archive_lock:
        active = set(_extracted_archive_dirs)
    try:
        candidates = list(root.glob(f"{_ARCHIVE_TMP_PREFIX}*"))
    except OSError:
        return 0
    for path in candidates:
        if path in active or not path.is_dir():
            continue
        try:
            if path.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            removed += 1
    return removed


atexit.register(cleanup_extracted_archives)


def _safe_extract_zip(
    zip_path: Path,
    extract_dir: Path,
    *,
    max_files: int = 20000,
    max_total_bytes: int = 2 * 1024 * 1024 * 1024,
    progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Safely extract a ZIP file, preventing zip-slip/path traversal and basic zip bombs."""
    extract_dir = Path(extract_dir).resolve()
    extract_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    file_count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"ZIP contains too many entries ({len(infos)} > {max_files})")
        for entry_index, info in enumerate(infos, start=1):
            name = info.filename or ""
            if progress is not None:
                progress(entry_index - 1, max(1, len(infos)), f"Extracting ZIP entry {entry_index}/{len(infos)}")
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
                    if progress is not None and written % (32 * 1024 * 1024) < len(chunk):
                        progress(entry_index - 1, max(1, len(infos)), f"Extracting {Path(name).name}")
                if progress is not None:
                    progress(entry_index, max(1, len(infos)), f"Extracted ZIP entry {entry_index}/{len(infos)}")
                # adjust total_bytes to actual bytes when declaration was missing/underreported
                if declared == 0:
                    total_bytes += written
                elif written != declared:
                    total_bytes += (written - declared)


def _collect_from_zip(
    zip_path: Path,
    *,
    progress: Callable[[int, int, str], None] | None = None,
    errors: list[tuple[Path, str]] | None = None,
) -> list[Path]:
    """Extract ZIP to a temp directory and collect DICOM files.

    Extraction failures are reported through ``errors`` when the caller supplies
    a list. They used to be swallowed, so a rejected archive (path traversal,
    symlink entry, zip bomb) or a corrupt one looked exactly like an empty ZIP:
    the user saw "no DICOM files found" with no reason. The rejected temp dir is
    removed immediately; successful ones are registered for cleanup on exit.
    """
    extract_dir = Path(tempfile.mkdtemp(prefix=f"{_ARCHIVE_TMP_PREFIX}{os.getpid()}_"))
    try:
        _safe_extract_zip(zip_path, extract_dir, progress=progress)
    except Exception as exc:
        shutil.rmtree(extract_dir, ignore_errors=True)
        if errors is not None:
            errors.append((zip_path, f"{zip_path.name}: {exc}"))
        return []
    _register_archive_dir(extract_dir)
    files: list[Path] = []
    inspected = 0
    for current, dirs, names in os.walk(extract_dir):
        dirs.sort()
        names.sort()
        for name in names:
            p = Path(current) / name
            if is_probably_dicom(p):
                files.append(p)
            inspected += 1
            if progress is not None and inspected % 25 == 0:
                progress(inspected, 0, f"Checking extracted file {p.name}")
    files.sort()
    if progress is not None:
        progress(inspected, 0, f"Found {len(files)} DICOM file(s) in ZIP")
    return files


def _collect_from_dicomdir(
    dicomdir_path: Path,
    *,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[Path]:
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

    for record_index, rec in enumerate(records, start=1):
        if progress is not None and record_index % 25 == 0:
            progress(record_index - 1, len(records), f"Reading DICOMDIR reference {record_index}/{len(records)}")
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
    if progress is not None:
        progress(len(records), len(records), f"Found {len(files)} DICOMDIR reference(s)")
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
