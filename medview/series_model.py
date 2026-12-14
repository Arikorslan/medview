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

from .dicom_loader import DicomImage, load_dicom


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
        sop = (image.sop_instance_uid or "").strip()

        if sop and sop in self._seen_sop_uids:
            self.duplicates_skipped += 1
            return False
        if path_key in self._seen_paths:
            self.duplicates_skipped += 1
            return False

        if sop:
            self._seen_sop_uids.add(sop)
        self._seen_paths.add(path_key)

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
        """Load multiple paths. Returns (loaded_images, errors)."""
        loaded: list[DicomImage] = []
        errors: list[tuple[Path, str]] = []
        for p in paths:
            path = Path(p)
            try:
                img = load_dicom(path, defer_pixels=defer_pixels)
                if self.add_image(img):
                    loaded.append(img)
            except Exception as e:
                errors.append((path, str(e)))
        self.sort_all()
        return loaded, errors


def _instance_sort_key(img: DicomImage):
    # Prefer spatial location, then instance number, then filename
    loc = img.slice_location if img.slice_location is not None else float("inf")
    inst = img.instance_number if img.instance_number is not None else 10**9
    return (loc, inst, img.path.name)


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
        return len(prefix) >= 132 and prefix[128:132] == b"DICM"
    except Exception:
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


def _collect_from_zip(zip_path: Path) -> list[Path]:
    """Extract ZIP to a temp directory and collect DICOM files."""
    extract_dir = Path(tempfile.mkdtemp(prefix="medview_zip_"))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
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
