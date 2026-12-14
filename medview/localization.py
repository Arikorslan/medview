"""3D localisation data models: landmarks and lesions.

All coordinates are stored in patient-space (mm, DICOM LPS) and optionally
with voxel indices for the source volume.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
from pathlib import Path
import numpy as np


@dataclass
class Landmark:
    landmark_id: str
    name: str
    category: str = "General"  # Anatomical / Lesion / Fiducial / User
    patient_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # LPS mm
    voxel_zyx: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color: str = "#FFD166"
    note: str = ""
    visible: bool = True


@dataclass
class LesionFinding:
    lesion_id: str
    name: str
    center_patient_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    center_voxel_zyx: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    diameter_mm: Optional[float] = None
    volume_mm3: Optional[float] = None
    location: str = ""
    note: str = ""
    status: str = "active"  # active/follow-up/resolved


class LocalizationStore:
    def __init__(self):
        self.landmarks: list[Landmark] = []
        self.lesions: list[LesionFinding] = []
        self._next_landmark = 1
        self._next_lesion = 1

    def add_landmark(self, name: str, patient_xyz, voxel_zyx, category: str = "General", color: str = "#FFD166", note: str = "") -> Landmark:
        lm = Landmark(
            landmark_id=f"LM-{self._next_landmark:03d}",
            name=name,
            category=category,
            patient_xyz=[float(v) for v in patient_xyz],
            voxel_zyx=[float(v) for v in voxel_zyx],
            color=color,
            note=note,
        )
        self._next_landmark += 1
        self.landmarks.append(lm)
        return lm

    def remove_landmark(self, landmark_id: str) -> None:
        self.landmarks = [l for l in self.landmarks if l.landmark_id != landmark_id]

    def clear_landmarks(self) -> None:
        self.landmarks.clear()

    def add_lesion(self, name: str, center_patient_xyz, center_voxel_zyx, diameter_mm=None, volume_mm3=None, location="", note="") -> LesionFinding:
        lesion = LesionFinding(
            lesion_id=f"LES-{self._next_lesion:03d}",
            name=name,
            center_patient_xyz=[float(v) for v in center_patient_xyz],
            center_voxel_zyx=[float(v) for v in center_voxel_zyx],
            diameter_mm=float(diameter_mm) if diameter_mm is not None else None,
            volume_mm3=float(volume_mm3) if volume_mm3 is not None else None,
            location=location,
            note=note,
        )
        self._next_lesion += 1
        self.lesions.append(lesion)
        return lesion

    def remove_lesion(self, lesion_id: str) -> None:
        self.lesions = [l for l in self.lesions if l.lesion_id != lesion_id]

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "landmarks": [asdict(l) for l in self.landmarks],
            "lesions": [asdict(l) for l in self.lesions],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LocalizationStore":
        store = cls()
        for item in data.get("landmarks", []) or []:
            lm = Landmark(**{k: v for k, v in item.items() if k in Landmark.__dataclass_fields__})
            store.landmarks.append(lm)
        for item in data.get("lesions", []) or []:
            le = LesionFinding(**{k: v for k, v in item.items() if k in LesionFinding.__dataclass_fields__})
            store.lesions.append(le)
        # update counters
        store._next_landmark = max([int(l.landmark_id.split('-')[-1]) for l in store.landmarks if l.landmark_id.startswith('LM-')], default=0) + 1
        store._next_lesion = max([int(l.lesion_id.split('-')[-1]) for l in store.lesions if l.lesion_id.startswith('LES-')], default=0) + 1
        return store

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "LocalizationStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def export_csv(self, path: str | Path) -> None:
        lines = ["type,id,name,category_or_location,x_mm_lps,y_mm_lps,z_mm_lps,z_voxel,y_voxel,x_voxel,diameter_mm,volume_mm3,note"]
        for lm in self.landmarks:
            p = lm.patient_xyz; v = lm.voxel_zyx
            lines.append(f"landmark,{lm.landmark_id},{_csv(lm.name)},{_csv(lm.category)},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{v[0]:.3f},{v[1]:.3f},{v[2]:.3f},,,{_csv(lm.note)}")
        for le in self.lesions:
            p = le.center_patient_xyz; v = le.center_voxel_zyx
            d = "" if le.diameter_mm is None else f"{le.diameter_mm:.3f}"
            vol = "" if le.volume_mm3 is None else f"{le.volume_mm3:.3f}"
            lines.append(f"lesion,{le.lesion_id},{_csv(le.name)},{_csv(le.location)},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{v[0]:.3f},{v[1]:.3f},{v[2]:.3f},{d},{vol},{_csv(le.note)}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _csv(value: str) -> str:
    s = str(value or "").replace('"', '""')
    if any(c in s for c in ",\n\""):
        return f'"{s}"'
    return s
