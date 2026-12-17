"""Segmentation model: multi-label segments, stats, and export helpers.

Mask convention:
- volume shape (z, y, x)
- label value 0 = background
- label value N = segment N

All physical measurements use VolumeGeometry spacing/directions.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
from pathlib import Path

import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

try:
    from skimage import measure
except Exception:
    measure = None


@dataclass
class SegmentDef:
    label: int
    name: str
    color: str = "#3ddc97"  # hex
    opacity: float = 0.35
    visible: bool = True
    locked: bool = False
    category: str = "General"
    note: str = ""
    # DICOM SEG algorithm/provenance tracking (Segment Algorithm Type 0062,0008).
    # Values: "MANUAL" (hand-drawn), "SEMIAUTOMATIC" (built-in tool/refined),
    # "AUTOMATIC" (e.g. AI model output). Recorded per segment so exports do not
    # present algorithmic output as manual contours.
    algorithm_type: str = "MANUAL"
    provenance: dict = field(default_factory=dict)


@dataclass
class SegmentStats:
    label: int
    name: str
    voxel_count: int = 0
    volume_mm3: float = 0.0
    volume_cm3: float = 0.0
    surface_area_mm2: Optional[float] = None
    bbox_min_zyx: Optional[list[int]] = None
    bbox_max_zyx: Optional[list[int]] = None
    bbox_size_mm_zyx: Optional[list[float]] = None
    centroid_zyx: Optional[list[float]] = None
    centroid_patient_xyz: Optional[list[float]] = None
    intensity_min: Optional[float] = None
    intensity_max: Optional[float] = None
    intensity_mean: Optional[float] = None
    intensity_std: Optional[float] = None


def _compress_labels(labels: np.ndarray) -> dict:
    """Compressed undo snapshot of a label volume (lossless)."""
    a = np.array(labels, copy=True, order="C")
    raw = a.tobytes()
    if len(raw) < 1_048_576:
        return {"raw": a}
    import zlib
    return {"z": zlib.compress(raw, 1), "shape": tuple(int(v) for v in a.shape), "dtype": str(a.dtype)}


def _decompress_labels(snap, shape=None) -> np.ndarray:
    """Restore a snapshot produced by :func:`_compress_labels`."""
    if isinstance(snap, dict):
        if "raw" in snap:
            return np.array(snap["raw"], copy=True)
        if "z" in snap:
            import zlib
            raw = zlib.decompress(snap["z"])
            arr_shape = tuple(snap.get("shape") or shape or ())
            dt = np.dtype(str(snap.get("dtype") or "uint8"))
            return np.frombuffer(raw, dtype=dt).reshape(arr_shape).copy()
    # Legacy plain arrays
    return np.array(snap, copy=True)


def color_to_rgba(color: str, opacity: float = 1.0) -> tuple[float, float, float, float]:
    c = (color or "#3ddc97").strip()
    if c.startswith("#"):
        c = c[1:]
    if len(c) == 6:
        r = int(c[0:2], 16) / 255.0
        g = int(c[2:4], 16) / 255.0
        b = int(c[4:6], 16) / 255.0
        return (r, g, b, float(opacity))
    return (0.24, 0.86, 0.59, float(opacity))


class SegmentationModel:
    def __init__(self, shape_zyx: tuple[int, int, int]):
        self.shape = tuple(int(v) for v in shape_zyx)
        self.labels = np.zeros(self.shape, dtype=np.uint8)
        self.segments: dict[int, SegmentDef] = {
            1: SegmentDef(label=1, name="Segment 1", color="#3ddc97")
        }
        self.active_label: int = 1
        self._history: list[np.ndarray] = []
        self._history_limit = 20

    def ensure_active(self) -> int:
        if self.active_label not in self.segments:
            # pick first or create
            if self.segments:
                self.active_label = sorted(self.segments.keys())[0]
            else:
                self.add_segment("Segment 1")
        return self.active_label

    def add_segment(self, name: str | None = None, color: str | None = None) -> SegmentDef:
        used = set(self.segments.keys())
        label = 1
        while label in used:
            label += 1
        if label > 255:
            raise ValueError("Maximum 255 segments supported")
        seg = SegmentDef(
            label=label,
            name=name or f"Segment {label}",
            color=color or _default_color(label),
        )
        self.segments[label] = seg
        self.active_label = label
        return seg

    def remove_segment(self, label: int) -> None:
        if label in self.segments:
            del self.segments[label]
        self.labels[self.labels == label] = 0
        if self.active_label == label:
            self.active_label = sorted(self.segments.keys())[0] if self.segments else 0

    def set_active(self, label: int) -> None:
        if label in self.segments:
            self.active_label = label

    def get_segment(self, label: int) -> Optional[SegmentDef]:
        return self.segments.get(label)

    def active_mask(self) -> np.ndarray:
        lbl = self.ensure_active()
        return (self.labels == lbl).astype(np.uint8)

    def set_labels(self, labels: np.ndarray, *, copy_data: bool = True) -> None:
        """Replace the full multi-label volume after shape validation.

        By default the model owns a defensive copy. Internal worker results can
        pass ``copy_data=False`` to transfer ownership and avoid a second
        full-volume copy on the GUI thread; callers must not mutate that array
        after transfer.
        """
        arr = np.asarray(labels)
        if arr.shape != self.labels.shape:
            raise ValueError(
                f"Label volume shape mismatch: got {arr.shape}, expected {self.labels.shape}"
            )
        if copy_data:
            self.labels = np.array(arr, copy=True).astype(self.labels.dtype, copy=False)
        else:
            self.labels = arr.astype(self.labels.dtype, copy=False)

    def set_active_mask(self, mask: np.ndarray) -> None:
        lbl = self.ensure_active()
        m = np.asarray(mask) > 0
        if m.shape != self.labels.shape:
            raise ValueError("Mask shape mismatch")
        self.labels[m] = lbl
        self.labels[(~m) & (self.labels == lbl)] = 0

    def push_history(self) -> None:
        """Legacy synchronous model-level history helper (non-GUI callers only).

        SegmentationDialog's large-volume undo/redo uses its cancellable Qt
        worker snapshot service instead. This model API remains synchronous for
        compatibility with small/pure-model workflows and tests.
        """
        # Store a compressed copy: full-volume label copies grow quickly
        # (512x512x300 uint8 is ~78 MB per snapshot).
        self._history.append(_compress_labels(self.labels))
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]

    def undo(self) -> bool:
        if not self._history:
            return False
        snap = self._history.pop()
        self.labels = _decompress_labels(snap, self.labels.shape)
        return True

    def clear_active(self) -> None:
        lbl = self.ensure_active()
        self.push_history()
        self.labels[self.labels == lbl] = 0

    def clear_all(self) -> None:
        self.push_history()
        self.labels.fill(0)

    def mask_for_label(self, label: int) -> np.ndarray:
        return (self.labels == label).astype(np.uint8)

    def visible_mask(self) -> np.ndarray:
        out = np.zeros_like(self.labels)
        for label, seg in self.segments.items():
            if seg.visible:
                out[self.labels == label] = label
        return out

    def stats_for_label(self, label: int, volume_zyx: Optional[np.ndarray] = None, geometry=None) -> SegmentStats:
        seg = self.segments.get(label, SegmentDef(label=label, name=f"Segment {label}"))
        mask = self.labels == label
        count = int(np.count_nonzero(mask))
        stats = SegmentStats(label=label, name=seg.name, voxel_count=count)
        if count == 0:
            return stats

        spacing_row = float(getattr(geometry, 'spacing_row', 1.0) or 1.0)
        spacing_col = float(getattr(geometry, 'spacing_col', 1.0) or 1.0)
        spacing_slice = float(getattr(geometry, 'spacing_slice', 1.0) or 1.0)
        voxel_vol = float(
            getattr(geometry, "voxel_volume_mm3", spacing_row * spacing_col * spacing_slice)
            if geometry is not None else spacing_row * spacing_col * spacing_slice
        )
        stats.volume_mm3 = float(count * voxel_vol)
        stats.volume_cm3 = stats.volume_mm3 / 1000.0

        zz, yy, xx = np.where(mask)
        z0, z1 = int(zz.min()), int(zz.max())
        y0, y1 = int(yy.min()), int(yy.max())
        x0, x1 = int(xx.min()), int(xx.max())
        stats.bbox_min_zyx = [z0, y0, x0]
        stats.bbox_max_zyx = [z1, y1, x1]
        stats.bbox_size_mm_zyx = [
            float((z1 - z0 + 1) * spacing_slice),
            float((y1 - y0 + 1) * spacing_row),
            float((x1 - x0 + 1) * spacing_col),
        ]
        cz, cy, cx = float(zz.mean()), float(yy.mean()), float(xx.mean())
        stats.centroid_zyx = [cz, cy, cx]
        if geometry is not None:
            try:
                p = geometry.voxel_to_patient(cz, cy, cx)
                stats.centroid_patient_xyz = [float(p[0]), float(p[1]), float(p[2])]
            except Exception:
                stats.centroid_patient_xyz = None

        # Surface area via marching cubes (approximate)
        if measure is not None:
            try:
                # pad to avoid edge artifacts
                m = mask.astype(np.uint8)
                pad = np.pad(m, 1, mode='constant', constant_values=0)
                verts, faces, _, _ = measure.marching_cubes(pad, level=0.5, spacing=(spacing_slice, spacing_row, spacing_col))
                if geometry is not None:
                    # The marching-cubes vertices are in local (z,y,x) mm.
                    # Map them through the full direction basis so tilted/sheared
                    # slice steps contribute to the physical surface area.
                    basis_zyx = np.column_stack([
                        np.asarray(geometry.slice_dir, dtype=np.float64),
                        np.asarray(geometry.col_dir, dtype=np.float64),
                        np.asarray(geometry.row_dir, dtype=np.float64),
                    ])
                    verts = verts @ basis_zyx.T
                # triangle areas
                v0 = verts[faces[:, 0]]
                v1 = verts[faces[:, 1]]
                v2 = verts[faces[:, 2]]
                areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) * 0.5
                stats.surface_area_mm2 = float(np.sum(areas))
            except Exception:
                stats.surface_area_mm2 = None

        if volume_zyx is not None:
            vals = np.asarray(volume_zyx)[mask].astype(np.float64)
            if vals.size:
                stats.intensity_min = float(vals.min())
                stats.intensity_max = float(vals.max())
                stats.intensity_mean = float(vals.mean())
                stats.intensity_std = float(vals.std())

        return stats

    def all_stats(self, volume_zyx: Optional[np.ndarray] = None, geometry=None) -> list[SegmentStats]:
        return [self.stats_for_label(label, volume_zyx=volume_zyx, geometry=geometry) for label in sorted(self.segments.keys())]

    def to_metadata(self) -> dict:
        return {
            "version": 1,
            "shape_zyx": list(self.shape),
            "active_label": self.active_label,
            "segments": [asdict(s) for s in self.segments.values()],
        }

    def save_mask_npy(self, path: str | Path) -> None:
        np.save(str(path), self.labels)

    def save_metadata_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_metadata(), indent=2), encoding="utf-8")

    def save_stats_json(self, path: str | Path, volume_zyx=None, geometry=None) -> None:
        stats = [asdict(s) for s in self.all_stats(volume_zyx=volume_zyx, geometry=geometry)]
        Path(path).write_text(json.dumps({"segments": stats}, indent=2), encoding="utf-8")

    @classmethod
    def load_from_files(cls, mask_path: str | Path, metadata_path: str | Path | None = None) -> "SegmentationModel":
        labels = np.load(str(mask_path))
        model = cls(labels.shape)
        model.labels = labels.astype(np.uint8)
        if metadata_path and Path(metadata_path).exists():
            data = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
            segs = {}
            for item in data.get("segments", []) or []:
                seg = SegmentDef(**{k: v for k, v in item.items() if k in SegmentDef.__dataclass_fields__})
                segs[int(seg.label)] = seg
            if segs:
                model.segments = segs
            model.active_label = int(data.get("active_label", next(iter(model.segments.keys()), 1)))
        else:
            # infer segments from labels
            found = [int(v) for v in np.unique(model.labels) if int(v) != 0]
            if found:
                model.segments = {v: SegmentDef(label=v, name=f"Segment {v}", color=_default_color(v)) for v in found}
                model.active_label = found[0]
        return model


def _default_color(label: int) -> str:
    palette = [
        "#3ddc97", "#ff6b6b", "#4ea1ff", "#f2c45c", "#b388ff",
        "#35d0d6", "#ff9f43", "#7bed9f", "#70a1ff", "#ffa502",
    ]
    return palette[(int(label) - 1) % len(palette)]


def export_labelmap_nifti_like_npz(path: str | Path, labels: np.ndarray, geometry=None, metadata: dict | None = None) -> None:
    """Export a lightweight NIfTI-like bundle without nibabel dependency.

    Writes .npz containing labels + spacing/origin/direction metadata.
    """
    meta = metadata or {}
    spacing = [1.0, 1.0, 1.0]
    origin = [0.0, 0.0, 0.0]
    direction = np.eye(3).astype(np.float64)
    if geometry is not None:
        spacing = [float(geometry.spacing_col), float(geometry.spacing_row), float(geometry.spacing_slice)]
        origin = [float(geometry.origin[0]), float(geometry.origin[1]), float(geometry.origin[2])]
        direction = np.column_stack([geometry.row_dir, geometry.col_dir, geometry.slice_dir]).astype(np.float64)
    np.savez_compressed(
        str(path),
        labels=np.asarray(labels),
        spacing_xyz_mm=np.array(spacing, dtype=np.float64),
        origin_lps_mm=np.array(origin, dtype=np.float64),
        direction=np.array(direction, dtype=np.float64),
        metadata_json=np.array(json.dumps(meta)),
    )


def export_surface_mesh_stl(path: str | Path, mask_zyx: np.ndarray, geometry=None) -> dict:
    """Export binary STL for a binary mask. Returns info dict."""
    verts, faces = _mask_to_mesh(mask_zyx, geometry=geometry)
    tri_count = faces.shape[0]
    with open(path, 'wb') as f:
        header = b'MedView STL export'.ljust(80, b' ')
        f.write(header)
        f.write(np.uint32(tri_count).tobytes())
        for face in faces:
            v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
            n = np.cross(v1 - v0, v2 - v0)
            ln = float(np.linalg.norm(n))
            n = n / ln if ln > 1e-8 else np.array([0.0, 0.0, 1.0])
            f.write(np.asarray(n, dtype=np.float32).tobytes())
            f.write(np.asarray(v0, dtype=np.float32).tobytes())
            f.write(np.asarray(v1, dtype=np.float32).tobytes())
            f.write(np.asarray(v2, dtype=np.float32).tobytes())
            f.write(np.uint16(0).tobytes())
    return {"triangles": int(tri_count), "vertices": int(verts.shape[0])}


def _mask_to_mesh(mask_zyx: np.ndarray, geometry=None):
    if measure is None:
        raise RuntimeError("scikit-image is required for surface mesh export (marching_cubes).")
    mask = np.asarray(mask_zyx) > 0
    if mask.ndim != 3 or not np.any(mask):
        raise ValueError("Mask is empty or not 3D")
    spacing_row = float(getattr(geometry, 'spacing_row', 1.0) or 1.0)
    spacing_col = float(getattr(geometry, 'spacing_col', 1.0) or 1.0)
    spacing_slice = float(getattr(geometry, 'spacing_slice', 1.0) or 1.0)
    pad = np.pad(mask.astype(np.uint8), 1, mode='constant', constant_values=0)
    verts, faces, _, _ = measure.marching_cubes(pad, level=0.5, spacing=(spacing_slice, spacing_row, spacing_col))
    verts = verts - np.array([spacing_slice, spacing_row, spacing_col])
    if geometry is not None:
        z_idx = verts[:, 0] / max(spacing_slice, 1e-8)
        y_idx = verts[:, 1] / max(spacing_row, 1e-8)
        x_idx = verts[:, 2] / max(spacing_col, 1e-8)
        pts = (
            geometry.origin.reshape(1, 3)
            + x_idx.reshape(-1, 1) * (geometry.row_dir.reshape(1, 3) * spacing_col)
            + y_idx.reshape(-1, 1) * (geometry.col_dir.reshape(1, 3) * spacing_row)
            + z_idx.reshape(-1, 1) * (geometry.slice_dir.reshape(1, 3) * spacing_slice)
        )
        verts = pts
    return verts, faces


def export_surface_mesh_obj(path: str | Path, mask_zyx: np.ndarray, geometry=None) -> dict:
    verts, faces = _mask_to_mesh(mask_zyx, geometry=geometry)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# MedView OBJ export\n')
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            a, b, c = face[0] + 1, face[1] + 1, face[2] + 1
            f.write(f"f {a} {b} {c}\n")
    return {"triangles": int(faces.shape[0]), "vertices": int(verts.shape[0])}


def export_surface_mesh_ply(path: str | Path, mask_zyx: np.ndarray, geometry=None) -> dict:
    verts, faces = _mask_to_mesh(mask_zyx, geometry=geometry)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for v in verts:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
    return {"triangles": int(faces.shape[0]), "vertices": int(verts.shape[0])}


def export_surface_mesh_vtk(path: str | Path, mask_zyx: np.ndarray, geometry=None) -> dict:
    verts, faces = _mask_to_mesh(mask_zyx, geometry=geometry)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# vtk DataFile Version 3.0\nMedView surface export\nASCII\nDATASET POLYDATA\n')
        f.write(f'POINTS {len(verts)} float\n')
        for v in verts:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        f.write(f'POLYGONS {len(faces)} {len(faces) * 4}\n')
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
    return {"triangles": int(faces.shape[0]), "vertices": int(verts.shape[0])}
