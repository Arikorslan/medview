"""Independent segmentation records, using existing MedView IO and geometry.

Import/reconstruction can be expensive and must be called from a worker when
used by the GUI. Grid equality is a geometric check, never evidence that two
files originate from the same patient or study.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..organ_reconstruction import PatientGrid, grid_from_nifti_metadata, grids_match
from ..threejs_mesh_service import MeshBuildOptions, OrganMeshAsset, _load_nifti_lps, build_organ_glb


@dataclass(frozen=True, slots=True)
class SegmentationRecord:
    id: str
    name: str
    category: str
    source_path: str
    label_value: int
    source_volume_id: str | None
    grid: PatientGrid
    mask_zyx: np.ndarray = field(repr=False, compare=False)
    metadata: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


class SegmentationRegistry:
    """Own immutable binary snapshots and derived GLB associations by stable ID."""

    def __init__(self) -> None:
        self._records: dict[str, SegmentationRecord] = {}
        self._meshes: dict[str, OrganMeshAsset] = {}

    def list_records(self) -> tuple[SegmentationRecord, ...]:
        return tuple(self._records.values())

    def get(self, segmentation_id: str) -> SegmentationRecord:
        return self._records[segmentation_id]

    def remove(self, segmentation_id: str) -> None:
        del self._records[segmentation_id]
        self._meshes.pop(segmentation_id, None)

    def mesh(self, segmentation_id: str) -> OrganMeshAsset | None:
        return self._meshes.get(segmentation_id)

    def import_mask(
        self, path: str | Path, *, segmentation_id: str, name: str,
        label_value: int | None = None, category: str = "Other",
        source_volume_id: str | None = None, reference_grid: PatientGrid | None = None,
        allow_geometry_warnings: bool = False,
    ) -> SegmentationRecord:
        """Import a single label from a NIfTI/NRRD volume without modifying it.

        Multiple foreground labels require an explicit label value. NIfTI spatial
        ambiguity blocks import unless deliberately acknowledged. A reference
        grid, when supplied, must match exactly within the shared grid tolerance;
        this does not verify study identity or actual image/segmentation alignment.
        """
        key = str(segmentation_id).strip()
        if not key or key in self._records:
            raise ValueError("Segmentation ID must be non-empty and unique")
        source = Path(path).expanduser().resolve()
        lower = source.name.lower()
        if lower.endswith((".nii", ".nii.gz")):
            volume, grid, metadata = _load_nifti_lps(source)
        elif lower.endswith((".nrrd", ".nhdr")):
            from ..io.nrrd_io import load_nrrd
            volume, metadata = load_nrrd(source)
            grid = grid_from_nifti_metadata(metadata, volume.shape)
        else:
            raise ValueError("Supported mask formats are NIfTI and NRRD")
        warnings = [str(metadata[k]) for k in (
            "qform_sform_warning", "orientation_warning", "spatial_unit_warning"
        ) if k in metadata]
        if warnings and not allow_geometry_warnings:
            raise ValueError("Ambiguous NIfTI geometry: " + " ".join(warnings))
        if reference_grid is not None and not grids_match(grid, reference_grid):
            raise ValueError("Segmentation grid does not match the reference CT grid")
        array = np.asarray(volume)
        if array.ndim != 3 or array.dtype.kind not in "buif":
            raise ValueError("Segmentation must be a three-dimensional numeric label volume")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("Segmentation contains non-finite labels")
        if np.any(array < 0) or (array.dtype.kind == "f" and np.any(array != np.floor(array))):
            raise ValueError("Segmentation labels must be non-negative integers")
        if label_value is None:
            labels = np.unique(array)
            foreground = labels[labels != 0]
            if len(foreground) != 1:
                raise ValueError("Select one explicit nonzero label from a multi-label or empty volume")
            selected = int(foreground[0])
        else:
            if isinstance(label_value, bool) or not isinstance(label_value, (int, np.integer)) or int(label_value) <= 0:
                raise ValueError("Label value must be a positive integer")
            selected = int(label_value)
        # An owned, read-only snapshot decouples this record from the source file
        # and mutable arrays held by other workspaces.
        mask = np.equal(array, selected)
        if not np.any(mask):
            raise ValueError(f"Label {selected} is empty or absent")
        mask.setflags(write=False)
        record = SegmentationRecord(
            id=key, name=str(name or key), category=str(category or "Other"),
            source_path=str(source), label_value=selected,
            source_volume_id=source_volume_id, grid=grid, mask_zyx=mask,
            metadata={**metadata, "geometry_warnings": warnings,
                      "reference_grid_matches": reference_grid is not None,
                      "study_identity_verified": False},
        )
        self._records[key] = record
        return record

    def reconstruct(
        self, segmentation_id: str, *, options: MeshBuildOptions | None = None,
        cache_dir: str | Path | None = None, progress=None,
    ) -> OrganMeshAsset:
        """Build a derived GLB; caller is responsible for running in a worker."""
        record = self.get(segmentation_id)
        # No global volume-preserving geometric scaling by default in 3DSRE.
        settings = options or MeshBuildOptions(preserve_volume=False, target_face_count=None)
        if settings.preserve_volume:
            raise ValueError(
                "3DSRE does not apply global volume-correction scaling; "
                "set preserve_volume=False."
            )
        # The experimental engine refuses decimation that breaks a previously
        # closed/winding-consistent surface, even when older viewers allow it.
        settings = replace(settings, reject_topology_regression=True)
        asset = build_organ_glb(
            record.mask_zyx, record.grid, organ_id=record.id, name=record.name,
            options=settings, cache_dir=cache_dir, progress=progress,
            input_metadata={**record.metadata, "source_label_value": record.label_value,
                            "source_volume_id": record.source_volume_id},
        )
        self._meshes[record.id] = asset
        return asset
