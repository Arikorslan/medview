"""DICOM SEG export/import.

Uses highdicom + pydicom when available. This is a best-effort implementation that
preserves source references and basic geometry metadata. It should be validated on
real clinical data/PACS before clinical use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np

# DICOM Segment Algorithm Type values (Coded Entry 0062,0008)
_ALGORITHM_TYPES = ("MANUAL", "SEMIAUTOMATIC", "AUTOMATIC")

# Default algorithm family (CID 7162) for each algorithm type when the caller
# does not supply one.
_DEFAULT_ALGORITHM_FAMILY = {
    "AUTOMATIC": "ArtificialIntelligence",
    "SEMIAUTOMATIC": "MorphologicalOperations",
}


def _normalize_segment_provenance(prov: Any) -> dict:
    """Normalize a per-segment provenance record to a full dict."""
    out = {
        "algorithm_type": "MANUAL",
        "name": "",
        "version": "",
        "source": "",
        "family": "",
        "parameters": {},
        "job_id": "",
        "model_id": "",
        "model_hash": "",
    }
    if isinstance(prov, str):
        # Allow a bare algorithm type string.
        prov = {"algorithm_type": prov}
    if not isinstance(prov, dict):
        return out
    at = str(prov.get("algorithm_type") or "MANUAL").upper().strip()
    if at not in _ALGORITHM_TYPES:
        # Treat unknown non-empty values conservatively as semiautomatic (never
        # silently downgrade algorithmic output to MANUAL).
        at = "SEMIAUTOMATIC" if at else "MANUAL"
    out["algorithm_type"] = at
    for key in ("name", "version", "source", "family", "job_id", "model_id", "model_hash"):
        try:
            v = prov.get(key)
            if v is not None:
                out[key] = str(v)
        except Exception:
            pass
    try:
        params = prov.get("parameters")
        if isinstance(params, dict):
            out["parameters"] = {str(k): str(v) for k, v in params.items() if v is not None}
    except Exception:
        pass
    return out


def _segment_algorithm_type_enum(hd, algorithm_type: str):
    """Map a provenance string to highdicom's SegmentAlgorithmTypeValues."""
    try:
        return hd.seg.SegmentAlgorithmTypeValues(str(algorithm_type or "MANUAL").upper())
    except Exception:
        return hd.seg.SegmentAlgorithmTypeValues.MANUAL


def _build_algorithm_identification(hd, codes, prov: dict):
    """Build an AlgorithmIdentificationSequence for non-manual segments.

    Returns None for MANUAL segments (highdicom forbids the sequence there).
    """
    if prov.get("algorithm_type") == "MANUAL":
        return None
    family_name = str(prov.get("family") or "").strip()
    default_family = _DEFAULT_ALGORITHM_FAMILY.get(prov.get("algorithm_type"), "ArtificialIntelligence")
    family = None
    for cand in (family_name, default_family):
        if not cand:
            continue
        try:
            family = getattr(codes.cid7162, cand)
            break
        except Exception:
            family = None
    if family is None:
        return None
    try:
        name = str(prov.get("name") or "MedView segmentation algorithm")
        version = str(prov.get("version") or "0.2.0")
        source = str(prov.get("source") or "MedView")
        params = dict(prov.get("parameters") or {})
        if prov.get("model_id"):
            params.setdefault("model_id", str(prov["model_id"]))
        if prov.get("model_hash"):
            params.setdefault("model_hash", str(prov["model_hash"]))
        if prov.get("job_id"):
            params.setdefault("job_id", str(prov["job_id"]))
        return hd.AlgorithmIdentificationSequence(
            name=name,
            version=version,
            family=family,
            source=source or None,
            parameters=params or None,
        )
    except Exception:
        return None


def _describe_segment_provenance(label_val: int, name: str, prov: dict) -> str:
    """One-line provenance summary for DerivationDescription."""
    try:
        at = prov.get("algorithm_type", "MANUAL")
        parts = [f"Segment {label_val} '{name}': {at}"]
        if at != "MANUAL":
            algo_bits = []
            if prov.get("name"):
                algo_bits.append(str(prov["name"]))
            if prov.get("version"):
                algo_bits.append("v" + str(prov["version"]))
            if prov.get("model_id"):
                algo_bits.append(f"model={prov['model_id']}")
            if prov.get("job_id"):
                algo_bits.append(f"job={prov['job_id']}")
            if prov.get("model_hash"):
                algo_bits.append(f"hash={prov['model_hash']}")
            if algo_bits:
                parts.append("(" + ", ".join(algo_bits) + ")")
        return " ".join(parts)
    except Exception:
        return ""


def export_dicom_seg(
    path: str | Path,
    labels_zyx: np.ndarray,
    *,
    source_datasets: list[Any],
    label_map: dict[int, str] | None = None,
    geometry: Any | None = None,
    resampled: bool = False,
    series_description: str = "MedView Segmentation",
    provenance: dict[int, dict] | None = None,
) -> str:
    """Export a 3D labelmap as DICOM SEG.

    For an unresampled volume, `source_datasets` should be pydicom Datasets (or
    objects with `.dataset`) in the same slice order as `labels_zyx` axis 0. For
    a resampled volume, pass the original source datasets, the output
    ``VolumeGeometry``, and ``resampled=True``; the SEG is written with its own
    regular patient-space geometry while retaining references to the originals.

    ``provenance`` maps a label value (the value stored in ``labels_zyx``) to a
    provenance record, recorded per segment in the DICOM SEG:

    - ``algorithm_type``: ``"MANUAL"``, ``"SEMIAUTOMATIC"`` or ``"AUTOMATIC"``
      (Segment Algorithm Type 0062,0008). Defaults to ``"MANUAL"``.
    - ``name`` / ``version`` / ``source`` / ``family`` / ``parameters``: used to
      build the ``AlgorithmIdentificationSequence`` (required for non-MANUAL
      segments). ``family`` is a CID 7162 keyword (e.g. ``ArtificialIntelligence``,
      ``MorphologicalOperations``); unknown values fall back to an appropriate
      default for the algorithm type.
    - ``job_id`` / ``model_id`` / ``model_hash``: optional free-form identifiers,
      written into the SEG ``DerivationDescription`` for auditability.

    Masks imported from an AI model must be recorded as ``AUTOMATIC`` (with the
    model name/version) so the export never presents algorithmic output as
    manual contours.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels_zyx)
    if labels.ndim != 3:
        raise ValueError(f"Expected 3D labels (z,y,x), got shape {labels.shape}")

    try:
        import highdicom as hd  # type: ignore
        from pydicom.sr.codedict import codes  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "DICOM SEG export requires 'highdicom' and 'pydicom'. "
            f"Install them in the environment (pip install highdicom pydicom). Original error: {e}"
        ) from e

    # Normalize source datasets
    src = []
    for item in source_datasets:
        ds = getattr(item, "dataset", item)
        src.append(ds)
    if not src:
        raise ValueError("source_datasets is required for DICOM SEG export")
    if not resampled and len(src) != labels.shape[0]:
        # On an unresampled volume, source frames must correspond 1:1 to Z.
        raise ValueError(
            f"Source slice count ({len(src)}) does not match label volume Z ({labels.shape[0]}). "
            "Provide one source dataset per slice in the same order as the label volume."
        )

    # Build segment descriptions for labels present.
    present = [int(v) for v in np.unique(labels) if int(v) != 0]
    if not present:
        present = [1]
    label_map = label_map or {}
    provenance = provenance or {}

    segment_descriptions = []
    provenance_summary = []
    algorithm_types_seen = []
    for i, label_val in enumerate(present, start=1):
        name = label_map.get(label_val, f"Segment {label_val}")
        # Generic category/type; users should refine for clinical use.
        try:
            category = codes.SCT.Tissue
        except Exception:
            category = hd.sr.CodedConcept("85756007", "SCT", "Tissue")
        try:
            seg_type = codes.SCT.Tissue
        except Exception:
            seg_type = hd.sr.CodedConcept("85756007", "SCT", "Tissue")
        prov = _normalize_segment_provenance(provenance.get(label_val) or provenance.get(str(label_val)))
        algo_type = _segment_algorithm_type_enum(hd, prov["algorithm_type"])
        algorithm_types_seen.append(prov["algorithm_type"])
        algo_id = _build_algorithm_identification(hd, codes, prov)
        kwargs = dict(
            segment_number=i,
            segment_label=str(name)[:64],
            segmented_property_category=category,
            segmented_property_type=seg_type,
            algorithm_type=algo_type,
        )
        if algo_id is not None:
            kwargs["algorithm_identification"] = algo_id
        segment_descriptions.append(hd.seg.SegmentDescription(**kwargs))
        provenance_summary.append(_describe_segment_provenance(label_val, name, prov))

    # Provenance/derivation text on the SEG instance (audit trail for AI output).
    derivation_description = ""
    try:
        derivation_description = "; ".join(
            s for s in provenance_summary if s
        )[:1024]
    except Exception:
        derivation_description = ""

    pixel_payload = _segment_pixel_payload(labels, present)

    # highdicom expects pixel_array shaped (slices, rows, cols, segments?) depending on version;
    # use Segmentation constructor with omit_empty_frames=False for simplicity.
    # ContentDescription is VR LO (max 64 chars): keep a short summary there and
    # the full per-segment provenance in DerivationDescription (VR LT).
    content_description = None
    try:
        ats = sorted(set(algorithm_types_seen))
        content_description = (f"MedView seg ({len(present)}): " + ",".join(ats))[:64]
    except Exception:
        content_description = None
    segmentation_sources = src
    further_sources = None
    if resampled:
        if geometry is None:
            raise ValueError("Resampled DICOM SEG export requires the output VolumeGeometry.")
        if tuple(int(value) for value in getattr(geometry, "shape", ())) != tuple(labels.shape):
            raise ValueError("Output geometry shape does not match the resampled segmentation mask.")
        unique_sources = []
        seen_source_keys = set()
        for dataset in src:
            source_uid = str(getattr(dataset, "SOPInstanceUID", "") or "")
            key = ("sop", source_uid) if source_uid else ("object", id(dataset))
            if key not in seen_source_keys:
                seen_source_keys.add(key)
                unique_sources.append(dataset)
        if not unique_sources:
            raise ValueError("No original source DICOM instances are available for DICOM SEG export.")
        frame_of_reference_uid = str(
            getattr(unique_sources[0], "FrameOfReferenceUID", "") or ""
        )
        if not frame_of_reference_uid:
            raise ValueError(
                "Cannot export a resampled DICOM SEG without a source FrameOfReferenceUID."
            )
        study_uid = str(getattr(unique_sources[0], "StudyInstanceUID", "") or "")
        for dataset in unique_sources:
            if str(getattr(dataset, "FrameOfReferenceUID", "") or "") != frame_of_reference_uid:
                raise ValueError("Original source DICOMs do not share a FrameOfReferenceUID.")
            if str(getattr(dataset, "StudyInstanceUID", "") or "") != study_uid:
                raise ValueError("Original source DICOMs do not belong to the same study.")

        try:
            origin = np.asarray(geometry.origin, dtype=np.float64).reshape(3)
            row_dir = np.asarray(geometry.row_dir, dtype=np.float64).reshape(3)
            col_dir = np.asarray(geometry.col_dir, dtype=np.float64).reshape(3)
            slice_dir = np.asarray(geometry.slice_dir, dtype=np.float64).reshape(3)
            spacing_row = float(geometry.spacing_row)
            spacing_col = float(geometry.spacing_col)
            spacing_slice = float(geometry.spacing_slice)
        except Exception as exc:
            raise ValueError("Resampled DICOM SEG export needs a complete patient-space geometry.") from exc
        affine = np.eye(4, dtype=np.float64)
        # highdicom.Volume indices are ordered (slice, row, column), matching
        # the NumPy label array (z, y, x).
        affine[:3, 0] = slice_dir * spacing_slice
        affine[:3, 1] = col_dir * spacing_row
        affine[:3, 2] = row_dir * spacing_col
        affine[:3, 3] = origin
        basis = affine[:3, :3]
        axis_lengths = np.linalg.norm(basis, axis=0)
        if np.any(~np.isfinite(axis_lengths)) or np.any(axis_lengths <= 1e-8):
            raise ValueError("Resampled volume geometry has invalid axis spacing.")
        unit_basis = basis / axis_lengths
        if not np.allclose(unit_basis.T @ unit_basis, np.eye(3), atol=1e-4):
            raise ValueError("DICOM SEG export requires an orthogonal regular output grid.")
        try:
            pixel_payload = hd.Volume(
                array=pixel_payload,
                affine=affine,
                coordinate_system=hd.CoordinateSystemNames.PATIENT,
                frame_of_reference_uid=frame_of_reference_uid,
                channels={"SegmentNumber": list(range(1, len(present) + 1))},
            )
        except Exception as exc:
            raise ValueError(f"Unable to encode the resampled patient-space grid: {exc}") from exc
        # A Volume supplies the SEG's own plane geometry. Keep one original
        # image as the spatial reference and list the full original stack as
        # further sources so no derived grid replaces the source DICOM records.
        segmentation_sources = [unique_sources[0]]
        further_sources = unique_sources[1:] or None

    try:
        seg = hd.seg.Segmentation(
            source_images=segmentation_sources,
            pixel_array=pixel_payload,
            segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
            segment_descriptions=segment_descriptions,
            series_instance_uid=hd.UID(),
            series_number=999,
            sop_instance_uid=hd.UID(),
            instance_number=1,
            manufacturer="MedView",
            manufacturer_model_name="MedView DICOM Viewer",
            software_versions="0.2.0",
            device_serial_number="0000",
            series_description=series_description,
            content_description=content_description,
            omit_empty_frames=False,
            further_source_images=further_sources,
        )
        _attach_derivation_description(seg, derivation_description)
        seg.save_as(str(path))
        return str(path)
    except Exception as e:
        if resampled:
            raise RuntimeError(
                "Unable to export a resampled DICOM SEG on its patient-space grid. "
                f"Original source references were retained; highdicom reported: {e}"
            ) from e
        # Fallback: try older API shape (frames, rows, cols)
        try:
            # One segment only fallback
            if len(present) == 1:
                pixel_array = (labels == present[0]).astype(np.uint8)
            else:
                # merge into labeled single mask is not standards-correct for BINARY multi-segment;
                # raise the original error for clarity.
                raise e
            seg = hd.seg.Segmentation(
                source_images=src,
                pixel_array=pixel_array,
                segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
                segment_descriptions=[segment_descriptions[0]],
                series_instance_uid=hd.UID(),
                series_number=999,
                sop_instance_uid=hd.UID(),
                instance_number=1,
                manufacturer="MedView",
                manufacturer_model_name="MedView DICOM Viewer",
                software_versions="0.2.0",
                device_serial_number="0000",
                series_description=series_description,
                content_description=content_description,
            )
            _attach_derivation_description(seg, derivation_description)
            seg.save_as(str(path))
            return str(path)
        except Exception:
            raise


def _segment_pixel_payload(labels_zyx: np.ndarray, present: Sequence[int]) -> np.ndarray:
    """Build the highdicom pixel payload as (slice, row, column, segment).

    Constructed directly in its final layout instead of the previous
    ``np.moveaxis(mask_4d, 0, -1).astype(np.uint8)`` sequence, which held *two*
    full multi-segment volumes at once: ``moveaxis`` returns a view, and
    ``astype`` copies even when the dtype already matches. At TotalSegmentator
    scale (100+ structures over a 512^2 x 400 CT) that was a ~24 GB peak - a
    guaranteed OOM, since every non-empty label becomes a segment.

    Filling one channel at a time keeps the peak at ``(segments + 1) x volume``
    (the comparison scratch is 1 byte/voxel and is reused). The result is
    byte-identical to the old arrangement:
    ``payload[z, y, x, idx] == (labels[z, y, x] == present[idx])``.
    """
    payload_shape = (*labels_zyx.shape, len(present))
    payload = np.zeros(payload_shape, dtype=np.uint8)
    for idx, label_val in enumerate(present):
        payload[..., idx] = labels_zyx == label_val
    return payload


def _attach_derivation_description(seg, text: str) -> None:
    """Record the provenance summary in DerivationDescription (0008,2111)."""
    if not text:
        return
    try:
        seg.DerivationDescription = str(text)[:1024]
    except Exception:
        pass


def _safe_float_list(v, n=None):
    try:
        out = [float(x) for x in list(v)]
        if n is not None and len(out) != n:
            return None
        return out
    except Exception:
        return None


def import_dicom_seg(path: str | Path) -> dict[str, Any]:
    """Import DICOM SEG. Returns dict with label volume and metadata.

    Note: mapping SEG frames back to an arbitrary source volume requires matching
    referenced SOP Instance UIDs / frame positions. This function returns the raw
    pixel array and metadata; caller can map to volume.
    """
    path = Path(path)
    try:
        import pydicom  # type: ignore
        import highdicom as hd  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "DICOM SEG import requires 'highdicom' and 'pydicom'. "
            f"Install them in the environment. Original error: {e}"
        ) from e

    ds = pydicom.dcmread(str(path))
    seg = hd.seg.Segmentation.from_dataset(ds)
    # pixel array shape depends; usually (frames, rows, cols) for BINARY
    arr = np.asarray(seg.pixel_array)
    seg_seq = list(getattr(ds, "SegmentSequence", None) or [])
    num_segments = len(seg_seq) if seg_seq else int(getattr(seg, 'number_of_segments', 1) or 1)
    meta = {
        "format": "dicom_seg",
        "path": str(path),
        "num_segments": num_segments,
        "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "cols": int(getattr(ds, "Columns", 0) or 0),
        "number_of_frames": int(getattr(ds, "NumberOfFrames", 0) or 0),
        "segments": [],
        "frame_mapping": [],
    }
    # Segment metadata + provenance from the SEG's SegmentSequence
    # (highdicom 0.29's from_dataset() object does not expose the list directly).
    try:
        for sd in seg_seq:
            entry: dict[str, Any] = {
                "segment_number": int(getattr(sd, "SegmentNumber", 0) or 0),
                "segment_label": str(getattr(sd, "SegmentLabel", "") or ""),
            }
            alg_type = getattr(sd, "SegmentAlgorithmType", None)
            if alg_type is not None:
                entry["algorithm_type"] = str(alg_type)
            alg_name = getattr(sd, "SegmentAlgorithmName", None)
            if alg_name:
                entry["algorithm_name"] = str(alg_name)
            try:
                aid = getattr(sd, "SegmentationAlgorithmIdentificationSequence", None)
                if aid:
                    item = aid[0]
                    ident = {
                        "name": str(getattr(item, "AlgorithmName", "") or ""),
                        "version": str(getattr(item, "AlgorithmVersion", "") or ""),
                        "source": str(getattr(item, "AlgorithmSource", "") or ""),
                        "parameters": str(getattr(item, "AlgorithmParameters", "") or ""),
                    }
                    fam = getattr(item, "AlgorithmFamilyCodeSequence", None)
                    if fam:
                        ident["family"] = str(getattr(fam[0], "CodeMeaning", "") or "")
                    entry["algorithm_identification"] = ident
            except Exception:
                pass
            meta["segments"].append(entry)
    except Exception:
        pass

    # Best-effort per-frame mapping metadata (referenced SOP/position/segment).
    try:
        frames = list(getattr(ds, "PerFrameFunctionalGroupsSequence", []) or [])
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        shared_item = shared[0] if shared and len(shared) > 0 else None
        shared_ori = None
        shared_pos = None
        shared_spacing = None
        try:
            if shared_item is not None and hasattr(shared_item, "PlaneOrientationSequence") and shared_item.PlaneOrientationSequence:
                shared_ori = _safe_float_list(shared_item.PlaneOrientationSequence[0].ImageOrientationPatient, 6)
        except Exception:
            shared_ori = None
        try:
            if shared_item is not None and hasattr(shared_item, "PlanePositionSequence") and shared_item.PlanePositionSequence:
                shared_pos = _safe_float_list(shared_item.PlanePositionSequence[0].ImagePositionPatient, 3)
        except Exception:
            shared_pos = None
        try:
            if shared_item is not None and hasattr(shared_item, "PixelMeasuresSequence") and shared_item.PixelMeasuresSequence:
                shared_spacing = _safe_float_list(shared_item.PixelMeasuresSequence[0].PixelSpacing, 2)
        except Exception:
            shared_spacing = None
        meta["pixel_spacing"] = shared_spacing

        for i, fr in enumerate(frames):
            entry: dict[str, Any] = {"frame_index": i}
            # Segment identification
            try:
                if hasattr(fr, "SegmentIdentificationSequence") and fr.SegmentIdentificationSequence:
                    entry["segment_number"] = int(getattr(fr.SegmentIdentificationSequence[0], "ReferencedSegmentNumber", 0) or 0)
            except Exception:
                pass
            # Referenced source instance/frame
            try:
                if hasattr(fr, "DerivationImageSequence") and fr.DerivationImageSequence:
                    deriv = fr.DerivationImageSequence[0]
                    if hasattr(deriv, "SourceImageSequence") and deriv.SourceImageSequence:
                        src = deriv.SourceImageSequence[0]
                        entry["referenced_sop_instance_uid"] = str(getattr(src, "ReferencedSOPInstanceUID", "") or "")
                        try:
                            ref_frames = getattr(src, "ReferencedFrameNumber", None)
                            if ref_frames is not None:
                                # may be IS or list
                                if isinstance(ref_frames, (list, tuple)):
                                    entry["referenced_frame_numbers"] = [int(x) for x in ref_frames]
                                else:
                                    entry["referenced_frame_numbers"] = [int(ref_frames)]
                        except Exception:
                            pass
            except Exception:
                pass
            # Pixel spacing, plane position, and orientation
            try:
                measures = getattr(fr, "PixelMeasuresSequence", None)
                spacing = None
                if measures:
                    spacing = _safe_float_list(measures[0].PixelSpacing, 2)
                if spacing is None:
                    spacing = shared_spacing
                if spacing is not None:
                    entry["pixel_spacing"] = spacing
            except Exception:
                pass
            try:
                pos = None
                ori = None
                if hasattr(fr, "PlanePositionSequence") and fr.PlanePositionSequence:
                    pos = _safe_float_list(fr.PlanePositionSequence[0].ImagePositionPatient, 3)
                if hasattr(fr, "PlaneOrientationSequence") and fr.PlaneOrientationSequence:
                    ori = _safe_float_list(fr.PlaneOrientationSequence[0].ImageOrientationPatient, 6)
                if pos is None:
                    pos = shared_pos
                if ori is None:
                    ori = shared_ori
                if pos is not None:
                    entry["image_position_patient"] = pos
                if ori is not None:
                    entry["image_orientation_patient"] = ori
            except Exception:
                pass
            meta["frame_mapping"].append(entry)
    except Exception:
        # Keep import usable even if frame mapping extraction fails.
        pass

    return {"pixel_array": arr, "meta": meta, "dataset": ds}


def _resample_segmentation_volume_to_geometry(
    seg_result: dict[str, Any],
    volume_geometry: Any,
    volume_shape: tuple[int, int, int],
    volume_images: list[Any],
) -> tuple[np.ndarray | None, str | None, bool]:
    """Use DICOM SEG patient-space geometry to map labels to the active grid.

    Returns (labels, error, did_resample). The source SEG may be irregularly
    spaced; highdicom constructs a spatial volume when possible and inserts
    omitted empty planes before nearest-neighbour sampling onto the target.
    """
    try:
        import highdicom as hd  # type: ignore
        dataset = seg_result.get("dataset")
        if dataset is None:
            return None, "DICOM SEG metadata dataset is unavailable.", False
        target_shape = tuple(int(value) for value in volume_shape)
        if tuple(int(value) for value in getattr(volume_geometry, "shape", ())) != target_shape:
            return None, "Target geometry shape does not match the active segmentation volume.", False
        seg_for = str(getattr(dataset, "FrameOfReferenceUID", "") or "")
        target_for = ""
        for image in volume_images or []:
            source_dataset = getattr(image, "dataset", None)
            target_for = str(getattr(source_dataset, "FrameOfReferenceUID", "") or "")
            if target_for:
                break
        if seg_for and target_for and seg_for != target_for:
            return None, "DICOM SEG FrameOfReferenceUID does not match the loaded source stack.", False

        segmentation = hd.seg.Segmentation.from_dataset(dataset)
        source_volume = segmentation.get_volume(
            combine_segments=True,
            relabel=False,
            skip_overlap_checks=True,
            allow_missing_positions=True,
            dtype=np.uint16,
        )
        source_labels = np.asarray(source_volume.array)
        if source_labels.ndim != 3:
            return None, f"DICOM SEG spatial label volume has unsupported shape {source_labels.shape}.", False
        source_affine = np.asarray(source_volume.affine, dtype=np.float64)
        if source_affine.shape != (4, 4) or not np.all(np.isfinite(source_affine)):
            return None, "DICOM SEG patient-space affine is invalid.", False
        try:
            inverse = np.linalg.inv(source_affine)
        except np.linalg.LinAlgError:
            return None, "DICOM SEG patient-space affine is singular.", False

        origin = np.asarray(volume_geometry.origin, dtype=np.float64).reshape(3)
        axis_x = np.asarray(volume_geometry.row_dir, dtype=np.float64).reshape(3) * float(volume_geometry.spacing_col)
        axis_y = np.asarray(volume_geometry.col_dir, dtype=np.float64).reshape(3) * float(volume_geometry.spacing_row)
        axis_z = np.asarray(volume_geometry.slice_dir, dtype=np.float64).reshape(3) * float(volume_geometry.spacing_slice)
        nz, ny, nx = target_shape
        output = np.zeros(target_shape, dtype=np.uint16)
        x_index = np.arange(nx, dtype=np.float64)
        inside_count = 0
        for zi in range(nz):
            for row_start in range(0, ny, 32):
                row_end = min(ny, row_start + 32)
                y_index = np.arange(row_start, row_end, dtype=np.float64)
                yy, xx = np.meshgrid(y_index, x_index, indexing="ij")
                points = (
                    origin[:, None, None]
                    + axis_z[:, None, None] * float(zi)
                    + axis_y[:, None, None] * yy[None, :, :]
                    + axis_x[:, None, None] * xx[None, :, :]
                )
                flat_points = points.reshape(3, -1)
                source_indices = inverse[:3, :3] @ flat_points + inverse[:3, 3:4]
                nearest = np.rint(source_indices).astype(np.int64)
                source_z, source_y, source_x = nearest
                valid = (
                    (source_z >= 0) & (source_z < source_labels.shape[0])
                    & (source_y >= 0) & (source_y < source_labels.shape[1])
                    & (source_x >= 0) & (source_x < source_labels.shape[2])
                )
                inside_count += int(np.count_nonzero(valid))
                flat_output = output[zi, row_start:row_end, :].reshape(-1)
                flat_output[valid] = source_labels[source_z[valid], source_y[valid], source_x[valid]]
        if inside_count == 0:
            return None, "DICOM SEG geometry does not overlap the loaded patient-space volume.", False
        return output, None, tuple(source_labels.shape) != target_shape or not np.allclose(
            source_affine, np.array([
                [axis_z[0], axis_y[0], axis_x[0], origin[0]],
                [axis_z[1], axis_y[1], axis_x[1], origin[1]],
                [axis_z[2], axis_y[2], axis_x[2], origin[2]],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64), rtol=1e-4, atol=1e-4
        )
    except Exception as exc:
        return None, f"Unable to construct/map DICOM SEG patient-space volume: {exc}", False


def map_dicom_seg_to_volume(
    seg_result: dict[str, Any],
    volume_images: list[Any],
    volume_shape: tuple[int, int, int],
    *,
    volume_geometry: Any | None = None,
    allow_source_index_mapping: bool = True,
) -> dict[str, Any]:
    """Best-effort map a DICOM SEG pixel array to a target volume labelmap.

    Returns:
      {
        'labels': np.ndarray (z,y,x) uint16 or None,
        'report': dict with mapping details/warnings,
      }
    """
    arr = np.asarray(seg_result.get('pixel_array'))
    meta = dict(seg_result.get('meta') or {})
    frames_meta = list(meta.get('frame_mapping') or [])
    zdim, ydim, xdim = [int(v) for v in volume_shape]
    report: dict[str, Any] = {
        'format': 'dicom_seg',
        'mapped': False,
        'mapping_mode': 'none',
        'warnings': [],
        'notes': [],
        'frames_total': int(arr.shape[0]) if arr.ndim >= 3 else 0,
        'frames_mapped': 0,
        'frames_unmapped': 0,
        'segments': list(meta.get('segments') or []),
        'sop_matches': 0,
        'position_matches': 0,
        'unmapped_frame_indices': [],
    }

    if volume_geometry is not None:
        labels, geometry_error, did_resample = _resample_segmentation_volume_to_geometry(
            seg_result, volume_geometry, volume_shape, volume_images
        )
        if labels is not None:
            report['mapped'] = True
            report['mapping_mode'] = (
                'patient_space_nearest_neighbor_resample'
                if did_resample else 'patient_space_geometry'
            )
            report['frames_mapped'] = report['frames_total']
            report['notes'].append(
                'Mapped SEG using its patient-space affine and nearest-neighbour label sampling.'
            )
            if did_resample:
                report['warnings'].append(
                    'DICOM SEG labels were resampled onto the loaded volume grid with nearest-neighbour interpolation.'
                )
            return {'labels': labels, 'report': report}
        if not allow_source_index_mapping:
            report['warnings'].append(
                geometry_error or "DICOM SEG could not be mapped to the active patient-space grid."
            )
            report['warnings'].append(
                'Source-frame index fallback was disabled because the loaded volume was resampled.'
            )
            return {'labels': None, 'report': report}
        if geometry_error:
            report['warnings'].append(
                f"Patient-space SEG mapping was unavailable: {geometry_error}"
            )

    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim not in (3, 4):
        report['warnings'].append(f'Unsupported DICOM SEG pixel array shape: {arr.shape}')
        return {'labels': None, 'report': report}

    # Build lookup by SOP Instance UID -> z index from volume images.
    sop_to_z: dict[str, int] = {}
    pos_to_z: list[tuple[tuple[float, float, float], int]] = []
    for i, img in enumerate(volume_images or []):
        try:
            sop = str(getattr(img, 'sop_instance_uid', '') or '')
            if sop:
                sop_to_z[sop] = i
        except Exception:
            pass
        # Position: DicomImage has no `image_position_patient` attribute.  Read
        # the per-frame position (multi-frame), then the dataset IPP, then a
        # SliceLocation-only fallback, mirroring the loader's precedence.
        pos = None
        try:
            fm = getattr(img, 'frame_meta', None) or {}
            if isinstance(fm, dict):
                fipp = fm.get('image_position_patient')
                if fipp is not None and len(fipp) >= 3:
                    pos = (float(fipp[0]), float(fipp[1]), float(fipp[2]))
        except Exception:
            pos = None
        if pos is None:
            try:
                ds = getattr(img, 'dataset', None)
                ipp = getattr(ds, 'ImagePositionPatient', None) if ds is not None else None
                if ipp is not None and len(ipp) >= 3:
                    # Multi-frame frames share the dataset-level IPP; only
                    # trust it for single-frame images.
                    if not int(getattr(img, 'frame_index', 0) or 0):
                        pos = (float(ipp[0]), float(ipp[1]), float(ipp[2]))
            except Exception:
                pos = None
        if pos is None:
            sl = getattr(img, 'slice_location', None)
            if sl is not None:
                try:
                    pos = (0.0, 0.0, float(sl))
                except Exception:
                    pos = None
        if pos is not None:
            pos_to_z.append((pos, i))

    def _match_pos(pos):
        if not pos_to_z or not pos or len(pos) != 3:
            return None
        # Exact/near match on position (mm). Tolerance small.
        best = None
        best_d = 1e9
        for p, zi in pos_to_z:
            d = ((p[0]-pos[0])**2 + (p[1]-pos[1])**2 + (p[2]-pos[2])**2) ** 0.5
            if d < best_d:
                best_d = d
                best = zi
        if best is not None and best_d <= 2.0:  # 2mm tolerance
            return best
        return None

    # Normalize to (frames, rows, cols, segments?) representation.
    # Common: (frames, rows, cols) for BINARY with PerFrameFunctionalGroupsSequence indicating segment.
    # Also handle (frames, rows, cols, segments) or (segments, frames, rows, cols) (some libs/shapes).
    seg_count = int(meta.get('num_segments') or 1)

    # Case A: (frames, rows, cols) binary frames with per-frame segment numbers.
    if arr.ndim == 3:
        nframes = arr.shape[0]
        # Determine mapping for each frame
        labels = np.zeros((zdim, ydim, xdim), dtype=np.uint16)
        mapped = 0
        unmapped = []
        mode = 'none'
        for fi in range(nframes):
            fm = frames_meta[fi] if fi < len(frames_meta) else {}
            seg_num = int(fm.get('segment_number') or 1)
            ref_sop = str(fm.get('referenced_sop_instance_uid') or '')
            z = None
            if ref_sop and ref_sop in sop_to_z:
                z = sop_to_z[ref_sop]
                report['sop_matches'] += 1
                mode = 'sop_instance_uid'
            elif fm.get('image_position_patient') is not None:
                z = _match_pos(fm.get('image_position_patient'))
                if z is not None:
                    report['position_matches'] += 1
                    if mode == 'none':
                        mode = 'image_position_patient'
            if z is None:
                # Fallback: if frame count == volume z count and no mapping metadata at all, assume direct order.
                if nframes == zdim and not frames_meta:
                    z = fi
                    mode = 'direct_frame_order_assumed'
                else:
                    unmapped.append(fi)
                    continue
            if not (0 <= z < zdim):
                unmapped.append(fi)
                continue
            frame = arr[fi]
            if frame.shape != (ydim, xdim):
                # try simple resize/crop is unsafe; report and skip
                report['warnings'].append(f'Frame {fi} shape {frame.shape} != volume slice shape {(ydim, xdim)}; skipped.')
                unmapped.append(fi)
                continue
            labels[z][frame > 0] = np.uint16(seg_num)
            mapped += 1
        report['frames_mapped'] = mapped
        report['frames_unmapped'] = len(unmapped)
        report['unmapped_frame_indices'] = unmapped[:50]
        report['mapping_mode'] = mode
        report['mapped'] = mapped > 0
        if unmapped:
            report['warnings'].append(f'{len(unmapped)} frame(s) could not be mapped to volume slices.')
        if mode == 'direct_frame_order_assumed':
            report['warnings'].append('No per-frame SOP/position mapping metadata found; assumed direct frame order matches volume slices. Verify geometry.')
        if mapped == 0:
            report['warnings'].append('No frames were mapped. Result may be unusable for this volume.')
        return {'labels': labels, 'report': report}

    # Case B: 4D array. Heuristics.
    if arr.ndim == 4:
        # (z, y, x, segments)
        if arr.shape[0] == zdim and arr.shape[1] == ydim and arr.shape[2] == xdim:
            labels = np.zeros((zdim, ydim, xdim), dtype=np.uint16)
            for si in range(arr.shape[3]):
                labels[arr[..., si] > 0] = np.uint16(si + 1)
            report['mapped'] = True
            report['mapping_mode'] = 'direct_zyx_segments'
            report['frames_mapped'] = zdim
            return {'labels': labels, 'report': report}
        # (segments, z, y, x)
        if arr.shape[0] <= max(seg_count, 32) and arr.shape[1] == zdim and arr.shape[2] == ydim and arr.shape[3] == xdim:
            labels = np.zeros((zdim, ydim, xdim), dtype=np.uint16)
            for si in range(arr.shape[0]):
                labels[arr[si] > 0] = np.uint16(si + 1)
            report['mapped'] = True
            report['mapping_mode'] = 'direct_segments_zyx'
            report['frames_mapped'] = zdim
            return {'labels': labels, 'report': report}
        # (frames, y, x, segments) - uncommon; try map frames by metadata
        if arr.shape[1] == ydim and arr.shape[2] == xdim and arr.shape[0] != zdim:
            nframes = arr.shape[0]
            labels = np.zeros((zdim, ydim, xdim), dtype=np.uint16)
            mapped = 0
            unmapped = []
            for fi in range(nframes):
                fm = frames_meta[fi] if fi < len(frames_meta) else {}
                ref_sop = str(fm.get('referenced_sop_instance_uid') or '')
                z = sop_to_z.get(ref_sop) if ref_sop else None
                if z is None and fm.get('image_position_patient') is not None:
                    z = _match_pos(fm.get('image_position_patient'))
                if z is None and nframes == zdim and not frames_meta:
                    z = fi
                if z is None or not (0 <= z < zdim):
                    unmapped.append(fi)
                    continue
                for si in range(arr.shape[3]):
                    labels[z][arr[fi, ..., si] > 0] = np.uint16(si + 1)
                mapped += 1
            report['mapped'] = mapped > 0
            report['mapping_mode'] = 'frames_by_metadata_segments'
            report['frames_mapped'] = mapped
            report['frames_unmapped'] = len(unmapped)
            report['unmapped_frame_indices'] = unmapped[:50]
            if unmapped:
                report['warnings'].append(f'{len(unmapped)} frame(s) could not be mapped to volume slices.')
            return {'labels': labels, 'report': report}

    report['warnings'].append(f'Could not map DICOM SEG shape {arr.shape} to volume shape {volume_shape}.')
    return {'labels': None, 'report': report}

