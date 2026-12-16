"""DICOM networking helpers (PACS) using pynetdicom.

Provides basic C-ECHO, C-FIND, and C-GET operations.
This module keeps dependencies optional: if pynetdicom is not installed,
functions raise a clear RuntimeError.
"""
from __future__ import annotations

import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class PacsConfig:
    calling_aet: str = "MEDVIEW"
    called_aet: str = "ANY-SCP"
    host: str = "127.0.0.1"
    port: int = 104
    # C-GET store directory
    download_dir: str = ""


@dataclass
class PacsResult:
    success: bool
    message: str
    datasets: list[dict[str, str]] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)


def _association_failure_message(config: PacsConfig, assoc) -> str:
    """Explain why an association was not established.

    pynetdicom reports every failure as ``is_established == False``; a refused
    TCP connection is very different from an AE title rejection, so probe the
    endpoint to give the user an actionable message.
    """
    host, port = config.host, int(config.port)
    try:
        probe = socket.create_connection((host, port), timeout=2.0)
        probe.close()
        reachable = True
        probe_error = ""
    except ConnectionRefusedError:
        reachable, probe_error = False, "connection refused"
    except socket.timeout:
        reachable, probe_error = False, "timed out"
    except OSError as exc:
        reachable, probe_error = False, str(exc)
    if not reachable:
        detail = f"Could not connect to {host}:{port} ({probe_error})."
        if probe_error == "connection refused":
            detail += (" No DICOM service is listening there - check the PACS server is running "
                       "and that the host/port are correct.")
        return detail
    if getattr(assoc, 'is_rejected', False):
        return f"Association rejected by {host}:{port} (AET={config.called_aet}). Check the called AE title is accepted."
    return f"No DICOM association with {host}:{port} could be established (AET={config.called_aet})."


def _require_pynetdicom():
    try:
        from pynetdicom import AE, evt  # noqa: F401
        from pydicom.dataset import Dataset  # noqa: F401
        return True
    except Exception as e:
        raise RuntimeError(
            "pynetdicom is required for PACS networking. Install it with:\n"
            "  pip install pynetdicom\n\n"
            f"Original import error: {e}"
        ) from e


def echo(config: PacsConfig, timeout: int = 5) -> PacsResult:
    """C-ECHO (verification)."""
    _require_pynetdicom()
    from pynetdicom import AE
    from pynetdicom.sop_class import Verification

    ae = AE(ae_title=config.calling_aet)
    ae.add_requested_context(Verification)
    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))
    try:
        status = assoc.send_c_echo()
        if status:
            return PacsResult(True, f"C-ECHO successful (status 0x{status.Status:04X}).")
        return PacsResult(False, "C-ECHO failed: no status returned.")
    finally:
        assoc.release()


def find_studies(
    config: PacsConfig,
    patient_name: str = "",
    patient_id: str = "",
    study_date: str = "",
    modality: str = "",
    limit: int = 100,
) -> PacsResult:
    """C-FIND at STUDY level."""
    _require_pynetdicom()
    from pynetdicom import AE
    from pynetdicom.sop_class import StudyRootQueryRetrieveInformationModelFind
    from pydicom.dataset import Dataset

    ae = AE(ae_title=config.calling_aet)
    ae.add_requested_context(StudyRootQueryRetrieveInformationModelFind)

    ds = Dataset()
    ds.QueryRetrieveLevel = "STUDY"
    ds.PatientName = patient_name or ""
    ds.PatientID = patient_id or ""
    ds.StudyDate = study_date or ""
    ds.StudyDescription = ""
    ds.ModalitiesInStudy = modality or ""
    ds.StudyInstanceUID = ""
    ds.AccessionNumber = ""
    ds.NumberOfStudyRelatedSeries = ""
    ds.NumberOfStudyRelatedInstances = ""

    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))

    results: list[dict[str, str]] = []
    try:
        responses = assoc.send_c_find(ds, StudyRootQueryRetrieveInformationModelFind)
        for (status, identifier) in responses:
            if status is None:
                continue
            if status.Status in (0xFF00, 0xFF01) and identifier is not None:
                results.append(_dataset_to_dict(identifier, [
                    "PatientName", "PatientID", "StudyDate", "StudyDescription",
                    "ModalitiesInStudy", "StudyInstanceUID", "AccessionNumber",
                    "NumberOfStudyRelatedSeries", "NumberOfStudyRelatedInstances",
                ]))
                if len(results) >= limit:
                    break
            elif status.Status == 0x0000:
                break
        return PacsResult(True, f"Found {len(results)} study(ies).", datasets=results)
    finally:
        assoc.release()


def find_series(config: PacsConfig, study_instance_uid: str, limit: int = 200) -> PacsResult:
    """C-FIND at SERIES level for a given study."""
    _require_pynetdicom()
    from pynetdicom import AE
    from pynetdicom.sop_class import StudyRootQueryRetrieveInformationModelFind
    from pydicom.dataset import Dataset

    ae = AE(ae_title=config.calling_aet)
    ae.add_requested_context(StudyRootQueryRetrieveInformationModelFind)

    ds = Dataset()
    ds.QueryRetrieveLevel = "SERIES"
    ds.StudyInstanceUID = study_instance_uid
    ds.SeriesInstanceUID = ""
    ds.SeriesDescription = ""
    ds.Modality = ""
    ds.SeriesNumber = ""
    ds.NumberOfSeriesRelatedInstances = ""

    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))

    results: list[dict[str, str]] = []
    try:
        responses = assoc.send_c_find(ds, StudyRootQueryRetrieveInformationModelFind)
        for (status, identifier) in responses:
            if status is None:
                continue
            if status.Status in (0xFF00, 0xFF01) and identifier is not None:
                results.append(_dataset_to_dict(identifier, [
                    "SeriesInstanceUID", "SeriesDescription", "Modality",
                    "SeriesNumber", "NumberOfSeriesRelatedInstances", "StudyInstanceUID",
                ]))
                if len(results) >= limit:
                    break
            elif status.Status == 0x0000:
                break
        return PacsResult(True, f"Found {len(results)} series.", datasets=results)
    finally:
        assoc.release()


def get_series(
    config: PacsConfig,
    study_instance_uid: str,
    series_instance_uid: str,
    download_dir: str | Path,
    on_progress: Optional[Callable[[str], None]] = None,
) -> PacsResult:
    """C-GET a series. Stores received instances into download_dir."""
    _require_pynetdicom()
    from pynetdicom import AE, evt
    from pynetdicom.sop_class import (
        StudyRootQueryRetrieveInformationModelGet,
        CTImageStorage, MRImageStorage, SecondaryCaptureImageStorage,
        ComputedRadiographyImageStorage, DigitalXRayImageStorageForPresentation,
        DigitalXRayImageStorageForProcessing, UltrasoundImageStorage,
        UltrasoundMultiFrameImageStorage, EnhancedCTImageStorage, EnhancedMRImageStorage,
        PositronEmissionTomographyImageStorage, EnhancedPETImageStorage,
        NuclearMedicineImageStorage,
    )
    from pydicom.dataset import Dataset

    out_dir = Path(download_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def handle_store(event):
        ds = event.dataset
        ds.file_meta = event.file_meta
        sop = str(getattr(ds, "SOPInstanceUID", "unknown")).replace("/", "_")
        name = f"{sop}.dcm"
        path = out_dir / name
        ds.save_as(str(path), write_like_original=False)
        saved.append(path)
        if on_progress:
            on_progress(f"Received {len(saved)}: {name}")
        return 0x0000

    handlers = [(evt.EVT_C_STORE, handle_store)]

    ae = AE(ae_title=config.calling_aet)
    # Request common storage contexts (includes PET and nuclear medicine so
    # PET/SPECT/NM series can be retrieved, not only CT/MR/US).
    storage_contexts = [
        CTImageStorage, MRImageStorage, SecondaryCaptureImageStorage,
        ComputedRadiographyImageStorage, DigitalXRayImageStorageForPresentation,
        DigitalXRayImageStorageForProcessing, UltrasoundImageStorage,
        UltrasoundMultiFrameImageStorage, EnhancedCTImageStorage, EnhancedMRImageStorage,
        PositronEmissionTomographyImageStorage, EnhancedPETImageStorage,
        NuclearMedicineImageStorage,
    ]
    for cx in storage_contexts:
        ae.add_requested_context(cx)
        ae.add_supported_context(cx)
    ae.add_requested_context(StudyRootQueryRetrieveInformationModelGet)

    ds = Dataset()
    ds.QueryRetrieveLevel = "SERIES"
    ds.StudyInstanceUID = study_instance_uid
    ds.SeriesInstanceUID = series_instance_uid

    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))

    try:
        responses = assoc.send_c_get(ds, StudyRootQueryRetrieveInformationModelGet, evt_handlers=handlers)
        for (_status, _identifier) in responses:
            # consume responses; storage happens in handler
            pass
        if saved:
            return PacsResult(True, f"Retrieved {len(saved)} instance(s) to {out_dir}.", files=saved)
        return PacsResult(False, "C-GET completed but no instances were received. The PACS may not support C-GET for this SOP class, or the series is empty.")
    finally:
        assoc.release()


def _dataset_to_dict(ds, fields: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in fields:
        try:
            val = getattr(ds, name, "")
            out[name] = str(val) if val is not None else ""
        except Exception:
            out[name] = ""
    return out


def store_files(config: PacsConfig, paths: list[str | Path], on_progress: Optional[Callable[[str], None]] = None) -> PacsResult:
    """C-STORE: send DICOM files to a remote PACS."""
    _require_pynetdicom()
    from pynetdicom import AE
    from pydicom import dcmread

    paths = [Path(p) for p in paths]
    if not paths:
        return PacsResult(False, "No files to send.")

    ae = AE(ae_title=config.calling_aet)
    # Add common presentation contexts
    # Let pynetdicom propose contexts from the datasets
    datasets = []
    for p in paths:
        try:
            ds = dcmread(str(p), force=True)
            datasets.append((p, ds))
        except Exception:
            continue
    if not datasets:
        return PacsResult(False, "No readable DICOM files to send.")

    # Add requested contexts based on SOP Class UIDs
    seen = set()
    for _, ds in datasets:
        sop = getattr(ds, "SOPClassUID", None)
        if sop and str(sop) not in seen:
            try:
                ae.add_requested_context(str(sop))
                seen.add(str(sop))
            except Exception:
                pass
    if not seen:
        # fallback
        from pynetdicom.sop_class import CTImageStorage
        ae.add_requested_context(CTImageStorage)

    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))

    sent = 0
    errors = []
    try:
        for p, ds in datasets:
            status = assoc.send_c_store(ds)
            if status and getattr(status, "Status", None) in (0x0000, 0xB000, 0xB007, 0xB006):
                sent += 1
                if on_progress:
                    on_progress(f"Sent {sent}/{len(datasets)}: {p.name}")
            else:
                code = getattr(status, "Status", None)
                errors.append(f"{p.name}: status={code}")
        msg = f"C-STORE complete: {sent}/{len(datasets)} file(s) sent."
        if errors:
            msg += f" {len(errors)} error(s)."
        return PacsResult(sent > 0, msg, files=[p for p, _ in datasets])
    finally:
        assoc.release()


def move_series(
    config: PacsConfig,
    study_instance_uid: str,
    series_instance_uid: str,
    move_destination_aet: str,
    on_progress: Optional[Callable[[str], None]] = None,
) -> PacsResult:
    """C-MOVE a series to a destination AET.

    Note: The destination AET must be configured on the PACS and reachable.
    For local receive, run a local C-STORE SCP and use its AET as destination.
    """
    _require_pynetdicom()
    from pynetdicom import AE
    from pynetdicom.sop_class import StudyRootQueryRetrieveInformationModelMove
    from pydicom.dataset import Dataset

    ae = AE(ae_title=config.calling_aet)
    ae.add_requested_context(StudyRootQueryRetrieveInformationModelMove)

    ds = Dataset()
    ds.QueryRetrieveLevel = "SERIES"
    ds.StudyInstanceUID = study_instance_uid
    ds.SeriesInstanceUID = series_instance_uid

    assoc = ae.associate(config.host, int(config.port), ae_title=config.called_aet)
    if not assoc.is_established:
        return PacsResult(False, _association_failure_message(config, assoc))

    moved = 0
    warnings = 0
    failures = 0
    final_status: Optional[int] = None
    try:
        responses = assoc.send_c_move(ds, move_destination_aet, StudyRootQueryRetrieveInformationModelMove)
        for (status, _identifier) in responses:
            if status is None:
                continue
            remaining = getattr(status, "NumberOfRemainingSuboperations", None)
            completed = getattr(status, "NumberOfCompletedSuboperations", None)
            failed = getattr(status, "NumberOfFailedSuboperations", None)
            warning = getattr(status, "NumberOfWarningSuboperations", None)
            if completed is not None:
                moved = int(completed)
            if failed is not None:
                failures = int(failed)
            if warning is not None:
                warnings = int(warning)
            code = getattr(status, "Status", None)
            if code is not None and int(code) not in (0xFF00, 0xFF01):
                final_status = int(code)
            if on_progress:
                on_progress(f"C-MOVE status 0x{status.Status:04X} remaining={remaining} completed={completed} failed={failed}")
        # Success requires the final status to be 0x0000 (Sub-operations Complete,
        # with zero failures).  A failed request (e.g. 0xA702 out of resources,
        # 0xC000 identifier mismatch, 0xA801 move destination unknown) returns a
        # failure status but no NumberOfFailedSuboperations, so the counters
        # alone would report success.
        if final_status is None:
            return PacsResult(False, "C-MOVE failed: the PACS returned no final status (no response).")
        if final_status != 0x0000 or failures > 0:
            msg = (
                f"C-MOVE failed (status 0x{final_status:04X}). "
                f"completed={moved} warnings={warnings} failures={failures}."
            )
            return PacsResult(False, msg)
        msg = f"C-MOVE complete. completed={moved} warnings={warnings} failures={failures}."
        return PacsResult(True, msg)
    finally:
        assoc.release()
