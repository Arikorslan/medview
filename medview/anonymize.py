"""Basic DICOM anonymisation utilities.

This is a pragmatic anonymiser for local export workflows.
It removes/replaces common identifying tags. It is NOT a full
regulatory de-identification pipeline.
"""
from __future__ import annotations

from pathlib import Path
import datetime

import pydicom
from pydicom.uid import generate_uid


# Common identifying tags to remove or replace
_REMOVE_TAGS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime",
    "PatientSex", "PatientAge", "PatientAddress", "PatientTelephoneNumbers",
    "OtherPatientIDs", "OtherPatientNames", "EthnicGroup", "PatientComments",
    "ReferringPhysicianName", "PhysicianOfRecord", "PerformingPhysicianName",
    "OperatorsName", "InstitutionName", "InstitutionAddress",
    "StationName", "StudyID", "AccessionNumber",
    "StudyDescription", "SeriesDescription", "DeviceSerialNumber",
    "ProtocolName", "IssuerOfPatientID",
]


def anonymize_file(src: str | Path, dst: str | Path, patient_name: str = "ANONYMIZED", patient_id: str = "ANON0000") -> Path:
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ds = pydicom.dcmread(str(src), force=True)

    for name in _REMOVE_TAGS:
        if hasattr(ds, name):
            try:
                setattr(ds, name, "")
            except Exception:
                try:
                    delattr(ds, name)
                except Exception:
                    pass

    ds.PatientName = patient_name
    ds.PatientID = patient_id

    # Replace UIDs to avoid re-identification linkage
    try:
        ds.StudyInstanceUID = generate_uid()
    except Exception:
        pass
    try:
        ds.SeriesInstanceUID = generate_uid()
    except Exception:
        pass
    try:
        ds.SOPInstanceUID = generate_uid()
    except Exception:
        pass
    if hasattr(ds, "file_meta"):
        try:
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        except Exception:
            pass

    # Strip private tags
    try:
        ds.remove_private_tags()
    except Exception:
        pass

    # Add anonymisation note
    ds.PatientComments = f"Anonymized by MedView on {datetime.date.today().isoformat()}"

    ds.save_as(str(dst), write_like_original=False)
    return dst
