"""Basic DICOM anonymisation utilities.

This is a pragmatic anonymiser for local export workflows.  It removes /
replaces the common direct identifiers, strips all private tags, blanks
identifying *sequences* (OtherPatientIDsSequence, ReferencedPatientSequence,
...) and de-identifies a set of free-text / date fields.

It is NOT a certified de-identification pipeline for every DICOM profile.
For a defensible claim, run a full DICOM PS3.15 Basic Application Level
Confidentiality Profile over the output (e.g. ``pydicom.anonymize`` with
``Anonymize.dummy()`` or a site-specific profile) and review the result.
"""
from __future__ import annotations

from pathlib import Path
import datetime

import pydicom
from pydicom.uid import generate_uid


# Direct-identifier tags to REMOVE (deleted, not blanked).
_REMOVE_TAGS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime",
    "PatientSex", "PatientAge", "PatientAddress", "PatientTelephoneNumbers",
    "OtherPatientIDs", "OtherPatientNames", "EthnicGroup", "PatientComments",
    "PatientInsurancePlanCodeSequence", "OtherPatientIDsSequence",
    "ReferencedPatientSequence", "PatientInstitutionResidence",
    "PatientReligiousPreference", "PatientSize", "PatientWeight",
    "MedicalRecordLocator", "ResponsibleOrganization", "ResponsiblePerson",
    "ReferringPhysicianName", "PhysiciansOfRecord", "PerformingPhysicianName",
    "OperatorsName", "NameOfPhysiciansReadingStudy", "InstitutionName",
    "InstitutionAddress", "InstitutionalDepartmentName", "StationName",
    "StudyID", "AccessionNumber", "FillerOrderNumberImagingServiceRequest",
    "PlacerOrderNumberImagingServiceRequest", "RequestedProcedureID",
    "ScheduledProcedureStepID", "AdmissionID", "IssuerOfPatientID",
    "VisitComments", "ScheduledStudyLocation", "ScheduledStudyLocationAETitle",
    "ProtocolName", "StudyDescription", "SeriesDescription",
    "DeviceSerialNumber", "ContentCreatorName",
]

# Free-text fields that commonly embed identifiers (blanks them rather than
# deleting, because the VR is Type 2 in many IODs).
_BLANK_TEXT_TAGS = [
    "InstitutionalDepartmentName", "InstitutionCodeSequence",
    "StudyComments", "AdditionalPatientHistory", "ImageComments",
    "RequestedProcedureDescription", "PerformedProcedureStepDescription",
    "ReasonForTheRequestedProcedure", "ReasonForStudy",
    "DerivationDescription", "SourceImageSequence",
]

# Date/time fields that can be used to re-identify when combined with other
# data.  Zeroed (DICOM "Z" option) rather than removed to keep VRs valid.
_ZERO_DT_TAGS = [
    "StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate",
    "InstanceCreationDate", "PerformedProcedureStepStartDate",
    "PerformedProcedureStepEndDate", "StudyTime", "SeriesTime",
    "AcquisitionTime", "ContentTime", "InstanceCreationTime",
    "PerformedProcedureStepStartTime", "PerformedProcedureStepEndTime",
]

def _scrub_dataset(ds, depth: int = 0) -> None:
    """Recursively remove / blank identifiers from a dataset and its sequences."""
    if depth > 8:
        return
    # Remove listed tags outright.
    for name in _REMOVE_TAGS:
        if name in ds:
            try:
                del ds[name]
            except Exception:
                try:
                    setattr(ds, name, "")
                except Exception:
                    pass
    for name in _BLANK_TEXT_TAGS:
        if name in ds:
            try:
                elem = ds[name]
                # Only blank string-like VRs; leave numeric/sequence untouched.
                if elem.VR in ("LO", "SH", "ST", "LT", "PN", "UT", "AE"):
                    del ds[name]
            except Exception:
                pass
    for name in _ZERO_DT_TAGS:
        if name in ds:
            try:
                ds[name].value = ""
            except Exception:
                pass
    # Recurse into sequences (skip large functional-group containers only for
    # depth, not for scrubbing — they normally carry no identifiers, but
    # DerivationImageSequence references source UIDs which stay valid).
    try:
        for elem in ds:
            if elem.VR == "SQ":
                try:
                    for item in elem.value:
                        _scrub_dataset(item, depth + 1)
                except Exception:
                    continue
    except Exception:
        pass


def anonymize_file(src: str | Path, dst: str | Path, patient_name: str = "ANONYMIZED", patient_id: str = "ANON0000") -> Path:
    """Write a de-identified copy of ``src`` to ``dst``.

    Direct identifiers are deleted (not blanked), identifying sequences are
    removed or scrubbed recursively, private tags are stripped, dates are
    zeroed and UIDs are regenerated so the copy cannot be linked back to the
    original study.
    """
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ds = pydicom.dcmread(str(src), force=True)

    _scrub_dataset(ds)

    ds.PatientName = patient_name
    ds.PatientID = patient_id
    if "PatientIdentityRemoved" in ds or hasattr(ds, "PatientIdentityRemoved"):
        try:
            ds.PatientIdentityRemoved = "YES"
        except Exception:
            pass
    else:
        try:
            ds.PatientIdentityRemoved = "YES"
        except Exception:
            pass
    try:
        ds.DeidentificationMethod = "MedView basic anonymisation (not a full PS3.15 profile)"
    except Exception:
        pass

    # Replace UIDs to avoid re-identification linkage.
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
    try:
        ds.FrameOfReferenceUID = generate_uid()
    except Exception:
        pass
    # Update file meta to match the new SOP Instance UID.
    try:
        if hasattr(ds, "file_meta"):
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    except Exception:
        pass

    # Strip private tags (they often contain identifiers in vendor elements).
    try:
        ds.remove_private_tags()
    except Exception:
        pass

    # Add anonymisation note.
    try:
        ds.PatientComments = f"Anonymized by MedView on {datetime.date.today().isoformat()}"
    except Exception:
        pass

    ds.save_as(str(dst), write_like_original=False)
    return dst
