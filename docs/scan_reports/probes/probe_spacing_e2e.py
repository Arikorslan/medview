"""End-to-end check: invalid PixelSpacing must not produce confident mm values.

Writes real DICOM files with PixelSpacing = 0 / NaN / valid, loads them through
the production loader, and reports what a 200-pixel caliper would report.
"""
import os
import sys, os, tempfile
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from medview.dicom_loader import load_dicom  # noqa: E402


def write_dcm(path, spacing_values):
    fm = Dataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=fm, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientID = "SPACING"
    ds.SeriesInstanceUID = "1.2.3.4.5"
    ds.StudyInstanceUID = "1.2.3.4"
    ds.Rows, ds.Columns = 64, 64
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.RescaleSlope = 1
    ds.RescaleIntercept = -1024
    if spacing_values is not None:
        # Write raw strings so NaN survives; VR DS permits it in the file and
        # malformed exporters do emit it.
        ds.add_new((0x0028, 0x0030), "DS", spacing_values)
    ds.PixelData = np.zeros((64, 64), dtype=np.int16).tobytes()
    ds.save_as(path, enforce_file_format=False)


def main():
    tmp = tempfile.mkdtemp(prefix="spacing_e2e_")
    cases = [
        ("valid 0.7/0.8", ["0.7", "0.8"]),
        ("zero 0/0", ["0", "0"]),
        ("one zero 0.7/0", ["0.7", "0"]),
        ("nan", ["nan", "nan"]),
        ("missing", None),
    ]
    for label, spacing in cases:
        p = os.path.join(tmp, label.replace("/", "_").replace(" ", "_") + ".dcm")
        write_dcm(p, spacing)
        img = load_dicom(p)
        # What the viewport would hand a 200-px length measurement.
        sr = img.pixel_spacing[0] if img.pixel_spacing else None
        sc = img.pixel_spacing[1] if img.pixel_spacing else None
        if sr and sc:
            reported = f"{200*sr:.3f} mm x {200*sc:.3f} mm"
        else:
            reported = "pixel units only (no mm)"
        print(f"{label:16s} pixel_spacing={str(img.pixel_spacing):22s} -> {reported}")


if __name__ == "__main__":
    main()
