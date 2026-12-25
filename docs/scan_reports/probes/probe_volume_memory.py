"""Measure peak/retained RSS for MedView's volume-preparation path.

Run in a fresh subprocess so maxrss is attributable to one scenario.
Usage: python probe_volume_memory.py <n_slices> <rows> <cols> <sp_row> <sp_col> <sp_slice>
"""
import os, sys, tempfile, resource
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cur_rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def make_series(dirpath, n, rows, cols, sp_row, sp_col, sp_slice):
    paths = []
    for i in range(n):
        fm = Dataset()
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.ImplementationClassUID = generate_uid()
        p = os.path.join(dirpath, f"s{i:04d}.dcm")
        ds = FileDataset(p, {}, file_meta=fm, preamble=b"\0" * 128)
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.PatientName = "MEMTEST"
        ds.PatientID = "MEMTEST"
        ds.Modality = "CT"
        ds.SeriesInstanceUID = "1.2.3.4.5"
        ds.StudyInstanceUID = "1.2.3.4"
        ds.SeriesNumber = 1
        ds.InstanceNumber = i + 1
        ds.Rows, ds.Columns = rows, cols
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [sp_row, sp_col]
        ds.SliceThickness = sp_slice
        ds.SpacingBetweenSlices = sp_slice
        ds.ImagePositionPatient = [0.0, 0.0, i * sp_slice]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.SliceLocation = i * sp_slice
        ds.RescaleSlope = 1
        ds.RescaleIntercept = -1024
        rng = np.random.default_rng(i)
        arr = rng.integers(-1024, 1500, size=(rows, cols), dtype=np.int16)
        ds.PixelData = arr.tobytes()
        ds.save_as(p, enforce_file_format=False)
        paths.append(p)
    return paths


def main():
    n, rows, cols = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    sp_row, sp_col, sp_slice = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    tmp = tempfile.mkdtemp(prefix="memprobe_")
    paths = make_series(tmp, n, rows, cols, sp_row, sp_col, sp_slice)

    from medview.dicom_loader import load_dicom_frames
    from medview.volume_preparation import prepare_series_volume

    base = cur_rss_mb()
    imgs = []
    for p in sorted(paths):
        # Realistic: app pre-scans with deferred pixels, decodes during volume build.
        imgs.extend(load_dicom_frames(p, defer_pixels=True))
    after_scan = cur_rss_mb()

    prepared = prepare_series_volume(imgs)
    after_volume = cur_rss_mb()
    peak = rss_mb()

    vol = prepared.volume
    retained_slices = sum(
        1 for im in imgs
        if getattr(im, "modality_pixels", None) is not None
    )
    slice_bytes = sum(
        int(np.asarray(im.modality_pixels).nbytes) for im in imgs
        if getattr(im, "modality_pixels", None) is not None
    )
    print(f"grid={n}x{rows}x{cols} spacing=({sp_row},{sp_col},{sp_slice})")
    print(f"  volume shape={vol.shape} dtype={vol.dtype} bytes={vol.nbytes/1e6:.1f} MB")
    print(f"  resampled={prepared.resampled} out_shape={prepared.resampling_info.get('output_shape')}")
    print(f"  RSS after folder scan : {after_scan:8.1f} MB  (baseline {base:.1f})")
    print(f"  RSS after volume built: {after_volume:8.1f} MB")
    print(f"  peak RSS              : {peak:8.1f} MB")
    print(f"  slices still holding decoded pixels: {retained_slices}/{len(imgs)} "
          f"= {slice_bytes/1e6:.1f} MB retained alongside volume")
    print(f"  volume+slice duplication factor: {(vol.nbytes + slice_bytes)/max(1, vol.nbytes):.2f}x")


if __name__ == "__main__":
    main()
