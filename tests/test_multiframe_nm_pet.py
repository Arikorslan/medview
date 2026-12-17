"""PET (PT) / nuclear-medicine (NM) DICOM support tests.

Real PET and radionuclide exports are usually ONE DICOM file containing all
frames (NumberOfFrames > 1): whole-body PET, SPECT projections, dynamic planar
studies. Previously the loader decoded only frame 0 (`arr = arr[0]`) and the
series manager created one image per file, so those studies displayed as a
single image. These tests fabricate representative PT/NM files with pydicom
and assert every frame is loaded, decoded and browsable.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    NuclearMedicineImageStorage,
    PositronEmissionTomographyImageStorage,
    generate_uid,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _base_dataset(path: Path, modality: str, sop_class: str, rows: int, cols: int,
                  frames: int, dtype="uint16", bits=16, signed=0, photometric="MONOCHROME2",
                  samples=1) -> FileDataset:
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = sop_class
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientName = "Test^Nuclear"
    ds.PatientID = "NM0001"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyDescription = "PET/NM test study"
    ds.SeriesDescription = f"{modality} series"
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = samples
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = bits
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = signed
    if frames > 1:
        ds.NumberOfFrames = frames
    return ds


def _write_nm_multiframe(path: Path, frames: int = 12) -> Path:
    ds = _base_dataset(path, "NM", NuclearMedicineImageStorage, 32, 32, frames)
    ds.Units = "CNTS"
    arr = np.stack([
        np.full((32, 32), 100 + i, dtype=np.uint16) for i in range(frames)
    ])
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_pt_single(path: Path) -> Path:
    ds = _base_dataset(path, "PT", PositronEmissionTomographyImageStorage, 48, 48, 1,
                       dtype="int16", signed=1)
    ds.Units = "BQML"
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    arr = np.random.default_rng(1).integers(-500, 4000, size=(48, 48)).astype(np.int16)
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_nm_palette(path: Path) -> Path:
    ds = _base_dataset(path, "NM", NuclearMedicineImageStorage, 32, 32, 1,
                       bits=8, photometric="PALETTE COLOR")
    ds.PixelData = np.random.default_rng(2).integers(0, 200, size=(32, 32)).astype(np.uint8).tobytes()
    for ch in ("Red", "Green", "Blue"):
        setattr(ds, f"{ch}PaletteColorLookupTableDescriptor", [256, 0, 16])
    ds.RedPaletteColorLookupTableData = bytes([0] * 256 + [255] * 256)
    ds.GreenPaletteColorLookupTableData = bytes(list(range(256)) * 2)
    ds.BluePaletteColorLookupTableData = bytes([255] * 256 + [0] * 256)
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_pt_enhanced(path: Path, frames: int = 4) -> Path:
    ds = _base_dataset(path, "PT", "1.2.840.10008.5.1.4.1.1.128.1", 24, 24, frames)
    arr = np.stack([np.full((24, 24), 50 * (i + 1), dtype=np.uint16) for i in range(frames)])
    ds.PixelData = arr.tobytes()
    shared = Dataset()
    pm = Dataset()
    pm.PixelSpacing = [4.0, 4.0]
    shared.PixelMeasuresSequence = pydicom.Sequence([pm])
    ds.SharedFunctionalGroupsSequence = pydicom.Sequence([shared])
    per_frame = []
    for i in range(frames):
        g = Dataset()
        pp = Dataset()
        pp.ImagePositionPatient = [0.0, 0.0, 10.0 * (frames - 1 - i)]
        g.PlanePositionSequence = pydicom.Sequence([pp])
        per_frame.append(g)
    ds.PerFrameFunctionalGroupsSequence = pydicom.Sequence(per_frame)
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_nm_no_file_meta(path: Path, frames: int = 3) -> Path:
    """Legacy: implicit-VR dataset with no File Meta Information header."""
    ds = Dataset()
    ds.SOPClassUID = NuclearMedicineImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "NM"
    ds.PatientName = "Legacy^NM"
    ds.PatientID = "LEG1"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows = 16
    ds.Columns = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.NumberOfFrames = frames
    ds.PixelData = np.arange(frames * 16 * 16, dtype=np.uint16).reshape(frames, 16, 16).tobytes()
    pydicom.dcmwrite(str(path), ds, write_like_original=True, implicit_vr=True, little_endian=True)
    return path


# --------------------------------------------------------------------------- loader

def test_multiframe_nm_loads_every_frame(tmp_path):
    from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded, apply_window_level

    path = _write_nm_multiframe(tmp_path / "nm.dcm", frames=12)
    images = load_dicom_frames(path, defer_pixels=True)
    assert len(images) == 12
    assert [im.frame_index for im in images] == list(range(12))

    # Every frame decodes and carries distinct pixel content (not frame 0 repeated).
    means = []
    for im in images:
        ensure_pixels_loaded(im)
        assert im.pixels_loaded and im.modality_pixels.shape == (32, 32)
        means.append(float(im.modality_pixels.mean()))
        disp = apply_window_level(im, im.window_center, im.window_width)
        assert disp.shape == (32, 32) and disp.dtype == np.uint8
    assert len(set(round(m) for m in means)) == 12


def test_pt_signed_single_frame_and_units(tmp_path):
    from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded, value_units_label

    im = load_dicom_frames(_write_pt_single(tmp_path / "pt.dcm"), defer_pixels=True)[0]
    ensure_pixels_loaded(im)
    assert im.modality == "PT"
    assert im.modality_pixels.shape == (48, 48)
    assert float(im.modality_pixels.min()) < 0  # signed pixel data preserved
    assert value_units_label(im) == "Bq/ml"


def test_nm_palette_color_renders_rgb(tmp_path):
    from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded, apply_window_level

    im = load_dicom_frames(_write_nm_palette(tmp_path / "pal.dcm"), defer_pixels=True)[0]
    ensure_pixels_loaded(im)
    assert im.photometric.upper() == "PALETTE COLOR"
    assert im.modality_pixels.ndim == 3 and im.modality_pixels.shape[-1] == 3
    disp = apply_window_level(im, im.window_center, im.window_width)
    assert disp.shape == (32, 32, 3) and disp.dtype == np.uint8


def test_enhanced_pt_frames_and_spacing(tmp_path):
    from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded

    images = load_dicom_frames(_write_pt_enhanced(tmp_path / "enh.dcm", frames=4), defer_pixels=True)
    assert len(images) == 4
    # Per-frame positions from PlanePositionSequence are distinct and drive ordering.
    zs = [im.slice_location for im in images]
    assert len(set(zs)) == 4
    assert images[0].pixel_spacing == (4.0, 4.0)  # from SharedFunctionalGroupsSequence
    ensure_pixels_loaded(images[2])
    assert int(images[2].modality_pixels[0, 0]) == 150  # frame 2 value, not frame 0


def test_legacy_no_file_meta_multiframe_decodes(tmp_path):
    from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded

    images = load_dicom_frames(_write_nm_no_file_meta(tmp_path / "legacy.dcm"), defer_pixels=True)
    assert len(images) == 3
    for im in images:
        ensure_pixels_loaded(im)
        assert im.modality_pixels.shape == (16, 16)
    assert int(images[1].modality_pixels[0, 0]) == 256  # frame index 1, value 16*16


# --------------------------------------------------------------------------- series model

def test_series_manager_expands_multiframe_into_browsable_series(tmp_path):
    from medview.series_model import SeriesManager

    path = _write_nm_multiframe(tmp_path / "nm.dcm", frames=10)
    manager = SeriesManager()
    loaded, errors = manager.load_paths([path], defer_pixels=True)
    assert not errors
    assert len(loaded) == 10

    series = [s for p in manager.patients.values() for st in p.studies.values() for s in st.series.values()]
    assert len(series) == 1 and len(series[0].images) == 10
    assert series[0].label.endswith("(10)")
    # Frame order is stable (0..9) even though multi-frame files lack SliceLocation.
    assert [im.frame_index for im in series[0].images] == list(range(10))

    # Loading the same file again is deduplicated per frame, not per file.
    again, errors2 = manager.load_paths([path], defer_pixels=True)
    assert not errors2 and again == []
    assert manager.duplicates_skipped == 10


def test_legacy_extensionless_file_found_by_folder_scan(tmp_path):
    from medview.series_model import collect_dicom_files, is_probably_dicom

    legacy = _write_nm_no_file_meta(tmp_path / "IM0001")
    (tmp_path / "notes.txt").write_text("not a dicom")
    (tmp_path / "junk.bin").write_bytes(b"\x00\x01\x02\x03" * 200)
    assert is_probably_dicom(legacy)
    assert not is_probably_dicom(tmp_path / "junk.bin")
    names = {p.name for p in collect_dicom_files(tmp_path)}
    assert "IM0001" in names


# --------------------------------------------------------------------------- GUI (offscreen)

def _run_offscreen(tmp_path: Path, code: str) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_offscreen_mainwindow_browses_every_nm_frame(tmp_path):
    nm_path = _write_nm_multiframe(tmp_path / "nm.dcm", frames=8)
    pt_path = _write_pt_single(tmp_path / "pt.dcm")
    code = f'''
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from medview.main_window import MainWindow

app = QApplication([])
w = MainWindow(); w.resize(1000, 700); w.show(); app.processEvents()
w.load_paths([Path(r"{nm_path}")])

def wait_for(predicate, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(predicate())

assert wait_for(lambda: w._current_series is not None
                and len(w._current_series.images) == 8
                and w.slice_slider.maximum() == 7
                and w._load_task is None), "async NM metadata load did not finish"
series = w._current_series
assert wait_for(lambda: w.viewport.image is series.images[w._current_index]
                and w.viewport.image.pixels_loaded), "initial NM frame was not decoded"
assert len(series.images) == 8, len(series.images)
assert w.slice_slider.maximum() == 7, w.slice_slider.maximum()
assert w.slice_slider.isEnabled()
for idx in (0, 3, 7):
    w.slice_slider.setValue(idx)
    assert wait_for(lambda: w._current_index == idx
                    and w.viewport.image is series.images[idx]
                    and w.viewport.image.pixels_loaded), "NM frame was not rendered: " + str(idx)
    assert w.viewport._pixmap_item.pixmap().width() > 0
rows = dict(getattr(w.metadata_panel, "_rows", []))
assert rows.get("Frame") == "8 / 8", rows.get("Frame")
assert "Frame" in rows and rows.get("Number of Frames") == "8"

# Cine walks the frames
w.toggle_cine(); app.processEvents(); time.sleep(0.35); app.processEvents()
assert w._cine_playing
w.toggle_cine(); app.processEvents()

# A single-frame PT file next: still one image, still displays.
w.load_paths([Path(r"{pt_path}")])
assert wait_for(lambda: w._current_series is not None
                and len(w._current_series.images) == 1
                and w._current_series.images[0].path == Path(r"{pt_path}")
                and w._load_task is None), "async PT metadata load did not finish"
s2 = w._current_series
assert s2 is not None and len(s2.images) == 1
assert wait_for(lambda: w.viewport.image is s2.images[0]
                and w.viewport.image.pixels_loaded), "PT frame was not decoded"
assert w.viewport.image.modality == "PT"
w.close()
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents()
    handles = tuple(getattr(w, "_background_tasks", ()) or ())
    prefetch = getattr(w._cine_prefetch, "_thread", None)
    if (not any(handle.is_running() for handle in handles)
            and (prefetch is None or not prefetch.is_alive())):
        break
    time.sleep(0.005)
assert not any(handle.is_running() for handle in tuple(getattr(w, "_background_tasks", ()) or ()))
prefetch = getattr(w._cine_prefetch, "_thread", None)
assert prefetch is None or not prefetch.is_alive()
print("OK", flush=True)
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout
