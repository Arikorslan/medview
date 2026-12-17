"""Cine playback tests: start-from-first-slice, non-blocking errors, US frame decoding.

Three real-world problems are covered:

1. Pressing Play (Cine button / Space) started from wherever the slider was -
   after loading a series that is the LAST slice. Playback now always starts
   at slice 0.
2. When a slice failed to decode, ``_display_image`` opened a modal
   ``QMessageBox`` from inside the cine path. Its nested event loop kept the
   cine timer stepping the slider while the image never changed and error
   dialogs stacked up ("slider moves but the images freeze"). Playback now
   logs + reports to the status bar instead, and stops after repeated
   failures. Outside cine the modal warning is unchanged.
3. Ultrasound edge cases: ``YBR_FULL_422`` without ``PlanarConfiguration``,
   3-bytes/pixel data mislabelled as ``YBR_FULL_422``, and encapsulated JPEG
   frames when no pydicom codec plugin is installed.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import (
    ExplicitVRLittleEndian,
    JPEGBaseline8Bit,
    SecondaryCaptureImageStorage,
    UltrasoundImageStorage,
    generate_uid,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout
    )


# --------------------------------------------------------------------- fixtures
def _us_dataset(path: Path, rows: int, cols: int, frames: int, photometric: str,
                planar: int | None = 0, ts=ExplicitVRLittleEndian) -> FileDataset:
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = UltrasoundImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ts
    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = UltrasoundImageStorage
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "US"
    ds.PatientName = "US^Cine"
    ds.PatientID = "USCINE"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyDescription = "US cine test"
    ds.SeriesDescription = "US cine"
    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = frames
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = photometric
    if planar is not None:
        ds.PlanarConfiguration = planar
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    return ds


def _write_us_ybr422_without_planar(path: Path) -> Path:
    """YBR_FULL_422 stored as proper 4:2:2 rows but WITHOUT (0028,0006)."""
    rows, cols, frames = 16, 16, 3
    ds = _us_dataset(path, rows, cols, frames, "YBR_FULL_422", planar=None)
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, size=rows * cols * 2, dtype=np.uint8)  # 4:2:2: Y + CbCr
    ds.PixelData = np.tile(frame, frames).tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_us_ybr422_3bpp_mislabelled(path: Path) -> Path:
    """Header claims YBR_FULL_422 but pixels are packed 3 bytes/pixel YBR_FULL."""
    rows, cols, frames = 16, 16, 4
    ds = _us_dataset(path, rows, cols, frames, "YBR_FULL_422", planar=0)
    frame = np.zeros((rows, cols, 3), dtype=np.uint8)
    frame[..., 0] = 120   # Y
    frame[..., 1] = 90    # Cb
    frame[..., 2] = 40    # Cr
    ds.PixelData = np.tile(frame.reshape(-1), frames).tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


def _qt_jpeg_bytes(rgb: tuple[int, int, int], w: int = 32, h: int = 24) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QColor, QImage

    img = QImage(w, h, QImage.Format.Format_RGB888)
    img.fill(QColor(*rgb))
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, "JPEG")
    buf.close()
    return bytes(ba)


def _write_us_jpeg_encapsulated(path: Path, frames: int = 5) -> Path:
    ds = _us_dataset(path, 24, 32, frames, "YBR_FULL_422", planar=0, ts=JPEGBaseline8Bit)
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    payload = [_qt_jpeg_bytes(((i * 50) % 255, 120, 60)) for i in range(frames)]
    ds.PixelData = encapsulate(payload, fragments_per_frame=1, has_bot=True)
    ds.save_as(str(path), write_like_original=False)
    return path


def _write_ct_series(folder: Path, n: int = 6) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    study_uid = generate_uid()
    paths = []
    for i in range(n):
        p = folder / f"slice_{i:03d}.dcm"
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(p), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = SecondaryCaptureImageStorage
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientName = "CT^Cine"
        ds.PatientID = "CTCINE"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.StudyDescription = "CT cine"
        ds.SeriesDescription = "CT series"
        ds.InstanceNumber = i + 1
        ds.Rows = 32
        ds.Columns = 32
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = 0.0
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 1.25]
        arr = np.full((32, 32), -1000 + i * 120, dtype=np.int16)
        ds.PixelData = arr.tobytes()
        ds.save_as(str(p), write_like_original=False)
        paths.append(p)
    return paths


# ---------------------------------------------------------------- loader tests
def test_ybr422_missing_planar_configuration_decodes(tmp_path):
    """US file with YBR_FULL_422 and no (0028,0006) decodes via fallback."""
    import medview.dicom_loader as dl

    path = _write_us_ybr422_without_planar(tmp_path / "no_planar.dcm")
    # Raw pydicom decode fails on this file (the original bug) ...
    raw = pydicom.dcmread(str(path), force=True)
    with pytest.raises(Exception):
        pydicom.pixels.pixel_array(raw, index=0)
    # ... but the loader recovers every frame as colour.
    imgs = dl.load_dicom_frames(path, defer_pixels=True)
    assert len(imgs) == 3
    for im in imgs:
        dl.ensure_pixels_loaded(im)
        assert im.modality_pixels is not None
        assert im.modality_pixels.shape == (16, 16, 3)


def test_mislabelled_ybr422_3bpp_decodes(tmp_path):
    """3-bytes/pixel YBR_FULL data labelled YBR_FULL_422 used to fail every frame."""
    import medview.dicom_loader as dl

    path = _write_us_ybr422_3bpp_mislabelled(tmp_path / "mislabelled.dcm")
    raw = pydicom.dcmread(str(path), force=True)
    with pytest.raises(Exception):
        pydicom.pixels.pixel_array(raw, index=0)
    imgs = dl.load_dicom_frames(path, defer_pixels=True)
    for im in imgs:
        dl.ensure_pixels_loaded(im)
        assert im.modality_pixels.shape == (16, 16, 3)
    # Frames differ from each other only if data differs; all must decode.
    arr = dl.apply_window_level(imgs[0], 127.5, 255.0)
    assert arr.shape == (16, 16, 3) and arr.dtype == np.uint8


def test_encapsulated_jpeg_frames_decode_without_codec_plugin(tmp_path, monkeypatch):
    """JPEG-compressed US frames fall back to Qt's image reader when pydicom cannot decode."""
    import medview.dicom_loader as dl

    path = _write_us_jpeg_encapsulated(tmp_path / "us_jpeg.dcm")

    def no_codec(*args, **kwargs):
        raise RuntimeError("no pixel data decoder plugins available")

    monkeypatch.setattr(pydicom.pixels, "pixel_array", no_codec)
    imgs = dl.load_dicom_frames(path, defer_pixels=True)
    assert len(imgs) == 5
    for im in imgs:
        dl.ensure_pixels_loaded(im)
        assert im.modality_pixels is not None
        assert im.modality_pixels.shape == (24, 32, 3)
        # Pixel content proves the JPEG was really decoded, not left blank.
        assert float(im.modality_pixels.max()) > 50.0


# ------------------------------------------------------------ window-level tests
def test_cine_starts_from_first_slice_and_advances(tmp_path):
    paths = _write_ct_series(tmp_path / "ct")
    code = f"""
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from medview.main_window import MainWindow
from medview.series_model import collect_dicom_files

app = QApplication([])
w = MainWindow(); w.resize(1000, 700); w.show(); app.processEvents()
w.load_paths(collect_dicom_files(Path(r"{paths[0].parent}")))
for _ in range(400):
    app.processEvents(); time.sleep(0.005)
    if w._loader_thread is None: break
app.processEvents()
assert len(w._current_series.images) == 6
assert w._current_index == 5, "after load the series sits on the last slice"

seen = []
w._cine_timer.timeout.connect(lambda: seen.append(w._current_index))

# Play from the last slice: must restart at 0, not continue from 5.
w.toggle_cine(); app.processEvents()
assert w._cine_playing
assert w._current_index == 0, w._current_index
t0 = time.time()
while time.time() - t0 < 2.0 and len(seen) < 5:
    app.processEvents(); time.sleep(0.005)
assert seen[:4] == [1, 2, 3, 4], seen
assert w.viewport.image.instance_number == w._current_index + 1
# icon reflects the pause state
assert w.act_cine_toggle.text() == "Pause"

w.toggle_cine(); app.processEvents()
assert not w._cine_playing
assert w.act_cine_toggle.text() == "Cine"

# Stopping and restarting again also restarts from 0.
w.slice_slider.setValue(4); app.processEvents()
w.toggle_cine(); app.processEvents()
assert w._current_index == 0, w._current_index
w.toggle_cine(); app.processEvents()
print("OK")
"""
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_cine_failures_are_non_modal_and_stop_playback(tmp_path):
    paths = _write_ct_series(tmp_path / "ct")
    code = f"""
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from medview import notifications
from medview.main_window import MainWindow
from medview.series_model import collect_dicom_files

app = QApplication([])
w = MainWindow(); w.resize(1000, 700); w.show(); app.processEvents()
w.load_paths(collect_dicom_files(Path(r"{paths[0].parent}")))
for _ in range(400):
    app.processEvents(); time.sleep(0.005)
    if w._loader_thread is None: break
app.processEvents()

modal_calls = []
notifications.warning = lambda parent, title, msg: modal_calls.append((title, msg[:60]))

orig_ensure = w._ensure_pixels
def failing_ensure(image):
    if image.instance_number in (2, 3, 4):
        raise ValueError("simulated decode failure")
    return orig_ensure(image)
w._ensure_pixels = failing_ensure

# Outside cine the warning dialog is still shown (behaviour unchanged).
w.slice_slider.setValue(1)
deadline = time.time() + 2.0
while not modal_calls and time.time() < deadline:
    app.processEvents(); time.sleep(0.005)
assert len(modal_calls) == 1 and modal_calls[0][0] == "Pixel load error", modal_calls

# During cine: no modal dialog at all, and playback stops after 3 bad slices
# (the slider must not keep orbiting while the image stays frozen).
modal_calls.clear()
w.slice_slider.setValue(0); app.processEvents()
ticks = []
w._cine_timer.timeout.connect(lambda: ticks.append(w._current_index))
w.toggle_cine(); app.processEvents()
t0 = time.time()
while time.time() - t0 < 4.0 and w._cine_playing:
    app.processEvents(); time.sleep(0.005)
assert not w._cine_playing, "cine should have stopped after repeated decode failures"
assert modal_calls == [], ("modal dialog opened during cine", modal_calls)
assert len(ticks) <= 6, ticks
assert "could not be displayed" in w.status_left.text().lower(), w.status_left.text()
print("OK")
"""
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout


def test_ultrasound_multiframe_cine_plays_every_frame(tmp_path):
    us_path = _write_us_ybr422_3bpp_mislabelled(tmp_path / "us.dcm")
    code = f"""
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from medview import notifications
from medview.main_window import MainWindow

app = QApplication([])
modal_calls = []
notifications.warning = lambda parent, title, msg: modal_calls.append((title, msg[:60]))
w = MainWindow(); w.resize(1000, 700); w.show(); app.processEvents()
w.load_paths([Path(r"{us_path}")]); app.processEvents()
for _ in range(100):
    app.processEvents(); time.sleep(0.005)
    if w._loader_thread is None: break
app.processEvents()
assert len(w._current_series.images) == 4

frames_shown = []
def on_tick():
    im = w.viewport.image
    if im is not None:
        assert im.pixels_loaded, "displayed frame has no pixels"
        frames_shown.append(im.frame_index)
w._cine_timer.timeout.connect(on_tick)

w.slice_slider.setValue(3); app.processEvents()
w.toggle_cine(); app.processEvents()
assert w._current_index == 0
t0 = time.time()
while time.time() - t0 < 1.5 and len(frames_shown) < 5:
    app.processEvents(); time.sleep(0.005)
w.toggle_cine(); app.processEvents()
assert frames_shown[:4] == [1, 2, 3, 0], frames_shown
assert modal_calls == [], modal_calls
print("OK")
"""
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert "OK" in res.stdout
