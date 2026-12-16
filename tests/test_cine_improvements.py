"""Cine improvements: per-view cine in the segmentation context menu, and the
main-window playback fixes for the long-running (mid-series) flicker.

Covered here:

1. Segmentation views get "Play Cine" / "Pause Cine" plus a "Cine Speed"
   submenu in their right-click context menu, acting only on the clicked view
   (axial / coronal / sagittal).  Playback wraps at the ends, leaves the
   other views untouched, and stops when the dialog closes or hides.
2. During main-window cine the slider range is not rebuilt on every frame and
   window/level is not propagated into the segmentation workspace per frame
   (that forced three full re-renders per cine frame).  Playback sets a
   background prefetch going so slices evicted from the pixel cache are not
   re-decoded on the GUI thread (before, every frame past slice 128 - the
   cache size - was a fresh file read + decode, which made playback stutter
   from the middle of a typical series onwards).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 240) -> subprocess.CompletedProcess:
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


def test_segmentation_context_menu_per_view_cine(tmp_path):
    """Play/Pause Cine in the view's context menu drives only that view."""
    code = r'''
import time
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtCore import QPoint
from medview.widgets.segmentation_dialog import _MaskSliceView

app = QApplication([])
img = QImage(64, 64, QImage.Format.Format_RGB32)
img.fill(QColor(90, 110, 130))

# A view whose slider spans a volume axis (as the dialog builds them).
v = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
v.resize(640, 480); v.show(); app.processEvents()
v._plane = "axial"
v.set_image(img, 10, 10, "Axial slice 1/20")
v.slider.setRange(0, 19); v.slider.setValue(7); app.processEvents()

# Right-click menu offers Play Cine and a Cine Speed submenu.
v._show_context_menu(QPoint(200, 200), None); app.processEvents()
texts = [a.text() for a in v._context_menu.actions()]
assert "Play Cine" in texts, texts
assert "Cine Speed" in texts, texts
assert "Rotate 90\u00b0 CW" in texts, texts  # existing actions kept
speed_menu = [a.menu() for a in v._context_menu.actions() if a.text() == "Cine Speed"][0]
speed_texts = [a.text() for a in speed_menu.actions()]
assert "10 fps" in speed_texts and "24 fps" in speed_texts, speed_texts
actions = {a.text(): a for a in v._context_menu.actions()}

# Triggering Play Cine starts at the first slice and steps forward.
actions["Play Cine"].trigger(); app.processEvents()
assert v.is_cine_playing()
assert v.slider.value() == 0, v.slider.value()
vals = []
v.slider.valueChanged.connect(lambda n: vals.append(n))
t0 = time.perf_counter()
while time.perf_counter() - t0 < 0.8:
    app.processEvents(); time.sleep(0.002)
assert len(vals) >= 3, vals
assert vals[:3] == sorted(vals[:3]), vals
assert all(vals[i] == vals[i - 1] + 1 for i in range(1, len(vals))), vals
# Hint reflects the playback state.
assert "Cine playing" in v.hint_label.text(), v.hint_label.text()

# While playing, the menu offers Pause Cine.
v._context_menu.close(); app.processEvents()
v._context_menu_open = False; v._context_menu_last_close = 0.0
v._show_context_menu(QPoint(200, 200), None); app.processEvents()
texts = [a.text() for a in v._context_menu.actions()]
assert "Pause Cine" in texts, texts
v._context_menu.close(); app.processEvents()
v.stop_cine(); app.processEvents()
assert not v.is_cine_playing()
assert "Click: seed" in v.hint_label.text(), v.hint_label.text()

# Wrap-around: from the last slice playback returns to the first.
v.slider.setRange(0, 2); v.slider.setValue(2)
v._cine_fps = 60
v.start_cine()
t0 = time.perf_counter()
while time.perf_counter() - t0 < 0.5 and v.slider.value() != 0:
    app.processEvents(); time.sleep(0.002)
assert v.slider.value() == 0, v.slider.value()
v.stop_cine(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_segmentation_cine_stops_on_hide_and_drives_one_view_only(tmp_path):
    """Only the clicked view animates; hiding the dialog stops playback."""
    code = r'''
import time
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview.dicom_loader import DicomImage
import pydicom
from pathlib import Path

app = QApplication([])

# Build a tiny in-memory image series (no files needed).
class FakeDS:  # minimal stand-in for metadata the dialog does not need here
    pass

images = []
for i in range(12):
    im = DicomImage(
        path=Path(f"slice_{i:02d}.dcm"),
        dataset=None,
        rows=48, cols=48, bits_allocated=16, bits_stored=12, pixel_representation=1,
        samples_per_pixel=1, photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=40.0, window_width=400.0, pixel_spacing=(1.0, 1.0),
        slice_location=float(i), instance_number=i + 1, number_of_frames=1, frame_index=0,
        frame_meta={}, modality_pixels=np.full((48, 48), 40 + i, dtype=np.float32),
        min_value=0.0, max_value=100.0, pixels_loaded=True,
        patient_name="TEST", patient_id="T", modality="CT",
        study_description="test", series_description="test", study_date="",
        body_part_examined="", series_uid="1.2", study_uid="1.3",
        sop_instance_uid=f"1.4.{i}", transfer_syntax="1.2.840.10008.1.2.1", units="",
    )
    images.append(im)

dlg = SegmentationDialog(images, parent=None, standalone=True)
dlg.resize(1000, 700); dlg.show()
for _ in range(30):
    app.processEvents(); time.sleep(0.005)
assert dlg.volume is not None and dlg.volume.shape[0] == 12, None if dlg.volume is None else dlg.volume.shape

# Track which axes get refreshed while one view plays cine.
seen_axes = []
orig_refresh = dlg._refresh_all
def spy_refresh(*, only_axes=None):
    seen_axes.append(None if only_axes is None else tuple(sorted(only_axes)))
    return orig_refresh(only_axes=only_axes)
dlg._refresh_all = spy_refresh

ax0 = dlg.axial.slider.value()
cor0 = dlg.coronal.slider.value()
sag0 = dlg.sagittal.slider.value()
dlg.axial.start_cine(fps=30)
vals = []
dlg.axial.slider.valueChanged.connect(lambda n: vals.append(n))
t0 = time.perf_counter()
while time.perf_counter() - t0 < 0.8:
    app.processEvents(); time.sleep(0.002)
assert dlg.axial.is_cine_playing()
assert not dlg.coronal.is_cine_playing() and not dlg.sagittal.is_cine_playing()
assert len(vals) >= 3, vals
# Only the axial view was recomposed during playback.
cine_refreshes = [a for a in seen_axes if a == ("axial",)]
assert len(cine_refreshes) >= 3, seen_axes[:20]
assert all(a in (("axial",), None) for a in seen_axes), seen_axes[:20]
# Other views' sliders untouched.
assert dlg.coronal.slider.value() == cor0
assert dlg.sagittal.slider.value() == sag0

dlg.stop_all_cine(); app.processEvents()
assert not dlg.axial.is_cine_playing()

# Play again, then hide the dialog: playback must stop (no stepping hidden views).
dlg.axial.start_cine(fps=30)
assert dlg.axial.is_cine_playing()
dlg.hide(); app.processEvents()
assert not dlg.axial.is_cine_playing(), "cine kept running after the dialog was hidden"
dlg.close(); app.processEvents()
print("OK")
'''
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_cine_does_not_rebuild_slider_range_or_propagate_wl_per_frame(tmp_path):
    """Mid-playback the main window must not rebuild slider ranges or push
    window/level into the segmentation workspace on every frame."""
    code = r'''
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
import medview.main_window as mw
from medview.series_model import collect_dicom_files

app = QApplication([])
w = mw.MainWindow(); w.resize(1200, 800); w.show(); app.processEvents()
paths = collect_dicom_files(Path(r"__SERIES__"))
w.load_paths(paths)
for _ in range(4000):
    app.processEvents(); time.sleep(0.002)
    if w._loader_thread is None: break
app.processEvents()
n = len(w._current_series.images)
assert n >= 5, n

range_calls = []
orig_range = w.slice_slider.setRange
def spy_range(lo, hi):
    range_calls.append((lo, hi))
    return orig_range(lo, hi)
w.slice_slider.setRange = spy_range

# A stand-in segmentation workspace that records the W/L values it receives.
prop_calls = []
class FakeSeg:
    def set_window_level(self, wc, ww, refresh=True):
        prop_calls.append((wc, ww))
w._segmentation_window = FakeSeg()

prefetch_requests = []
orig_req = w._cine_prefetch.request
def spy_req(images):
    prefetch_requests.append(len(images))
    return orig_req(images)
w._cine_prefetch.request = spy_req

w.slice_slider.setValue(0); app.processEvents()
prop_calls.clear()  # the setup slice change happens outside playback
w.toggle_cine()
t0 = time.perf_counter()
while time.perf_counter() - t0 < 3.0 and w._cine_playing:
    app.processEvents(); time.sleep(0.002)

# Still playing: no slider range rebuilds, no per-frame W/L propagation into
# the segmentation workspace, and the prefetch worker was fed upcoming slices.
assert w._cine_playing
assert len(range_calls) == 0, range_calls[:5]
assert len(prop_calls) == 0, prop_calls[:5]
assert len(prefetch_requests) >= 2, prefetch_requests[:5]

w.toggle_cine(); app.processEvents()
assert not w._cine_playing
# After pausing, the window/level is propagated so the segmentation
# workspace shows the final values again.
assert len(prop_calls) >= 1, prop_calls[:5]
w._segmentation_window = None
print("OK")
'''
    # Build a small series fixture on the fly inside the child process.
    fixture_code = (
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pydicom\n"
        "from pydicom.dataset import FileDataset, FileMetaDataset\n"
        "from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid\n"
        "folder = Path(r'" + str(tmp_path / "series") + "')\n"
        "folder.mkdir(parents=True, exist_ok=True)\n"
        "uid_s, uid_st = generate_uid(), generate_uid()\n"
        "for i in range(10):\n"
        "    p = folder / f's{i:03d}.dcm'\n"
        "    fm = FileMetaDataset(); fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage\n"
        "    fm.MediaStorageSOPInstanceUID = generate_uid(); fm.TransferSyntaxUID = ExplicitVRLittleEndian\n"
        "    ds = FileDataset(str(p), {}, file_meta=fm, preamble=b'\\0'*128)\n"
        "    ds.SOPClassUID = SecondaryCaptureImageStorage; ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID\n"
        "    ds.Modality='CT'; ds.PatientName='CT^Cine'; ds.PatientID='CTC'\n"
        "    ds.StudyInstanceUID=uid_st; ds.SeriesInstanceUID=uid_s\n"
        "    ds.StudyDescription='cine'; ds.SeriesDescription='cine'\n"
        "    ds.InstanceNumber=i+1; ds.Rows=64; ds.Columns=64\n"
        "    ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'\n"
        "    ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=1\n"
        "    ds.RescaleSlope=1.0; ds.RescaleIntercept=0.0; ds.WindowCenter=40; ds.WindowWidth=400\n"
        "    ds.ImagePositionPatient=[0.0,0.0,float(i)*2.0]\n"
        "    arr = np.full((64,64), 40+i, dtype=np.int16)\n"
        "    ds.PixelData = arr.tobytes()\n"
        "    ds.save_as(str(p), write_like_original=False)\n"
        "print('fixture ok')\n"
    )
    res_setup = _run_offscreen(tmp_path, fixture_code)
    assert res_setup.returncode == 0, res_setup.stderr[-2000:]
    code = code.replace("__SERIES__", str(tmp_path / "series"))
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout


def test_prefetch_worker_decodes_upcoming_slices(tmp_path):
    """The prefetch worker loads deferred pixels off the GUI thread."""
    code = r'''
import time
import numpy as np
import pydicom
from pathlib import Path
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from medview.dicom_loader import load_dicom_frames
from medview.main_window import _PrefetchWorker

folder = Path(r"__DIR__")
folder.mkdir(parents=True, exist_ok=True)
uid_s, uid_st = generate_uid(), generate_uid()
for i in range(8):
    p = folder / f's{i:03d}.dcm'
    fm = FileMetaDataset(); fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid(); fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(p), {}, file_meta=fm, preamble=b'\0'*128)
    ds.SOPClassUID = SecondaryCaptureImageStorage; ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality='CT'; ds.PatientName='CT^P'; ds.PatientID='P'
    ds.StudyInstanceUID=uid_st; ds.SeriesInstanceUID=uid_s
    ds.StudyDescription='p'; ds.SeriesDescription='p'
    ds.InstanceNumber=i+1; ds.Rows=32; ds.Columns=32
    ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'
    ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=1
    ds.RescaleSlope=1.0; ds.RescaleIntercept=0.0; ds.WindowCenter=0; ds.WindowWidth=100
    ds.PixelData = np.full((32,32), i, dtype=np.int16).tobytes()
    ds.save_as(str(p), write_like_original=False)

images = []
for p in sorted(folder.glob('*.dcm')):
    images.extend(load_dicom_frames(p, defer_pixels=True))
assert all(not im.pixels_loaded for im in images)

worker = _PrefetchWorker()
worker.request(images[:4])
t0 = time.time()
while time.time() - t0 < 5.0 and not all(im.pixels_loaded for im in images[:4]):
    time.sleep(0.01)
assert all(im.pixels_loaded for im in images[:4]), "prefetch did not decode requested slices"
assert not images[4].pixels_loaded, "prefetch decoded beyond the requested window"
worker.cancel()
# Cancelling clears pending work; stopping ends the thread.
worker.stop()
print("OK")
'''
    code = code.replace("__DIR__", str(tmp_path / "prefetch"))
    res = _run_offscreen(tmp_path, code)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "OK" in res.stdout
