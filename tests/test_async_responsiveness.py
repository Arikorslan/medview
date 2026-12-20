"""Focused regressions for asynchronous volume, MPR, stats and lifecycle work."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def test_background_task_cancellation_and_gui_thread_callbacks(tmp_path):
    code = r'''
import threading
import time
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QWidget
from medview.qt_tasks import run_background_task

app = QApplication([])
owner = QWidget()
started = threading.Event()
worker_thread = []
callbacks = []

def work(progress=None):
    worker_thread.append(QThread.currentThread() == app.thread())
    started.set()
    for i in range(100):
        progress(i, 100, "Working")
        time.sleep(0.005)
    return "finished"

handle = run_background_task(
    owner,
    title="Cancellation check",
    label="Working...",
    fn=work,
    on_done=lambda value: callbacks.append(("done", value, QThread.currentThread() == app.thread())),
    on_cancel=lambda: callbacks.append(("cancelled", None, QThread.currentThread() == app.thread())),
    modal=False,
    minimum_duration_ms=5000,
)
deadline = time.time() + 3
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "worker did not start"
assert worker_thread == [False], worker_thread
handle.cancel()
deadline = time.time() + 5
while not callbacks and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert callbacks == [("cancelled", None, True)], callbacks
assert not handle.is_running()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout


def test_background_progress_updates_are_coalesced_and_final_value_is_delivered(
    tmp_path,
):
    code = r'''
import threading
import time
from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QApplication, QWidget
from medview.qt_tasks import run_background_task

app = QApplication([])
owner = QWidget()
started = threading.Event()
release = threading.Event()
completed = []
updates = []

class ProgressProbe(QObject):
    @Slot(int, int, str)
    def record(self, value, maximum, text):
        updates.append((value, maximum, text))

probe = ProgressProbe()

def work(progress=None):
    started.set()
    if not release.wait(5):
        raise RuntimeError("test gate timed out")
    for value in range(20000):
        progress(value, 20000, "Indexing DICOM files...")
    progress(20000, 20000, "DICOM indexing complete")
    return "finished"

handle = run_background_task(
    owner,
    title="Progress coalescing",
    label="Indexing...",
    fn=work,
    on_done=completed.append,
    modal=False,
    minimum_duration_ms=0,
)
deadline = time.time() + 3
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "worker did not start"
# The worker is held at the gate so the UI observer is attached before updates.
handle.worker.progress.connect(probe.record)
release.set()
deadline = time.time() + 5
while not completed and time.time() < deadline:
    app.processEvents(); time.sleep(0.001)
app.processEvents()
assert completed == ["finished"], completed
assert 1 <= len(updates) < 100, len(updates)
assert updates[-1] == (20000, 20000, "DICOM indexing complete"), updates[-1]
assert not handle.is_running()
owner.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout


def test_mpr_refresh_is_off_thread_and_latest_crosshair_wins(tmp_path):
    code = r'''
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication
from medview.mpr.mpr_engine import MPREngine
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
from medview.widgets.mpr_workstation import MPRWorkstation

app = QApplication([])
shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
geometry = VolumeGeometry(shape=shape, spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0)
images = [SimpleNamespace(window_center=40.0, window_width=400.0, modality="CT", series_description="test") for _ in range(2)]
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=geometry,
    spacing_row=1.2,
    spacing_col=0.8,
    spacing_slice=2.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=float(volume.min()),
    max_value=float(volume.max()),
)
workstation = MPRWorkstation([])
workstation._install_prepared_volume(prepared)

original = MPREngine.extract_plane
started = threading.Event()
worker_thread_flags = []
def delayed_extract(engine, plane):
    worker_thread_flags.append(QThread.currentThread() == app.thread())
    if not started.is_set():
        started.set()
        time.sleep(0.08)
    return original(engine, plane)
MPREngine.extract_plane = delayed_extract

workstation._refresh_all()
deadline = time.time() + 3
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "MPR sampler did not start"
# Queue a newer crosshair while the first task is still extracting its planes.
workstation.engine.set_crosshair_voxel(6, 5, 7)
workstation._refresh_all()
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if (workstation._mpr_task is None
            and workstation._mpr_pending_request is None
            and not workstation._mpr_debounce_timer.isActive()):
        break
app.processEvents()
assert worker_thread_flags and not any(worker_thread_flags), worker_thread_flags
assert workstation.axial._pixmap is not None
expected_origin = geometry.voxel_to_patient(6, 0, 0)
assert np.allclose(workstation.axial._plane.origin_patient, expected_origin), (
    workstation.axial._plane.origin_patient, expected_origin
)
workstation.shutdown_background()
workstation.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout


def test_volume_and_mask_mesh_work_are_background_and_coalesced(tmp_path):
    code = r'''
import threading
import time
import numpy as np
import vtk
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication, QWidget
import medview.widgets.volume_view as volume_module
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
real_convert = volume_module._numpy_to_vtk_image
conversion_threads = []
def track_convert(*args, **kwargs):
    conversion_threads.append(QThread.currentThread() == app.thread())
    return real_convert(*args, **kwargs)
volume_module._numpy_to_vtk_image = track_convert

class Check:
    def isChecked(self):
        return True

class FakeCpuRenderer:
    has_volume = True
    def set_binary_mask(self, mask, *_args, **_kwargs):
        return int(np.count_nonzero(mask))
    def set_isosurface(self, *_args, **_kwargs): pass
    def clear_surface(self): pass
    def clear_segmentation(self): pass
    def shutdown(self): pass
    def request_render(self): pass

class Harness(QWidget):
    statusMessage = Signal(str)
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)

    _require_gui_thread = VolumeViewWidget._require_gui_thread
    _cancel_handle = VolumeViewWidget._cancel_handle
    _request_cancel = staticmethod(VolumeViewWidget._request_cancel)
    _invalidate_surface_requests = VolumeViewWidget._invalidate_surface_requests
    _remove_surface_actor = VolumeViewWidget._remove_surface_actor
    _remove_mask_actor = VolumeViewWidget._remove_mask_actor
    _validated_mask_array = VolumeViewWidget._validated_mask_array
    set_volume_async = VolumeViewWidget.set_volume_async
    set_mask_surface_async = VolumeViewWidget.set_mask_surface_async
    _start_pending_mask_surface = VolumeViewWidget._start_pending_mask_surface
    _start_pending_surface = VolumeViewWidget._start_pending_surface
    set_isosurface_async = VolumeViewWidget.set_isosurface_async
    shutdown_background = VolumeViewWidget.shutdown_background

    def __init__(self):
        super().__init__()
        self._vtk_ok = True
        self._cpu_backend_active = False
        self._cpu_renderer = FakeCpuRenderer()
        self._qt_context_probe_timer = QTimer(self)
        self._renderer = vtk.vtkRenderer()
        self._image_data = None
        self._volume = None
        self._volume_generation = 0
        self._mask_generation = 0
        self._surface_generation = 0
        self._volume_task = None
        self._mask_surface_task = None
        self._segment_surface_task = None
        self._surface_task = None
        self._organ_surface_task = None
        self._cpu_overlay_task = None
        self._cpu_overlay_generation = 0
        self._pending_organ_specs = {}
        self._running_organ_specs = {}
        self._organ_sources = {}
        self._organ_actors = {}
        self._organ_mesh_cache = {}
        self._pending_mask_request = None
        self._pending_segment_surface_request = None
        self._pending_surface_request = None
        self._mask_actor = None
        self._mask_mapper = None
        self._mask_pipeline = None
        self._surface_actor = None
        self._surface_mapper = None
        self._surface_pipeline = None
        self._clip_planes = None
        self._volume_buffer = None
        self._scalar_range = (0.0, 1.0)
        self._spacing_xyz = (1.0, 1.0, 1.0)
        self.chk_mask = Check()
        self._closing = False
        self.installed_thread_is_gui = None
        self.installed_range = None
        self.counts = []
        self.maskSurfaceReady.connect(self.counts.append)

    def _render(self):
        pass

    def _install_volume_data(self, image_data, buffer, volume, spacing, modality, scalar_range, **_geometry):
        self.installed_thread_is_gui = QThread.currentThread() == app.thread()
        self._image_data = image_data
        self._volume_buffer = buffer
        self._volume_np = volume
        self._volume = volume
        self.installed_range = tuple(scalar_range)

h = Harness()
volume = np.zeros((32, 32, 32), dtype=np.float32)
zz, yy, xx = np.ogrid[:32, :32, :32]
volume[(zz - 16) ** 2 + (yy - 16) ** 2 + (xx - 16) ** 2 < 12 ** 2] = 100.0
h.set_volume_async(volume, (0.8, 0.8, 1.5))
deadline = time.time() + 8
while h._volume_task is not None and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
app.processEvents()
assert h.installed_thread_is_gui is True
assert h.installed_range == (0.0, 100.0), h.installed_range
assert conversion_threads and conversion_threads[0] is False, conversion_threads

first = np.zeros((32, 32, 32), dtype=np.uint8); first[8:24, 8:24, 8:24] = 1
latest = np.zeros_like(first); latest[14:17, 14:17, 14:17] = 1
# No event processing between calls: the second request replaces the first
# pending result and must be the only one installed.
h.set_mask_surface_async(first, (0.8, 0.8, 1.5))
h.set_mask_surface_async(latest, (0.8, 0.8, 1.5))
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if h._mask_surface_task is None and h._pending_mask_request is None:
        break
app.processEvents()
assert h.counts == [27], h.counts
assert h._mask_actor is not None
assert len(conversion_threads) >= 2 and all(value is False for value in conversion_threads), conversion_threads

# Bone isosurface filters also run without touching a Qt/VTK render window.
h.set_isosurface_async(50.0)
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if h._surface_task is None and h._pending_surface_request is None:
        break
app.processEvents()
assert h._surface_actor is not None

# Versioned producers snapshot large masks on a worker. If the source mutates
# between snapshot chunks, a newer request cancels the mixed copy and installs
# only the complete latest mask.
h._start_pending_mask_surface = VolumeViewWidget._start_pending_mask_surface.__get__(h, Harness)
mask_shape = (33, 256, 512)  # 8 MiB chunks produce two copy steps.
allocation_started = threading.Event()
continue_copy = threading.Event()
real_empty = volume_module.np.empty
snapshot_copy_threads = []
def gate_snapshot_allocation(shape, *args, **kwargs):
    if tuple(shape) == mask_shape:
        snapshot_copy_threads.append(QThread.currentThread() == app.thread())
        if QThread.currentThread() != app.thread():
            allocation_started.set()
            if not continue_copy.wait(8):
                raise RuntimeError("timed out waiting to begin mask snapshot")
    return real_empty(shape, *args, **kwargs)
volume_module.np.empty = gate_snapshot_allocation
changing_mask = np.zeros(mask_shape, dtype=np.uint16)
changing_mask[2:5, 40:50, 40:50] = 1
h._volume_np = changing_mask  # keep the large concurrency fixture grid-aligned
handle = h.set_mask_surface_async(
    changing_mask, (1.0, 1.0, 1.0), snapshot_in_worker=True
)
deadline = time.time() + 8
while not allocation_started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert allocation_started.is_set(), "worker did not start the mask snapshot"

class MutateDuringSnapshot(QObject):
    def __init__(self):
        super().__init__()
        self.did_mutate = False

    @Slot(int, int, str)
    def on_progress(self, _value, _total, text):
        if self.did_mutate or "Snapshotting segmentation mask (2/2)" not in text:
            return
        self.did_mutate = True
        changing_mask[2:5, 40:50, 40:50] = 0
        changing_mask[32, 100:110, 100:110] = 1
        h.set_mask_surface_async(
            changing_mask, (1.0, 1.0, 1.0), snapshot_in_worker=True
        )

mutator = MutateDuringSnapshot()
handle.worker.progress_detail.connect(
    mutator.on_progress, Qt.ConnectionType.BlockingQueuedConnection
)
continue_copy.set()
# Only the first allocation is gated; the replacement request must proceed.
volume_module.np.empty = real_empty
deadline = time.time() + 30
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if h._mask_surface_task is None and h._pending_mask_request is None:
        break
app.processEvents()
assert mutator.did_mutate, "source mutation did not overlap worker snapshotting"
assert h.counts[-1] == 100, h.counts
assert 400 not in h.counts, h.counts
assert snapshot_copy_threads and all(value is False for value in snapshot_copy_threads), snapshot_copy_threads

# Arbitrary API callers still get a strict request-time snapshot by default.
h._mask_surface_task = None
stable_source = np.ones((4, 4, 4), dtype=np.uint8)
h._volume_np = stable_source
h._start_pending_mask_surface = lambda: h._pending_mask_request
captured_request = h.set_mask_surface_async(stable_source, (1.0, 1.0, 1.0))
stable_source[:] = 0
assert int(np.count_nonzero(captured_request[0])) == 64
h.shutdown_background()
h.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_segmentation_quick_and_full_statistics_run_in_worker_and_close_cancels(tmp_path):
    code = r'''
import time
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication
from medview import notifications
from medview.mpr.volume_geometry import VolumeGeometry
from medview.segmentation_model import SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([])
shape = (10, 16, 16)
dialog.volume = np.ones(shape, dtype=np.float32)
dialog.geometry = VolumeGeometry(shape=shape)
dialog._spacing_row = dialog._spacing_col = dialog._slice_spacing = 1.0
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.labels[2:6, 4:9, 5:11] = 1
dialog.mask = (dialog.seg_model.labels == 1).astype(np.uint8)
mask_ref = dialog.mask

original_count = np.count_nonzero
count_threads = []
def count_probe(array, *args, **kwargs):
    if array is mask_ref:
        count_threads.append(QThread.currentThread() == app.thread())
    return original_count(array, *args, **kwargs)
np.count_nonzero = count_probe
dialog._update_stats()
deadline = time.time() + 5
while "Mask voxels: 120" not in dialog.stats_label.text() and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
np.count_nonzero = original_count
assert count_threads == [False], count_threads
assert "Mask voxels: 120" in dialog.stats_label.text(), dialog.stats_label.text()

worker_flags = []
original_stats = SegmentationModel.stats_for_label
def stats_probe(model, *args, **kwargs):
    worker_flags.append(QThread.currentThread() == app.thread())
    return original_stats(model, *args, **kwargs)
SegmentationModel.stats_for_label = stats_probe
reported = []
notifications.information = lambda parent, title, message: reported.append((title, message))
dialog._show_segment_stats()
deadline = time.time() + 10
while not reported and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
assert worker_flags and not any(worker_flags), worker_flags
assert reported and "Surface area" in reported[0][1], reported

# Start one more slow report and close immediately; its completion must not
# touch widgets or show a stale result after shutdown.
started = __import__("threading").Event()
def slow_stats(model, *args, **kwargs):
    started.set()
    time.sleep(0.4)
    return original_stats(model, *args, **kwargs)
SegmentationModel.stats_for_label = slow_stats
reported.clear()
dialog._show_segment_stats()
deadline = time.time() + 3
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set()
handle = dialog._segment_report_task
dialog.close()
app.processEvents()
deadline = time.time() + 3
while handle is not None and handle.is_running() and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
app.processEvents()
assert not reported, reported
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_slicer3d_mpr_refresh_runs_off_thread_and_keeps_latest_request(tmp_path):
    code = r'''
import threading
import time
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication, QWidget
import medview.widgets.slicer3d_window as slicer_module
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume

app = QApplication([])

class FakeVolumeView(QWidget):
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)
    statusMessage = Signal(str)
    _vtk_ok = False
    def set_volume_async(self, *args, **kwargs):
        return None
    def shutdown_background(self):
        pass
    def set_camera_view(self, *_args):
        pass

slicer_module.VolumeViewWidget = FakeVolumeView
shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
geometry = VolumeGeometry(shape=shape, spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0)
images = [SimpleNamespace(
    window_center=40.0,
    window_width=400.0,
    modality="CT",
    series_description="test",
    body_part_examined="HEAD",
    dataset=SimpleNamespace(ImagePositionPatient=[0.0, 0.0, float(i)], ProtocolName=""),
) for i in range(shape[0])]
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=geometry,
    spacing_row=1.2,
    spacing_col=0.8,
    spacing_slice=2.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=float(volume.min()),
    max_value=float(volume.max()),
)

real_normalize = slicer_module._normalize_to_u8
normalization_threads = []
started = threading.Event()
def track_normalize(array, wc, ww):
    normalization_threads.append(QThread.currentThread() == app.thread())
    if not started.is_set():
        started.set()
        time.sleep(0.06)
    return real_normalize(array, wc, ww)
slicer_module._normalize_to_u8 = track_normalize

window = slicer_module.Slicer3DWindow(images, prepared_volume=prepared)
deadline = time.time() + 4
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "slicer MPR worker did not start"
window.axial.slider.setValue(6)
window.coronal.slider.setValue(5)
window.sagittal.slider.setValue(7)
window.mode_combo.setCurrentText("MIP")
window.slab_spin.setValue(5)
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if (window._mpr_refresh_task is None
            and window._mpr_pending_request is None
            and not window._mpr_debounce_timer.isActive()):
        break
app.processEvents()
assert normalization_threads and not any(normalization_threads), normalization_threads
assert window.axial.index_label.text() == "7 / 8", window.axial.index_label.text()
assert window.coronal.index_label.text() == "6 / 12", window.coronal.index_label.text()
assert window.sagittal.index_label.text() == "8 / 14", window.sagittal.index_label.text()
window.shutdown_background()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_legacy_mpr_dialog_refresh_is_worker_backed(tmp_path):
    code = r'''
import threading
import time
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication
import medview.widgets.mpr_dialog as mpr_module

app = QApplication([])
dialog = mpr_module.MPRDialog([], standalone=False)
shape = (8, 12, 14)
dialog.volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
dialog._spacing_row = 1.2
dialog._spacing_col = 0.8
dialog._slice_spacing = 2.0
for slider, count, value in (
    (dialog.axial.slider, shape[0], 6),
    (dialog.coronal.slider, shape[1], 5),
    (dialog.sagittal.slider, shape[2], 7),
):
    slider.setRange(0, count - 1)
    slider.setValue(value)
dialog.mode_combo.setCurrentText("MIP")
dialog.slab_spin.setValue(5)

real_normalize = mpr_module._normalize_to_u8
worker_flags = []
started = threading.Event()
def probe(array, wc, ww, **kwargs):
    worker_flags.append(QThread.currentThread() == app.thread())
    started.set()
    return real_normalize(array, wc, ww, **kwargs)
mpr_module._normalize_to_u8 = probe
dialog._refresh_all()
deadline = time.time() + 5
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "MPRDialog sampler did not start"
deadline = time.time() + 8
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if (dialog._mpr_refresh_task is None
            and dialog._mpr_pending_request is None
            and not dialog._mpr_debounce_timer.isActive()):
        break
app.processEvents()
assert worker_flags and not any(worker_flags), worker_flags
assert dialog.axial._crosshair_x == 7 and dialog.axial._crosshair_y == 8
assert dialog.coronal._crosshair_x == 7 and dialog.coronal._crosshair_y == 2
assert dialog.sagittal._crosshair_x == 5 and dialog.sagittal._crosshair_y == 2
dialog.shutdown_background()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_inline_mpr_projection_is_worker_backed_and_latest_slice_wins(tmp_path):
    code = r'''
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QWidget
from medview.main_window import MainWindow

app = QApplication([])
real_make_image = MainWindow._mpr2d_make_qimage
worker_flags = []
started = threading.Event()
def track_make_image(*args, **kwargs):
    worker_flags.append(QThread.currentThread() == app.thread())
    if not started.is_set():
        started.set()
        time.sleep(0.06)
    return real_make_image(*args, **kwargs)
MainWindow._mpr2d_make_qimage = staticmethod(track_make_image)

window = MainWindow()
window._mpr2d_panel = QWidget(window)
window.chk_mpr2d_coronal = QCheckBox(window)
window.chk_mpr2d_sagittal = QCheckBox(window)
window.chk_mpr2d_axial = QCheckBox(window)
for check in (window.chk_mpr2d_coronal, window.chk_mpr2d_sagittal, window.chk_mpr2d_axial):
    check.setChecked(True)
window._mpr2d_coronal_wrap = QWidget(window)
window._mpr2d_sagittal_wrap = QWidget(window)
window._mpr2d_axial_wrap = QWidget(window)
window._mpr2d_coronal_img = QLabel(window)
window._mpr2d_sagittal_img = QLabel(window)
window._mpr2d_axial_img = QLabel(window)
window._mpr2d_coronal_title = QLabel(window)
window._mpr2d_sagittal_title = QLabel(window)
window._mpr2d_axial_title = QLabel(window)
window._mpr2d_info = QLabel(window)

shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
images = []
for z in range(shape[0]):
    images.append(SimpleNamespace(
        path=Path(f"slice_{z}.dcm"),
        rows=shape[1], cols=shape[2],
        pixel_spacing=(1.2, 0.8),
        slice_location=float(z), instance_number=z + 1, frame_index=0,
        frame_meta={}, pixels_loaded=True,
        modality_pixels=volume[z],
        dataset=SimpleNamespace(
            ImagePositionPatient=[0.0, 0.0, float(z)],
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            SliceThickness=1.0,
        ),
    ))
window._current_series = SimpleNamespace(images=images)
window._current_index = 0
window._refresh_mpr2d_views()

deadline = time.time() + 8
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "inline MPR projection did not start"
window._current_index = 6
window._refresh_mpr2d_views()

deadline = time.time() + 15
while time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
    if (window._mpr2d_volume_task is None
            and window._mpr2d_refresh_task is None
            and window._mpr2d_pending_request is None
            and not window._mpr2d_refresh_timer.isActive()
            and "slice 7/8" in window._mpr2d_info.text()):
        break
app.processEvents()
assert worker_flags and not any(worker_flags), worker_flags
assert "slice 7/8" in window._mpr2d_info.text(), window._mpr2d_info.text()
assert window._mpr2d_axial_img.pixmap() is not None
assert window._mpr2d_axial_img.pixmap().width() > 0
assert window._prepared_volume_cache is not None
cached_series, prepared = window._prepared_volume_cache
assert cached_series is window._current_series
assert prepared.volume is window._mpr2d_volume
# Even if the inline MPR fields are cleared, the shared per-series cache avoids
# another decode/stack task for a later MPR or Segmentation workspace.
window._mpr2d_volume = None
window._mpr2d_volume_series_id = None
assert window._ensure_mpr2d_volume() is prepared.volume
assert window._mpr2d_volume_task is None
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_ready_volume_is_shared_with_open_mpr_and_segmentation_workspaces(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.main_window import MainWindow
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
from medview.widgets.mpr_workstation import MPRWorkstation
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
window = MainWindow()
series = SimpleNamespace(images=[object(), object()])
window._current_series = series
shape = (4, 6, 8)
volume = np.zeros(shape, dtype=np.float32)
images = [
    SimpleNamespace(
        window_center=40.0,
        window_width=400.0,
        modality="CT",
        series_description="shared test",
        photometric="MONOCHROME2",
        voi_lut_function="LINEAR",
        dataset=None,
    )
    for _ in range(shape[0])
]
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=VolumeGeometry(shape=shape),
    spacing_row=1.0,
    spacing_col=1.0,
    spacing_slice=1.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=0.0,
    max_value=0.0,
)
mpr = MPRWorkstation([], defer_volume_build=True)
seg = SegmentationDialog([], standalone=False, defer_volume_build=True)
window._mpr_dialog = mpr
window._mpr_tab_series_id = id(series)
window._seg_tab_widget = seg
window._seg_tab_series_id = id(series)

window._remember_prepared_volume(prepared, series)
assert window._prepared_volume_for_series(series) is prepared
assert mpr.engine is not None and mpr.engine.volume is volume
assert seg.volume is volume and seg._prepared_volume is prepared
assert mpr._volume_prepare_task is None
assert seg._volume_prepare_task is None

mpr.shutdown_background()
seg.shutdown_background()
seg.close()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_surface_export_uses_call_time_label_and_mask_snapshots(tmp_path):
    code = r'''
from pathlib import Path
import time
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QFileDialog
from medview.mpr.volume_geometry import VolumeGeometry
from medview.segmentation_model import SegmentationModel
import medview.segmentation_model as model_module
import medview.widgets.segmentation_dialog as segmentation_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 5, 6)
model = SegmentationModel(shape)
model.labels[1:3, 1:3, 1:3] = 1
dialog.seg_model = model
dialog.mask = np.zeros(shape, dtype=np.uint8)
dialog.mask[1:3, 1:3, 1:3] = 1
dialog.mask[0, 0, 0] = 1
dialog.geometry = VolumeGeometry(shape=shape)
out_path = Path(__import__("os").environ["HOME"]) / "surface.stl"
QFileDialog.getSaveFileName = lambda *args, **kwargs: (str(out_path), "STL (*.stl)")

captured = {}
def capture_task(_title, _label, fn, **kwargs):
    captured["work"] = fn
    captured["done"] = kwargs.get("on_done")
dialog._run_io_with_progress = capture_task

snapshot_threads = []
original_empty = np.empty
def track_empty(array_shape, *args, **kwargs):
    if tuple(array_shape) == shape:
        snapshot_threads.append(QThread.currentThread() == app.thread())
    return original_empty(array_shape, *args, **kwargs)
segmentation_module.np.empty = track_empty

mesh_masks = []
def fake_export(path, mask, geometry=None):
    mesh_masks.append(np.array(mask, copy=True))
    Path(path).write_text("mesh", encoding="utf-8")
    return {"triangles": 12, "vertices": 8}
model_module.export_surface_mesh_stl = fake_export

dialog._export_surface()
deadline = time.time() + 5
while "work" not in captured and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
segmentation_module.np.empty = original_empty
assert "work" in captured
assert snapshot_threads and not any(snapshot_threads), snapshot_threads
# Simulate painting after the export snapshot is ready but before file work runs.
model.labels[:] = 0
dialog.mask[:] = 0
result = captured["work"]()
assert result["label_counts"] == [(1, 9)], result["label_counts"]
assert int(mesh_masks[0].sum()) == 9, int(mesh_masks[0].sum())
assert out_path.exists()
dialog.shutdown_background()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_export_sidecar_never_scans_labels_on_gui_thread(tmp_path):
    code = r'''
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
import medview.widgets.segmentation_dialog as segmentation_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
dialog.seg_model = SimpleNamespace(labels=np.ones((8, 8, 8), dtype=np.uint8), segments={})
original_unique = segmentation_module.np.unique
def forbidden_unique(*args, **kwargs):
    raise AssertionError("GUI-thread sidecar fallback scanned a volume")
segmentation_module.np.unique = forbidden_unique
try:
    result = dialog._write_export_sidecar(
        str(Path(__import__("os").environ["HOME"]) / "missing-counts.npy"),
        kind="test",
    )
finally:
    segmentation_module.np.unique = original_unique
assert result is None
assert not (Path(__import__("os").environ["HOME"]) / "missing-counts.npy.summary.json").exists()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_export_snapshot_aborts_if_segmentation_changes_during_copy(tmp_path):
    code = r'''
import os
import threading
import time
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog
from medview.segmentation_model import SegmentationModel
import medview.widgets.segmentation_dialog as segmentation_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (8, 16, 16)
model = SegmentationModel(shape)
model.labels[2:5, 4:9, 5:11] = 1
dialog.seg_model = model
dialog.mask = (model.labels == 1).astype(np.uint8)
out_path = Path(os.environ["HOME"]) / "should-not-exist.stl"
QFileDialog.getSaveFileName = lambda *args, **kwargs: (str(out_path), "STL (*.stl)")
started = threading.Event()
release = threading.Event()
worker_flags = []
original_empty = np.empty
def blocking_empty(array_shape, *args, **kwargs):
    if tuple(array_shape) == shape:
        worker_flags.append(__import__("PySide6.QtCore", fromlist=["QThread"]).QThread.currentThread() == app.thread())
        started.set()
        assert release.wait(5), "snapshot worker was not released"
    return original_empty(array_shape, *args, **kwargs)
segmentation_module.np.empty = blocking_empty
writes = []
dialog._run_io_with_progress = lambda *args, **kwargs: writes.append(args)
alerts = []
segmentation_module.notifications.warning = lambda *args, **kwargs: alerts.append(args)
dialog._export_surface()
deadline = time.time() + 5
while not started.is_set() and time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
assert started.is_set(), "array snapshot did not run in a worker"
model.labels[:] = 0
dialog.mask[:] = 0
dialog.maskChanged.emit(dialog.mask)
release.set()
deadline = time.time() + 5
while not alerts and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
segmentation_module.np.empty = original_empty
assert worker_flags and not any(worker_flags), worker_flags
assert not writes, "file-writing task started with a stale/torn snapshot"
assert alerts and "changed while preparing" in str(alerts[-1]).lower(), alerts
assert not out_path.exists()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_label_and_mask_exports_take_worker_snapshots_before_io(tmp_path):
    code = r'''
import os
import time
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog
from medview.mpr.volume_geometry import VolumeGeometry
from medview.segmentation_model import SegmentationModel
import medview.segmentation.io.nifti_io as nifti_module
import medview.segmentation.io.nrrd_io as nrrd_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 5, 6)
dialog.volume = np.ones(shape, dtype=np.float32)
dialog.geometry = VolumeGeometry(shape=shape)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.labels[1:3, 1:3, 1:3] = 1
dialog.mask = (dialog.seg_model.labels == 1).astype(np.uint8)
root = Path(os.environ["HOME"])
paths = {
    "Export Mask": root / "mask.npy",
    "Export NIfTI": root / "mask.nii.gz",
    "Export NRRD": root / "mask.nrrd",
    "Export labels (.npy)": root / "labels.npy",
    "Save Segmentation Session": root / "session.seg.npz",
}
QFileDialog.getSaveFileName = lambda _parent, title, *_args, **_kwargs: (str(paths[title]), "")
captured = {}
def capture_task(title, _label, fn, **_kwargs):
    captured[title] = fn
dialog._run_io_with_progress = capture_task
nifti_seen = []
nrrd_seen = []
nifti_module.export_labelmap_nifti = lambda _path, labels, **_kwargs: nifti_seen.append(np.array(labels, copy=True))
nrrd_module.save_nrrd = lambda _path, labels, **_kwargs: nrrd_seen.append(np.array(labels, copy=True))

def wait_work(title):
    deadline = time.time() + 5
    while title not in captured and time.time() < deadline:
        app.processEvents(); time.sleep(0.003)
    assert title in captured, f"snapshot did not hand off to {title}"
    return captured.pop(title)

# Plain mask NPY: mutating the live mask after the snapshot must not alter output.
dialog._export_mask()
work = wait_work("Export Mask")
dialog.mask[:] = 0
work()
assert np.count_nonzero(np.load(paths["Export Mask"])) == 8

# NIfTI and NRRD exports use the full multi-label model snapshot, not a later edit.
dialog.mask[:] = 1
dialog._export_nifti()
work = wait_work("Export NIfTI")
dialog.seg_model.labels[:] = 0
work()
assert len(nifti_seen) == 1 and int(nifti_seen[0].sum()) == 120, int(nifti_seen[0].sum())

dialog.mask[:] = 1
dialog.seg_model.labels[:] = 1
dialog._export_nrrd()
work = wait_work("Export NRRD")
dialog.seg_model.labels[:] = 0
work()
assert len(nrrd_seen) == 1 and int(nrrd_seen[0].sum()) == 120, int(nrrd_seen[0].sum())

# Labels bundle and session save share the same worker snapshot path.
dialog.mask[:] = 0
dialog.mask[1:3, 1:3, 1:3] = 1
dialog.seg_model.labels[:] = 0
dialog._export_labels_bundle()
work = wait_work("Export Labels+Meta")
dialog.seg_model.labels[:] = 0
bundle = work()
assert bundle["label_counts"] == [(1, 8)], bundle["label_counts"]
assert np.count_nonzero(np.load(paths["Export labels (.npy)"])) == 8

dialog._save_segmentation_session()
work = wait_work("Save Segmentation Session")
dialog.seg_model.labels[:] = 0
work()
with np.load(paths["Save Segmentation Session"], allow_pickle=False) as saved:
    assert int(saved["labels"].sum()) == 8

dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_segmented_slice_png_export_uses_worker_mask_snapshot(tmp_path):
    code = r'''
import os
import time
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog
from medview.segmentation_model import SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 8, 9)
dialog.volume = np.full(shape, 100.0, dtype=np.float32)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.labels[1:3, 2:6, 3:7] = 1
dialog.mask = (dialog.seg_model.labels == 1).astype(np.uint8)
folder = Path(os.environ["HOME"]) / "segmented_slices"
QFileDialog.getExistingDirectory = lambda *_args, **_kwargs: str(folder)
captured = {}
dialog._run_io_with_progress = lambda _title, _label, fn, **_kwargs: captured.setdefault("work", fn)
dialog._export_segmented_slice_pngs()
deadline = time.time() + 5
while "work" not in captured and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
assert "work" in captured, "segmented-slice snapshot did not complete"
dialog.seg_model.labels[:] = 0
dialog.mask[:] = 0
result = captured["work"]()
assert result["saved"] == 2, result
assert (folder / "seg_slice_z0001.png").exists()
assert (folder / "seg_slice_z0002.png").exists()
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_dicom_seg_export_uses_worker_label_snapshot(tmp_path):
    code = r'''
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog
from medview.segmentation_model import SegmentationModel
import medview.segmentation.io.dicom_seg as dicom_seg_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
dialog = SegmentationDialog([], standalone=False)
shape = (4, 8, 9)
dialog.seg_model = SegmentationModel(shape)
dialog.mask = np.zeros(shape, dtype=np.uint8)
dialog.mask[1:3, 2:6, 3:7] = 1
dialog._volume_images = [SimpleNamespace(dataset=object()) for _ in range(shape[0])]
out_path = Path(os.environ["HOME"]) / "segmentation.dcm"
QFileDialog.getSaveFileName = lambda *_args, **_kwargs: (str(out_path), "DICOM SEG (*.dcm)")
captured = {}
dialog._run_io_with_progress = lambda _title, _label, fn, **_kwargs: captured.setdefault("work", fn)
exported = []
def fake_export(path, mask, **_kwargs):
    exported.append(np.array(mask, copy=True))
    return path
dicom_seg_module.export_dicom_seg = fake_export
dialog._export_dicom_seg()
deadline = time.time() + 5
while "work" not in captured and time.time() < deadline:
    app.processEvents(); time.sleep(0.003)
assert "work" in captured, "DICOM SEG snapshot did not complete"
dialog.seg_model.labels[:] = 0
dialog.mask[:] = 0
captured["work"]()
assert len(exported) == 1 and int(exported[0].sum()) == 32, int(exported[0].sum())
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_segmentation_transform_history_and_slice_previews_are_background_safe(tmp_path):
    code = r'''
import time
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMessageBox
from medview.widgets.segmentation_dialog import SegmentationDialog
import medview.widgets.segmentation_dialog as segmentation_module

app = QApplication([])
QMessageBox.exec = lambda self: QMessageBox.StandardButton.Yes

dlg = SegmentationDialog([])
shape = (5, 12, 12)
dlg.volume = np.zeros(shape, dtype=np.float32)
dlg.volume[1:4, 4:8, 5:9] = 10.0
dlg.seg_model = None
dlg.mask = np.zeros(shape, dtype=np.uint8)
dlg._update_stats = lambda: None
dlg._refresh_all = lambda **kwargs: None
dlg._sync_segment_table = lambda: None
dlg._mark_segment_tool = lambda *args, **kwargs: None
worker_checks = []
real_copy = segmentation_module._copy_array_background
def observe_copy(*args, **kwargs):
    worker_checks.append(QThread.currentThread() != app.thread())
    return real_copy(*args, **kwargs)
segmentation_module._copy_array_background = observe_copy

def wait_tasks():
    deadline = time.time() + 12
    while time.time() < deadline:
        app.processEvents()
        if not getattr(dlg, "_background_tasks", []):
            app.processEvents()
            if not getattr(dlg, "_background_tasks", []):
                return
        time.sleep(0.002)
    raise AssertionError("segmentation worker task did not finish")

# A full-volume threshold now copies and computes off the UI thread.
dlg.thr_min.setValue(9)
dlg.thr_max.setValue(11)
dlg._apply_threshold()
wait_tasks()
assert np.all(dlg.mask[1:4, 4:8, 5:9] == 1)
assert np.count_nonzero(dlg.mask) == 3 * 4 * 4
assert worker_checks and all(worker_checks), worker_checks
threshold_mask = dlg.mask.copy()
# The mask snapshot is stored only after the worker commits; undo/redo roundtrip.
dlg._undo_mask()
assert np.count_nonzero(dlg.mask) == 0
dlg._redo_mask()
assert np.array_equal(dlg.mask, threshold_mask)

# Full-volume mask/model synchronization and active-mask materialization also
# copy/transform on a worker while preserving protected labels.
from medview.segmentation_model import SegmentationModel
model = SegmentationModel(shape)
model.add_segment("Protected segment")
model.active_label = 1
model.labels[0, 0, 0] = 2
model.labels[0, 0, 1] = 1
dlg.seg_model = model
dlg.mask = np.zeros(shape, dtype=np.uint8)
dlg.mask[0, 0, 0:2] = 1
assert dlg._sync_mask_to_model() is True
assert int(model.labels[0, 0, 0]) == 2
assert int(model.labels[0, 0, 1]) == 1
assert int(dlg.mask[0, 0, 0]) == 0
assert dlg._mask_from_model_labels(2) is True
assert int(dlg.seg_model.active_label) == 2
assert np.array_equal(dlg.mask, (model.labels == 2).astype(np.uint8))
assert worker_checks and all(worker_checks), worker_checks

# No-model propagation uses the slice fallback without indexing None labels.
dlg.seg_model = None
dlg._history.clear(); dlg._redo.clear()
dlg.mask = np.zeros(shape, dtype=np.uint8)
dlg.mask[2, 3:6, 4:8] = 1
dlg.axial.slider.setValue(2)
dlg.propagate_n_spin.setValue(1)
dlg.protect_other_labels_chk.setChecked(False)
original = dlg.mask.copy()
dlg._propagate_slices_n()
wait_tasks()
assert np.array_equal(dlg.mask[1], original[2])
assert np.array_equal(dlg.mask[3], original[2])
propagated = dlg.mask.copy()
dlg._undo_mask()
assert np.array_equal(dlg.mask, original)
dlg._redo_mask()
assert np.array_equal(dlg.mask, propagated)

# Interpolation preview and apply also work when there is no model labelmap.
if segmentation_module._SKIMAGE_OK:
    dlg._history.clear(); dlg._redo.clear()
    dlg.mask = np.zeros(shape, dtype=np.uint8)
    dlg.mask[0, 2:7, 2:7] = 1
    dlg.mask[2, 2:7, 2:7] = 1
    dlg.propagate_n_spin.setValue(2)
    dlg.protect_other_labels_chk.setChecked(True)
    before = dlg.mask.copy()
    dlg._interpolate_slices()
    wait_tasks()
    assert np.array_equal(dlg.mask[1], before[0])
    interpolated = dlg.mask.copy()
    dlg._undo_mask()
    assert np.array_equal(dlg.mask, before)
    dlg._redo_mask()
    assert np.array_equal(dlg.mask, interpolated)

segmentation_module._copy_array_background = real_copy
dlg.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code, timeout=240)
    assert result.returncode == 0, result.stderr[-5000:]
    assert "OK" in result.stdout


def test_session_and_mask_import_array_preparation_is_worker_side(tmp_path):
    code = r'''
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(8)
import json
import time
from pathlib import Path
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from medview import notifications
from medview.segmentation_model import SegmentationModel
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
worker_thread_flags = []
track_array_preparation = False
real_clip = np.clip
def observe_clip(*args, **kwargs):
    if track_array_preparation:
        worker_thread_flags.append(QThread.currentThread() != app.thread())
    return real_clip(*args, **kwargs)
np.clip = observe_clip
QMessageBox.exec = lambda self: QMessageBox.StandardButton.Ok
notifications.question = lambda *args, **kwargs: QMessageBox.StandardButton.Yes
notifications.information = lambda *args, **kwargs: None
notifications.warning = lambda *args, **kwargs: None

dlg = SegmentationDialog([])
shape = (4, 10, 10)
dlg.volume = np.zeros(shape, dtype=np.float32)
dlg.seg_model = SegmentationModel(shape)
dlg.seg_model.add_segment("Second")
dlg.seg_model.active_label = 1
dlg.mask = np.zeros(shape, dtype=np.uint8)
dlg._refresh_all = lambda **kwargs: None
dlg._update_stats = lambda: None
dlg._sync_segment_combo = lambda: None
dlg._sync_segment_style_fields = lambda: None
dlg._sync_segment_table = lambda: None
dlg._apply_imported_seg_metadata = lambda meta: None
dlg._geometry_manifest_dict = lambda: {}

def wait_tasks():
    deadline = time.time() + 15
    while time.time() < deadline:
        app.processEvents()
        if not getattr(dlg, "_background_tasks", []):
            app.processEvents()
            if not getattr(dlg, "_background_tasks", []):
                return
        time.sleep(0.002)
    raise AssertionError("import worker task did not finish")

labels = np.zeros(shape, dtype=np.float32)
labels[0, 1:3, 1:3] = 1
labels[2, 6:8, 6:8] = 2
session_path = Path("%s") / "worker_session.seg.npz"
meta = {"active_label": 2, "segments": [
    {"label": 1, "name": "One", "algorithm_type": "MANUAL"},
    {"label": 2, "name": "Two", "algorithm_type": "MANUAL"},
]}
np.savez_compressed(session_path, labels=labels, meta_json=np.asarray(json.dumps(meta)))
QFileDialog.getOpenFileName = lambda *args, **kwargs: (str(session_path), "")
track_array_preparation = True
print("session-start", flush=True)
dlg._load_segmentation_session()
print("session-return", flush=True)
wait_tasks()
track_array_preparation = False
print("session-done", flush=True)
assert worker_thread_flags and all(worker_thread_flags), worker_thread_flags
worker_thread_flags.clear()
assert np.array_equal(dlg.seg_model.labels, labels)
assert dlg.seg_model.active_label == 2
assert np.count_nonzero(dlg.mask) == 4
session_mask = dlg.mask.copy()
print("session-undo-start", flush=True)
dlg._undo_mask()
print("session-undo-done", flush=True)
assert np.count_nonzero(dlg.seg_model.labels) == 0
dlg._redo_mask()
print("session-redo-done", flush=True)
assert np.array_equal(dlg.seg_model.labels, labels)
assert np.array_equal(dlg.mask, session_mask)

# Mask import preserves multi-label model data, computes its active mask, and
# avoids full-volume conversion/unique scans in the GUI completion callback.
dlg._history.clear(); dlg._redo.clear()
mask_path = Path("%s") / "worker_mask.npy"
imported = np.zeros(shape, dtype=np.float32)
imported[1, 2:4, 2:4] = 1
imported[3, 5:7, 5:7] = 2
np.save(mask_path, imported)
QFileDialog.getOpenFileName = lambda *args, **kwargs: (str(mask_path), "")
track_array_preparation = True
print("mask-start", flush=True)
dlg._import_mask_file()
print("mask-return", flush=True)
wait_tasks()
track_array_preparation = False
print("mask-done", flush=True)
assert worker_thread_flags and all(worker_thread_flags), worker_thread_flags
assert np.array_equal(dlg.seg_model.labels, imported)
assert dlg.seg_model.active_label == 1
assert np.count_nonzero(dlg.mask) == 4
assert dlg.seg_model.segments[1].name == "One"
assert dlg.seg_model.segments[2].name == "Two"

dlg.close()
app.processEvents()
print("OK")
''' % (str(tmp_path), str(tmp_path))
    try:
        result = _run_offscreen(tmp_path, code, timeout=45)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        raise AssertionError(
            f"Offscreen child timed out.\nstdout:\n{out}\nstderr:\n{err}"
        ) from exc
    assert result.returncode == 0, result.stderr[:5000] + "\n--- stderr tail ---\n" + result.stderr[-5000:] + "\n" + result.stdout[-3000:]
    assert "OK" in result.stdout
