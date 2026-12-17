"""Navigation responsiveness and unchanged-plane caching regressions."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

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


def test_linked_crosshair_moves_before_plane_resampling(tmp_path):
    code = r'''
import time
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.volume_preparation import PreparedVolume
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.mpr_workstation import MPRWorkstation

app = QApplication([])
shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
geometry = VolumeGeometry(shape=shape, spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0)
images = [SimpleNamespace(window_center=40.0, window_width=400.0, modality="CT", series_description="test") for _ in range(2)]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0,
    slice_spacing_report={}, decode_errors=[],
    min_value=float(volume.min()), max_value=float(volume.max()),
)
workstation = MPRWorkstation([])
workstation._install_prepared_volume(prepared)
workstation._refresh_all()

def wait_for_refresh():
    deadline = time.time() + 10
    while time.time() < deadline:
        app.processEvents()
        if (workstation._mpr_task is None
                and workstation._mpr_pending_request is None
                and not workstation._mpr_debounce_timer.isActive()):
            app.processEvents()
            return
        time.sleep(0.003)
    raise AssertionError("MPR refresh did not finish")

wait_for_refresh()
old_pixmap_key = workstation.axial.image_label.pixmap().cacheKey()
old_point = workstation.axial._crosshair_uv
# A sub-voxel move updates the overlay without queueing plane extraction.
z, y, x = workstation.engine.crosshair_voxel()
generation = workstation._mpr_generation
workstation._on_point_picked(
    "axial", geometry.voxel_to_patient(z + 0.1, y + 0.1, x + 0.1)
)
assert workstation._mpr_generation == generation
assert not workstation._mpr_debounce_timer.isActive()
point = geometry.voxel_to_patient(6, 5, 7)
# This handler updates only the crosshair overlay synchronously; it schedules
# the expensive image-plane refresh for later.
workstation._on_point_picked("axial", point)
assert workstation.axial._crosshair_uv != old_point
assert np.allclose(workstation.axial._crosshair_uv, (7.0, 5.0)), workstation.axial._crosshair_uv
assert workstation.axial.image_label.pixmap().cacheKey() == old_pixmap_key
workstation.shutdown_background()
workstation.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_interactive_mpr_requests_are_frame_coalesced_not_trailing_debounced(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.volume_preparation import PreparedVolume
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.mpr_workstation import MPRWorkstation

class ManualTimer:
    def __init__(self):
        self.active = False
        self.start_count = 0
    def isActive(self):
        return self.active
    def start(self):
        self.active = True
        self.start_count += 1
    def stop(self):
        self.active = False

app = QApplication([])
shape = (8, 12, 14)
volume = np.zeros(shape, dtype=np.float32)
geometry = VolumeGeometry(shape=shape)
images = [SimpleNamespace(window_center=40.0, window_width=400.0) for _ in range(2)]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.0, spacing_col=1.0, spacing_slice=1.0,
    slice_spacing_report={}, decode_errors=[], min_value=0.0, max_value=0.0,
)
workstation = MPRWorkstation([])
workstation._install_prepared_volume(prepared)
timer = ManualTimer()
workstation._mpr_debounce_timer = timer

workstation._refresh_all()
first_generation = workstation._mpr_pending_request["generation"]
workstation.engine.set_crosshair_voxel(5, 7, 9)
workstation._refresh_all()
latest = workstation._mpr_pending_request
assert latest["generation"] > first_generation
assert latest["engine"].crosshair_voxel() == (5.0, 7.0, 9.0)
assert timer.start_count == 1, timer.start_count
workstation.shutdown_background()
workstation.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_standard_crosshair_navigation_updates_changed_planes_in_next_frame(tmp_path):
    code = r'''
import time
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.volume_preparation import PreparedVolume
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.mpr_workstation import MPRWorkstation

app = QApplication([])
shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
geometry = VolumeGeometry(shape=shape)
images = [SimpleNamespace(window_center=40.0, window_width=400.0) for _ in range(2)]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.0, spacing_col=1.0, spacing_slice=1.0,
    slice_spacing_report={}, decode_errors=[],
    min_value=float(volume.min()), max_value=float(volume.max()),
)
workstation = MPRWorkstation([])
workstation._install_prepared_volume(prepared)

def wait_for_initial_refresh():
    deadline = time.time() + 10
    while time.time() < deadline:
        app.processEvents()
        if (workstation._mpr_task is None
                and workstation._mpr_pending_request is None
                and not workstation._mpr_debounce_timer.isActive()):
            return
        time.sleep(0.002)
    raise AssertionError("initial MPR refresh did not finish")

workstation._refresh_all()
wait_for_initial_refresh()
views = (workstation.axial, workstation.coronal, workstation.sagittal)
old_keys = tuple(view.image_label.pixmap().cacheKey() for view in views)
z, y, x = workstation.engine.crosshair_voxel()
zi = int(round(z))
yi = min(shape[1] - 1, int(round(y)) + 1)
xi = min(shape[2] - 1, int(round(x)) + 1)
# Axial Z is unchanged; the coronal and sagittal planes need new slices.
workstation._on_point_picked("axial", geometry.voxel_to_patient(zi, yi, xi))
assert tuple(view.image_label.pixmap().cacheKey() for view in views) == old_keys

deadline = time.time() + 5
while time.time() < deadline and workstation._mpr_debounce_timer.isActive():
    app.processEvents(); time.sleep(0.002)
app.processEvents()
new_keys = tuple(view.image_label.pixmap().cacheKey() for view in views)
assert new_keys[0] == old_keys[0], (old_keys, new_keys)
assert new_keys[1] != old_keys[1] and new_keys[2] != old_keys[2], (old_keys, new_keys)
assert workstation._mpr_task is None, "standard orthogonal navigation should not wait on a worker"
assert workstation._mpr_pending_request is None
workstation.shutdown_background()
workstation.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_mpr_reuses_cached_orthogonal_planes_when_slice_index_is_unchanged(tmp_path):
    code = r'''
import time
from types import SimpleNamespace
import numpy as np
from medview.mpr.mpr_engine import MPREngine
from medview.volume_preparation import PreparedVolume
from medview.mpr.volume_geometry import VolumeGeometry
from PySide6.QtWidgets import QApplication
from medview.widgets.mpr_workstation import MPRWorkstation

app = QApplication([])
shape = (8, 12, 14)
volume = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
geometry = VolumeGeometry(shape=shape, spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0)
images = [SimpleNamespace(window_center=40.0, window_width=400.0, modality="CT", series_description="test") for _ in range(2)]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.2, spacing_col=0.8, spacing_slice=2.0,
    slice_spacing_report={}, decode_errors=[],
    min_value=float(volume.min()), max_value=float(volume.max()),
)
workstation = MPRWorkstation([])
workstation._install_prepared_volume(prepared)
workstation.fourth_combo.blockSignals(True)
workstation.fourth_combo.setCurrentText("CPR Straightened")
workstation.fourth_combo.blockSignals(False)
original = MPREngine.extract_plane
calls = []
def counted_extract(engine, plane):
    calls.append(plane.name)
    return original(engine, plane)
MPREngine.extract_plane = counted_extract

def wait_for_refresh():
    deadline = time.time() + 10
    while time.time() < deadline:
        app.processEvents()
        if (workstation._mpr_task is None
                and workstation._mpr_pending_request is None
                and not workstation._mpr_debounce_timer.isActive()):
            app.processEvents()
            return
        time.sleep(0.003)
    raise AssertionError("MPR refresh did not finish")

workstation._refresh_all()
wait_for_refresh()
assert len(calls) == 3, calls
initial_pixmaps = tuple(
    view.image_label.pixmap().cacheKey()
    for view in (workstation.axial, workstation.coronal, workstation.sagittal)
)
# Sub-voxel crosshair movement stays on the same rounded slice in each plane.
z, y, x = workstation.engine.crosshair_voxel()
workstation.engine.crosshair_patient = geometry.voxel_to_patient(z + 0.1, y + 0.1, x + 0.1)
workstation._refresh_all()
wait_for_refresh()
assert len(calls) == 3, calls
assert tuple(
    view.image_label.pixmap().cacheKey()
    for view in (workstation.axial, workstation.coronal, workstation.sagittal)
) == initial_pixmaps, "unchanged planes should not be rescaled/reinstalled"
# Moving only through Z changes the axial image; coronal and sagittal images
# are independent of the cursor's in-plane Z coordinate and remain cached.
workstation.engine.set_crosshair_voxel(z + 1, y, x)
workstation._refresh_all()
wait_for_refresh()
assert calls == ["Axial", "Coronal", "Sagittal", "Axial"], calls
workstation.shutdown_background()
workstation.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout
