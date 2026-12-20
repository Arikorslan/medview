"""Regression tests for the OpenGL-independent 3D preview renderer."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_offscreen(tmp_path: Path, code: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=str(ROOT),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def test_cpu_raycaster_draws_volume_and_binary_and_multilabel_surfaces(tmp_path):
    code = r'''
import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication
from medview.widgets.cpu_3d_renderer import Cpu3DRenderer, _smooth_binary_preview

app = QApplication([])
size = 40
z, y, x = np.ogrid[:size, :size, :size]
radius_squared = (z - 19.5) ** 2 + (y - 19.5) ** 2 + (x - 19.5) ** 2
volume = np.full((size, size, size), -1000, dtype=np.int16)
volume[radius_squared < 15 ** 2] = 800
mask = np.zeros_like(volume, dtype=np.uint8)
mask[radius_squared < 12 ** 2] = 1
noisy_preview = np.zeros((24, 24, 24), dtype=np.uint8)
noisy_preview[4:20, 4:20, 4:20] = 1
noisy_preview[7, 7, 7] = 0
smoothed_preview = _smooth_binary_preview(noisy_preview)
assert noisy_preview[7, 7, 7] == 0, "preview smoothing must not mutate source masks"
assert smoothed_preview[7, 7, 7] == 1, "small interior holes should be smoothed"
renderer = Cpu3DRenderer()
renderer.resize(180, 180)
origin = np.asarray((31.0, -52.0, 17.0))
direction = np.eye(3)
renderer.set_volume(
    volume,
    spacing_xyz=(0.7, 1.1, 2.0),
    scalar_range=(-1000, 800),
    origin_xyz=origin,
    direction_xyz=direction,
)
# Geometry is snapshotted; mutating caller-owned arrays must not corrupt the
# affine/origin relationship held by the renderer.
origin[:] = 0.0
direction[:] = 0.0
assert np.array_equal(renderer._origin_xyz, (31.0, -52.0, 17.0))
assert np.array_equal(renderer._direction_xyz, np.eye(3))
renderer.set_volume_visible(False)
renderer.set_binary_mask(mask, color=(1.0, 0.0, 0.0), opacity=0.85,
                         spacing_xyz=(0.7, 1.1, 2.0),
                         origin_xyz=(31.0, -52.0, 17.0))
frame = renderer.render_frame(180, 180)
red_pixels = (frame[:, :, 0] > 180) & (frame[:, :, 1] < 100) & (frame[:, :, 2] < 100)
assert int(np.count_nonzero(red_pixels)) > 100
picked = []
renderer.pointPicked.connect(lambda x, y, z: picked.append((x, y, z)))
renderer._pick_segmentation(QPoint(90, 90))
assert len(picked) == 1, picked
assert np.all(np.isfinite(picked[0]))
assert np.allclose(renderer._segmentation_affine @ np.array([0.0, 0.0, 0.0])
                   + renderer._segmentation_origin, (31.0, -52.0, 17.0))
wide_frame = renderer.render_frame(720, 500)
assert wide_frame.shape[:2] == (250, 360), wide_frame.shape
renderer.set_camera_view("posterior")
assert renderer._last_ray_state is None
renderer._pick_segmentation(QPoint(90, 90))
assert len(picked) == 1, "pick should not use stale camera rays"

nonfinite_mask = mask.astype(np.float32)
nonfinite_mask[0, 0, 0] = np.nan
try:
    renderer.set_binary_mask(nonfinite_mask)
except ValueError:
    pass
else:
    raise AssertionError("non-finite mask values should be rejected")
try:
    renderer.set_binary_mask(mask, spacing_xyz=(0.0, 1.0, 1.0))
except ValueError:
    pass
else:
    raise AssertionError("invalid segmentation spacing should be rejected")
renderer._pan_x = 1e9
assert np.all(renderer.render_frame(120, 120)[..., :3] == (16, 19, 24))
assert renderer._last_ray_state is None
renderer._pan_x = 0.0

labels = np.zeros_like(mask)
labels[5:18, 6:17, 7:18] = 1
labels[23:35, 22:34, 24:36] = 2
labels_for_renderer = labels.copy()
segment_count, voxel_count = renderer.set_multi_label_mask(
    labels_for_renderer,
    [
        {"label": 1, "name": "Liver", "color": "#00ff00", "opacity": 0.9},
        {"label": 2, "name": "Kidney", "color": (0.1, 0.3, 1.0), "opacity": 0.9},
    ],
    spacing_xyz=(0.7, 1.1, 2.0),
    origin_xyz=(31.0, -52.0, 17.0),
)
assert segment_count == 2
assert voxel_count == int(np.count_nonzero(labels))
labels_for_renderer[:] = 0
assert np.array_equal(renderer._segmentation_data, labels)
assert np.count_nonzero(renderer._segmentation_boundary) > 0
multilabel = renderer.render_frame(180, 180)
green_pixels = (multilabel[:, :, 1] > multilabel[:, :, 0] * 1.4) & (multilabel[:, :, 1] > multilabel[:, :, 2] * 1.4)
blue_pixels = (multilabel[:, :, 2] > multilabel[:, :, 0] * 1.3) & (multilabel[:, :, 2] > multilabel[:, :, 1] * 1.2)
assert np.count_nonzero(green_pixels) > 20
assert np.count_nonzero(blue_pixels) > 20

renderer.set_camera_view("anterior")
anterior = renderer.render_frame(180, 180)
assert not np.array_equal(multilabel, anterior)
renderer.set_clip_percent(20, 80)
clipped = renderer.render_frame(180, 180)
assert clipped.shape == anterior.shape
renderer.set_isosurface(300)
assert renderer._surface_boundary is not None
renderer.clear_surface()
renderer.clear_segmentation()
renderer.shutdown()
empty_renderer = Cpu3DRenderer()
empty_renderer.set_volume(np.full((8, 8, 8), np.nan, dtype=np.float32))
assert empty_renderer._scalar_range == (0.0, 1.0)
empty_renderer.shutdown()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_volume_view_uses_cpu_renderer_without_vtk_and_keeps_segmentation_workflows(tmp_path):
    code = r'''
import time
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
import medview.widgets.volume_view as volume_module

app = QApplication([])
volume_module._VTK_OK = False
view = volume_module.VolumeViewWidget()
assert view.vtk_widget is None
assert view.cpu_fallback_active
view.resize(520, 500)
view.show()

size = 40
z, y, x = np.ogrid[:size, :size, :size]
r2 = (z - 19.5) ** 2 + (y - 19.5) ** 2 + (x - 19.5) ** 2
volume = np.full((size, size, size), -1000, dtype=np.float32)
volume[r2 < 15 ** 2] = 800
volume[0, 0, 0] = np.nan
ready_loop = QEventLoop()
view.volumeReady.connect(ready_loop.quit)
view.set_volume_async(
    volume,
    (0.7, 1.1, 2.0),
    origin_xyz=(31.0, -52.0, 17.0),
)
QTimer.singleShot(15000, ready_loop.quit)
ready_loop.exec()
assert view.has_volume()
assert view.cpu_fallback_active
assert view._cpu_renderer._scalar_range == (-1000.0, 800.0)

mask = np.zeros_like(volume, dtype=np.uint8)
mask[r2 < 11 ** 2] = 1
mask_counts = []
view.maskSurfaceReady.connect(mask_counts.append)
view.set_mask_surface_async(mask, (0.7, 1.1, 2.0), color=(1, 0, 0), opacity=0.8,
                            origin_xyz=(31.0, -52.0, 17.0))
assert mask_counts == [int(np.count_nonzero(mask))]

segment_counts = []
view.segmentSurfacesReady.connect(lambda n, count: segment_counts.append((n, count)))
labels = np.zeros_like(mask)
labels[5:15, 5:15, 5:15] = 1
labels[24:34, 24:34, 24:34] = 2
view.set_segment_surfaces_async(
    labels,
    [
        {"label": 1, "name": "Liver", "color": "#00ff00", "opacity": 0.7},
        {"label": 2, "name": "Kidney", "color": "#3366ff", "opacity": 0.7},
    ],
    (0.7, 1.1, 2.0),
    origin_xyz=(31.0, -52.0, 17.0),
)
assert segment_counts == [(2, 2000)]
view.set_camera_view("superior")
view.clip_min.setValue(15)
view.clip_max.setValue(85)
view.set_isosurface_async(300)
view.chk_volume.setChecked(False)
view.chk_volume.setChecked(True)
view.chk_mask.setChecked(False)
view.chk_mask.setChecked(True)
# Capture synchronously after state changes; do not depend on the debounce timer.
import tempfile
from pathlib import Path
from PySide6.QtGui import QImage
immediate_path = Path(tempfile.gettempdir()) / "medview_cpu_3d_immediate.png"
assert view.capture_screenshot(str(immediate_path))
immediate_image = QImage(str(immediate_path))
assert not immediate_image.isNull()
assert max(immediate_image.width(), immediate_image.height()) <= 360
immediate_path.unlink(missing_ok=True)
# Let the independent Qt/NumPy paint timer render the current preview.
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
import tempfile
from pathlib import Path
path = Path(tempfile.gettempdir()) / "medview_cpu_3d_test.png"
assert view.capture_screenshot(str(path))
assert path.exists() and path.stat().st_size > 1000
path.unlink(missing_ok=True)
view.shutdown_background()
view.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_standalone_popup_uses_cpu_fallback_for_binary_and_multilabel_masks(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
import medview.widgets.volume_view as volume_module

app = QApplication([])
volume_module._VTK_OK = False
from medview.widgets.standalone_3d_popup import Standalone3DPopup

shape = (32, 32, 32)
z, y, x = np.ogrid[:32, :32, :32]
radius = (z - 15.5) ** 2 + (y - 15.5) ** 2 + (x - 15.5) ** 2
volume = np.full(shape, -1000, dtype=np.int16)
volume[radius < 14 ** 2] = 700
labels = np.zeros(shape, dtype=np.uint8)
labels[5:14, 6:15, 7:16] = 1
labels[19:28, 18:27, 17:26] = 2
mask = (labels == 1).astype(np.uint8)
geometry = SimpleNamespace(
    origin=np.array([12.0, -8.0, 31.0]),
    direction_matrix_xyz=np.eye(3),
)
prepared = SimpleNamespace(
    geometry=geometry,
    spacing_col=0.8,
    spacing_row=1.2,
    spacing_slice=2.0,
    images=[SimpleNamespace(modality="CT")],
    volume=volume,
    min_value=-1000.0,
    max_value=700.0,
)
styles = [
    {"label": 1, "name": "Liver", "color": "#ff5533", "opacity": 0.85, "visible": True},
    {"label": 2, "name": "Kidney", "color": "#35cc77", "opacity": 0.75, "visible": True},
]
popup = Standalone3DPopup(
    prepared,
    mask_volume=mask,
    label_volume=labels,
    segment_styles=styles,
    mask_color="#4488ff",
    mask_visible=True,
)
view = popup.volume_view
assert view.cpu_fallback_active and view.vtk_widget is None
segment_results = []
view.segmentSurfacesReady.connect(lambda count, voxels: segment_results.append((count, voxels)))
ready_loop = QEventLoop()
view.volumeReady.connect(ready_loop.quit)
QTimer.singleShot(15000, ready_loop.quit)
ready_loop.exec()
assert view.has_volume()
assert segment_results == [(2, 2 * 9 * 9 * 9)], segment_results
assert view._cpu_renderer._segmentation_data is not None
assert np.allclose(view._cpu_renderer._segmentation_styles[0]["color"], (1.0, 85 / 255, 51 / 255))

# If there is no visible labeled-surface set, the popup still installs its
# selected binary mask into the same CPU view.
popup.update_segmentation(
    mask_volume=mask,
    label_volume=None,
    segment_styles=[],
    mask_color="#4488ff",
    mask_opacity=0.65,
    mask_visible=True,
)
assert len(view._cpu_renderer._segmentation_styles) == 1
assert view._cpu_renderer._segmentation_voxel_count == int(np.count_nonzero(mask))
view.set_camera_view("anterior")
view.clip_min.setValue(10)
view.clip_max.setValue(90)
frame = view._cpu_renderer.render_frame(120, 120)
assert frame.shape == (120, 120, 4)
assert np.count_nonzero(frame[..., :3]) > 0
popup.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_slicer_window_routes_multilabel_segmentation_to_cpu_renderer(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
import medview.widgets.volume_view as volume_module

app = QApplication([])
volume_module._VTK_OK = False
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
from medview.widgets.slicer3d_window import Slicer3DWindow

shape = (12, 16, 20)
volume = np.zeros(shape, dtype=np.float32)
labels = np.zeros(shape, dtype=np.uint8)
labels[2:6, 3:8, 4:9] = 1
labels[7:11, 9:14, 11:17] = 2
mask = (labels == 1).astype(np.uint8)
images = [
    SimpleNamespace(
        window_center=40.0,
        window_width=400.0,
        modality="CT",
        series_description="synthetic",
        study_description="",
        body_part_examined="ABDOMEN",
        frame_index=0,
        slice_location=float(index),
        dataset=SimpleNamespace(
            ImagePositionPatient=[0.0, 0.0, float(index)],
            ProtocolName="",
        ),
    )
    for index in range(shape[0])
]
geometry = VolumeGeometry(shape=shape)
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=geometry,
    spacing_row=1.0,
    spacing_col=1.0,
    spacing_slice=1.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=0.0,
    max_value=0.0,
)
styles = [
    {"label": 1, "name": "Liver", "color": "#ff8000", "opacity": 0.8, "visible": True},
    {"label": 2, "name": "Kidney", "color": "#20a0f0", "opacity": 0.7, "visible": True},
]
window = Slicer3DWindow(
    images,
    mask_volume=mask,
    prepared_volume=prepared,
    standalone=False,
    segment_label_volume=labels,
    segment_styles=styles,
)
view = window.volume_view
assert view.cpu_fallback_active and view.vtk_widget is None
segment_results = []
view.segmentSurfacesReady.connect(lambda count, voxels: segment_results.append((count, voxels)))
ready_loop = QEventLoop()
view.volumeReady.connect(ready_loop.quit)
QTimer.singleShot(15000, ready_loop.quit)
ready_loop.exec()
assert view.has_volume()
assert segment_results == [(2, 4 * 5 * 5 + 4 * 5 * 6)], segment_results
assert view._cpu_renderer._segmentation_voxel_count == segment_results[0][1]
assert "Visible structures: 2" in window.seg_info.text()
view.set_camera_view("posterior")
window.shutdown_background()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_qt_current_context_check_uses_qt6_static_api():
    from medview.widgets.volume_view import _qt_context_is_current

    class FakeContext:
        def isValid(self):
            return True

    context = FakeContext()
    assert _qt_context_is_current(context, current_context=context)
    assert not _qt_context_is_current(context, current_context=object())
    assert not _qt_context_is_current(None, current_context=context)


def test_missing_qt_opengl_context_automatically_switches_to_cpu(tmp_path):
    code = r'''
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
view = VolumeViewWidget()
view.resize(480, 420)
view.set_volume(np.zeros((16, 16, 16), dtype=np.int16), (1, 1, 1),
                scalar_range=(-1000, 2000))
view.show()
QTest.qWait(2500)
assert view._vtk_ok
assert view.cpu_fallback_active
assert view.has_volume()
assert view._cpu_render_reason
view.shutdown_background()
view.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code, timeout=45)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout
