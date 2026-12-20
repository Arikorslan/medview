"""3D organ preview geometry, segmentation overlay, and linked-pick regressions."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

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
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def test_segmentation_dialog_opens_and_updates_named_3d_preview(tmp_path):
    code = r'''
import numpy as np
from PySide6.QtWidgets import QApplication
from medview.segmentation_model import SegmentDef, SegmentationModel
import medview.widgets.slicer3d_window as slicer_module
import medview.widgets.standalone_3d_popup as popup_module
from medview.widgets.segmentation_dialog import SegmentationDialog

app = QApplication([])
created = []
popup_created = []

class Fake3DWindow:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.updates = []
        self.segment_updates = []
        self._closing = False
        created.append(self)
    def apply_theme(self, *_args): pass
    def show(self): pass
    def raise_(self): pass
    def activateWindow(self): pass
    def set_mask(self, *args, **kwargs): self.updates.append((args, kwargs))
    def set_segments(self, labels, styles): self.segment_updates.append((labels, styles))
    def clear_active_mask_overlay(self): self.updates.append(("clear-active", {}))
    def clear_mask(self): self.updates.append(("clear", {}))
    def shutdown_background(self): self._closing = True
    def close(self): pass

class FakePopup:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.updates = []
        self._closing = False
        self.closed = False
        popup_created.append(self)
    def show(self): pass
    def raise_(self): pass
    def activateWindow(self): pass
    def update_segmentation(self, **kwargs): self.updates.append(kwargs)
    def shutdown_background(self): self._closing = True
    def close(self): self.closed = True

slicer_module.Slicer3DWindow = Fake3DWindow
popup_module.Standalone3DPopup = FakePopup
dialog = SegmentationDialog([], standalone=False)
shape = (3, 4, 5)
dialog.volume = np.zeros(shape, dtype=np.float32)
dialog.seg_model = SegmentationModel(shape)
dialog.seg_model.segments = {
    2: SegmentDef(label=2, name="Liver", color="#ff8000", opacity=0.6)
}
dialog.seg_model.active_label = 2
dialog.seg_model.labels[0, 0, 0] = 2
dialog.mask = np.zeros(shape, dtype=np.uint8)
dialog.mask[1, 2, 3] = 1
assert dialog.btn_preview_3d.text() == "3D Organ View"
assert dialog.btn_popup_3d.accessibleName() == "Pop Out 3D"
assert "Pop Out 3D" in dialog.btn_popup_3d.toolTip()
dialog.btn_preview_3d.click()
assert len(created) == 1
assert created[0].kwargs["mask_name"] == "Liver"
assert created[0].kwargs["mask_color"] == "#ff8000"
assert created[0].kwargs["mask_opacity"] == 0.6
assert created[0].kwargs["mask_visible"] is True
assert created[0].kwargs["active_mask_visible"] is True
assert created[0].kwargs.get("segment_label_volume") is None
assert created[0].kwargs.get("segment_styles") is None
updated = np.ones(shape, dtype=np.uint8)
dialog.mask = updated
dialog.seg_model.segments[2].opacity = 0.25
dialog.seg_model.segments[2].visible = False
dialog._sync_preview_window()
assert created[0].updates[-1][0][0] is updated
assert created[0].updates[-1][1]["name"] == "Liver"
assert created[0].updates[-1][1]["opacity"] == 0.25
assert created[0].updates[-1][1]["visible"] is False
assert created[0].segment_updates == []
dialog._prepared_volume = object()
dialog.btn_popup_3d.click()
assert len(popup_created) == 1
assert popup_created[0].args[0] is dialog._prepared_volume
assert popup_created[0].kwargs["title"] == "3D Model — Liver"
assert popup_created[0].kwargs["mask_visible"] is False
assert dialog._preview_window is None
popup_mask = np.full(shape, 2, dtype=np.uint8)
dialog.mask = popup_mask
dialog.seg_model.segments[2].visible = True
dialog._sync_preview_window()
assert popup_created[0].updates[-1]["mask_volume"] is popup_mask
assert popup_created[0].updates[-1]["label_volume"] is None
assert popup_created[0].updates[-1]["segment_styles"] is None
dialog.shutdown_background()
assert popup_created[0]._closing is True
assert popup_created[0].closed is True
dialog.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_vtk_volume_and_mask_mesh_use_patient_space_affine(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
import numpy as np
import vtk
from vtk.util import numpy_support
from medview.mpr.volume_geometry import VolumeGeometry
from medview.widgets.volume_view import _numpy_to_vtk_image

shape = (5, 8, 9)
geometry = VolumeGeometry(
    shape=shape,
    origin=np.array([31.0, -52.0, 17.0]),
    row_dir=np.array([0.0, 1.0, 0.0]),
    col_dir=np.array([0.0, 0.0, 1.0]),
    slice_dir=np.array([0.5, 0.0, np.sqrt(0.75)]),
    spacing_row=1.7,
    spacing_col=0.6,
    spacing_slice=2.2,
)
spacing_xyz = (geometry.spacing_col, geometry.spacing_row, geometry.spacing_slice)
mask = np.zeros(shape, dtype=np.uint8)
voxel_zyx = (3, 5, 6)
mask[voxel_zyx] = 1
image = _numpy_to_vtk_image(
    mask, spacing_xyz, geometry.origin, geometry.direction_matrix_xyz
)
try:
    _numpy_to_vtk_image(np.zeros((2, 2, 2), dtype=np.complex64), (1.0, 1.0, 1.0))
except ValueError:
    pass
else:
    raise AssertionError("complex-valued volumes must not be silently cast to real")
z, y, x = voxel_zyx
vtk_index = x + shape[2] * (y + shape[1] * z)
expected = geometry.voxel_to_patient(z, y, x)
assert np.allclose(image.GetPoint(vtk_index), expected, atol=1e-6)

marching = vtk.vtkMarchingCubes()
marching.SetInputData(image)
marching.SetValue(0, 0.5)
marching.Update()
points = numpy_support.vtk_to_numpy(marching.GetOutput().GetPoints().GetData())
assert points.shape[0] > 0
# The mesh stays centered on the same DICOM voxel in patient LPS, even for
# anisotropic spacing and a gantry-tilted (sheared) direction matrix.
assert np.allclose(points.mean(axis=0), expected, atol=1e-5), (points.mean(axis=0), expected)
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_discrete_multi_segment_surfaces_preserve_labels_and_styles(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
import numpy as np
from vtk.util import numpy_support
from medview.widgets.volume_view import (
    _extract_discrete_label_surface,
    _normalize_segment_surface_styles,
    _segment_surface_lookup_table,
)

labels = np.zeros((9, 10, 11), dtype=np.uint8)
labels[1:4, 2:5, 2:5] = 2
labels[5:8, 6:9, 6:10] = 7
styles = _normalize_segment_surface_styles([
    {"label": 2, "name": "Liver", "color": "#e08030", "opacity": 0.4},
    {"label": 7, "name": "Kidney", "color": "#20a0f0", "opacity": 0.75},
    {"label": 9, "name": "Empty", "color": "#ffffff", "visible": False},
])
mesh, algorithm, image, buffer = _extract_discrete_label_surface(
    labels, (2, 7), (0.8, 1.3, 2.2), (10.0, 20.0, 30.0),
    np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
)
assert mesh is not None and mesh.GetNumberOfCells() > 0
scalars = numpy_support.vtk_to_numpy(mesh.GetPointData().GetScalars())
assert {2, 7}.issubset(set(np.unique(scalars).tolist()))
lookup = _segment_surface_lookup_table(styles[:2])
assert np.allclose(lookup.GetTableValue(2), (224/255, 128/255, 48/255, 0.4))
assert np.allclose(
    lookup.GetTableValue(7), (32/255, 160/255, 240/255, 0.75), atol=1/255 + 1e-6
)
assert len([style for style in styles if style["visible"]]) == 2
assert np.allclose(
    mesh.GetBounds(), (-1.05, 8.05, 21.2, 27.6, 31.1, 46.5), atol=1e-5
)
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_async_multi_segment_render_installs_colored_surfaces(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
import medview.widgets.volume_view as volume_module
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
volume_module._VTK_OK = False
view = VolumeViewWidget()
class FakeRenderer:
    def __init__(self): self.actors = []
    def AddActor(self, actor): self.actors.append(actor)
    def RemoveActor(self, actor):
        if actor in self.actors: self.actors.remove(actor)
view._vtk_ok = True
view._cpu_backend_active = False
view._renderer = FakeRenderer()
view._volume_np = np.zeros((10, 12, 14), dtype=np.float32)
view._render = lambda: None
labels = np.zeros((10, 12, 14), dtype=np.uint8)
labels[1:5, 2:6, 3:7] = 1
labels[5:9, 7:11, 8:13] = 2
labels[0:1, 0:2, 0:2] = 3
loop = QEventLoop()
result = []
def ready(segment_count, voxel_count):
    result.append((segment_count, voxel_count))
    loop.quit()
view.segmentSurfacesReady.connect(ready)
view.set_segment_surfaces_async(labels, [
    {"label": 1, "name": "Liver", "color": "#ff0000", "opacity": 0.4},
    {"label": 2, "name": "Kidney", "color": "#00ff00", "opacity": 0.6},
    {"label": 3, "name": "Hidden", "color": "#0000ff", "opacity": 0.8, "visible": False},
], spacing_xyz=(1.0, 1.0, 1.0))
timer = QTimer()
timer.setSingleShot(True)
timer.timeout.connect(loop.quit)
timer.start(30000)
if not result:
    loop.exec()
timer.stop()
assert result == [(2, 144)]
assert len(view._renderer.actors) == 1
assert view._mask_actor is view._renderer.actors[0]
lookup = view._mask_mapper.GetLookupTable()
assert np.allclose(lookup.GetTableValue(1), (1.0, 0.0, 0.0, 0.4))
assert np.allclose(lookup.GetTableValue(2), (0.0, 1.0, 0.0, 0.6))
view.shutdown_background()
view.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_clip_planes_use_directed_patient_space_bounds(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
import numpy as np
from PySide6.QtWidgets import QApplication
import medview.widgets.volume_view as volume_module

app = QApplication([])
volume_module._VTK_OK = False
view = volume_module.VolumeViewWidget()
image = volume_module._numpy_to_vtk_image(
    np.zeros((5, 8, 9), dtype=np.float32),
    (0.6, 1.7, 2.2),
    (31.0, -52.0, 17.0),
    np.column_stack((
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.0, np.sqrt(0.75)),
    )),
)
class FakeMapper:
    def __init__(self): self.planes = None
    def SetClippingPlanes(self, planes): self.planes = planes

view._vtk_ok = True
view._cpu_backend_active = False
view._image_data = image
view._mapper = FakeMapper()
view._render = lambda: None
view.clip_min.setValue(25)
view.clip_max.setValue(75)
view._apply_clip()
bounds = image.GetBounds()
planes = view._clip_planes
assert planes is not None
expected_lo = bounds[4] + (bounds[5] - bounds[4]) * 0.25
expected_hi = bounds[4] + (bounds[5] - bounds[4]) * 0.75
assert abs(planes.GetItem(0).GetOrigin()[2] - expected_lo) < 1e-6
assert abs(planes.GetItem(1).GetOrigin()[2] - expected_hi) < 1e-6
assert view._mapper.planes is planes

class FakeCamera:
    def __init__(self): self.position = (0.0, 0.0, 10.0); self.view_up = None
    def GetFocalPoint(self): return (0.0, 0.0, 0.0)
    def GetDistance(self): return 10.0
    def SetPosition(self, *position): self.position = position
    def SetViewUp(self, *view_up): self.view_up = view_up
class Fake3DRenderer:
    def __init__(self): self.camera = FakeCamera()
    def GetActiveCamera(self): return self.camera
    def ResetCameraClippingRange(self): pass
view._renderer = Fake3DRenderer()
view.set_camera_view("left")
assert view._renderer.camera.position == (10.0, 0.0, 0.0)
view.set_camera_view("right")
assert view._renderer.camera.position == (-10.0, 0.0, 0.0)
view.close()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_async_mask_surface_pipeline_preserves_patient_affine(tmp_path):
    code = r'''
import time
import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication
from vtk.util import numpy_support
from medview.mpr.volume_geometry import VolumeGeometry
import medview.widgets.volume_view as volume_module

app = QApplication([])
# Keep the Qt widget on its non-VTK fallback path; exercise the real VTK data
# conversion and marching-cubes worker with a lightweight fake renderer.
volume_module._VTK_OK = False
view = volume_module.VolumeViewWidget()

class FakeRenderer:
    def __init__(self): self.actors = []
    def AddActor(self, actor): self.actors.append(actor)
    def RemoveActor(self, actor):
        if actor in self.actors: self.actors.remove(actor)

view._vtk_ok = True
view._cpu_backend_active = False
view._renderer = FakeRenderer()
view._render = lambda: None
shape = (5, 8, 9)
geometry = VolumeGeometry(
    shape=shape,
    origin=np.array([31.0, -52.0, 17.0]),
    row_dir=np.array([0.0, 1.0, 0.0]),
    col_dir=np.array([0.0, 0.0, 1.0]),
    slice_dir=np.array([0.5, 0.0, np.sqrt(0.75)]),
    spacing_row=1.7,
    spacing_col=0.6,
    spacing_slice=2.2,
)
mask = np.zeros(shape, dtype=np.uint8)
voxel_zyx = (3, 5, 6)
mask[voxel_zyx] = 1
worker_thread_flags = []
original_convert = volume_module._numpy_to_vtk_image
def track_conversion(*args, **kwargs):
    worker_thread_flags.append(QThread.currentThread() == app.thread())
    return original_convert(*args, **kwargs)
volume_module._numpy_to_vtk_image = track_conversion
ready = []
view.maskSurfaceReady.connect(ready.append)
view.set_mask_surface_async(
    mask,
    (geometry.spacing_col, geometry.spacing_row, geometry.spacing_slice),
    color=(1.0, 0.25, 0.0), opacity=0.6,
    origin_xyz=geometry.origin,
    direction_xyz=geometry.direction_matrix_xyz,
)
deadline = time.time() + 15
while time.time() < deadline and not ready:
    app.processEvents(); time.sleep(0.003)
assert ready == [1], ready
assert worker_thread_flags == [False], worker_thread_flags
assert view._mask_actor is not None and view._mask_actor.GetVisibility() == 1
assert np.allclose(view._mask_actor.GetProperty().GetColor(), (1.0, 0.25, 0.0))
assert abs(view._mask_actor.GetProperty().GetOpacity() - 0.6) < 1e-6
polydata = view._mask_pipeline[0]
assert view._mask_pipeline[2].GetClassName() == "vtkWindowedSincPolyDataFilter"
assert view._mask_pipeline[3].GetOutput().GetPointData().GetNormals() is not None
points = numpy_support.vtk_to_numpy(polydata.GetPoints().GetData())
expected = geometry.voxel_to_patient(*voxel_zyx)
assert np.allclose(points.mean(axis=0), expected, atol=1e-5)
view._volume_np = np.zeros(shape, dtype=np.float32)
status_messages = []
view.statusMessage.connect(status_messages.append)
previous_actor = view._mask_actor
assert view.set_mask_surface_async(
    np.zeros((1, 2, 3), dtype=np.uint8), (1.0, 1.0, 1.0)
) is None
assert view._mask_actor is previous_actor
assert "does not match volume shape" in status_messages[-1]
view.shutdown_background()
view.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_visible_mask_picker_emits_patient_lps_point(tmp_path):
    code = r'''
from PySide6.QtWidgets import QApplication
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
view = VolumeViewWidget()

class FakeInteractor:
    def GetEventPosition(self): return (40, 60)
class FakeRenderer: pass
class FakeActor:
    opacity = 1.0
    def GetVisibility(self): return 1
    def GetProperty(self): return self
    def GetOpacity(self): return self.opacity
class FakePicker:
    def __init__(self): self.calls = []; self.point = (12.5, -23.0, 45.75)
    def PickFromListOn(self): self.calls.append("pick-list-on")
    def InitializePickList(self): self.calls.append("clear-pick-list")
    def AddPickList(self, actor): self.calls.append(("add", actor))
    def Pick(self, x, y, z, renderer):
        self.calls.append(("pick", x, y, z, renderer)); return 1
    def GetPickPosition(self): return self.point

view._closing = False
view._iren = FakeInteractor()
view._renderer = FakeRenderer()
view._mask_actor = FakeActor()
view._picker = FakePicker()
view._pick_press_position = (40, 60)
picked = []
view.pointPicked.connect(lambda x, y, z: picked.append((x, y, z)))
view._pick_selected_mask()
assert picked == [(12.5, -23.0, 45.75)], picked
assert ("pick", 40, 60, 0.0, view._renderer) in view._picker.calls
assert view._pick_press_position is None

# A drag should continue to rotate the camera rather than move the MPR cursor.
view._pick_press_position = (0, 0)
view._pick_selected_mask()
assert len(picked) == 1
view._mask_actor.opacity = 0.0
view._pick_press_position = (40, 60)
picker_calls = len(view._picker.calls)
view._pick_selected_mask()
assert len(picked) == 1 and len(view._picker.calls) == picker_calls
view.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_mpr_refresh_draws_the_selected_segment_overlay(tmp_path):
    code = r'''
import time
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QWidget
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
import medview.widgets.slicer3d_window as slicer_module

app = QApplication([])

class FakeVolumeView(QWidget):
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)
    statusMessage = Signal(str)
    pointPicked = Signal(float, float, float)
    _vtk_ok = False
    def set_volume_async(self, *args, **kwargs):
        self.volume_request = (args, kwargs)
    def set_mask_surface_async(self, *args, **kwargs):
        self.mask_request = (args, kwargs)
    def shutdown_background(self):
        pass

slicer_module.VolumeViewWidget = FakeVolumeView
shape = (4, 8, 10)
volume = np.full(shape, 100.0, dtype=np.float32)
geometry = VolumeGeometry(shape=shape)
images = [SimpleNamespace(
    window_center=40.0, window_width=400.0, modality="CT",
    series_description="synthetic", study_description="",
    body_part_examined="ABDOMEN", frame_index=0, slice_location=float(i),
    dataset=SimpleNamespace(ImagePositionPatient=[0.0, 0.0, float(i)], ProtocolName=""),
) for i in range(shape[0])]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.0, spacing_col=1.0, spacing_slice=1.0,
    slice_spacing_report={}, decode_errors=[], min_value=100.0, max_value=100.0,
)
mask = np.zeros(shape, dtype=np.uint8)
mask[2, 1:4, 1:4] = 1
window = slicer_module.Slicer3DWindow(
    images, mask_volume=mask, prepared_volume=prepared,
    mask_name="Liver", mask_color="#ff0000", mask_opacity=1.0,
)
window.set_mask(mask, name="Liver", color="#ff0000", opacity=1.0)
assert "no 3D rendering backend" in window.seg_info.text()
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents(); time.sleep(0.002)
    if (window._mpr_refresh_task is None
            and window._mpr_pending_request is None
            and not window._mpr_debounce_timer.isActive()
            and window.axial.image_label.pixmap() is not None):
        break
app.processEvents()
image = window.axial._pixmap.toImage()
assert image.pixelColor(2, 2).getRgb()[:3] == (255, 0, 0)
assert image.pixelColor(8, 6).red() == image.pixelColor(8, 6).green()
bad_window = slicer_module.Slicer3DWindow(
    images, mask_volume=np.ones((1, 2, 3), dtype=np.uint8),
    prepared_volume=prepared, mask_name="Misaligned",
)
assert bad_window.mask_volume is None
assert "Mask shape mismatch" in bad_window.seg_info.text()
bad_window.shutdown_background()
bad_window.close()
window.shutdown_background()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_slicer_queues_all_visible_segments_and_keeps_active_mpr_mask(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QWidget
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
import medview.widgets.slicer3d_window as slicer_module

app = QApplication([])

class FakeVolumeView(QWidget):
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)
    segmentSurfacesReady = Signal(int, int)
    statusMessage = Signal(str)
    pointPicked = Signal(float, float, float)
    _vtk_ok = True
    def set_volume_async(self, *args, **kwargs): self.volume_request = (args, kwargs)
    def set_segment_surfaces_async(self, *args, **kwargs):
        self.segment_request = (args, kwargs)
    def clear_mask_surface(self): pass
    def shutdown_background(self): pass

slicer_module.VolumeViewWidget = FakeVolumeView
shape = (4, 5, 6)
volume = np.zeros(shape, dtype=np.float32)
labels = np.zeros(shape, dtype=np.uint8)
labels[1, 1:3, 1:3] = 1
labels[2, 2:4, 3:5] = 2
active = (labels == 1).astype(np.uint8)
geometry = VolumeGeometry(
    shape=shape, origin=np.array([0.0, 0.0, 0.0]),
    row_dir=np.array([0.0, 1.0, 0.0]),
    col_dir=np.array([1.0, 0.0, 0.0]),
    slice_dir=np.array([0.0, 0.0, 1.0]),
    spacing_row=1.0, spacing_col=1.0, spacing_slice=1.0,
)
images = [SimpleNamespace(
    window_center=40.0, window_width=400.0, modality="CT",
    series_description="synthetic", study_description="",
    body_part_examined="ABDOMEN", frame_index=0,
    slice_location=float(i), dataset=SimpleNamespace(
        ImagePositionPatient=[0.0, 0.0, float(i)], ProtocolName="",
    ),
) for i in range(shape[0])]
prepared = PreparedVolume(
    images=images, volume=volume, geometry=geometry,
    spacing_row=1.0, spacing_col=1.0, spacing_slice=1.0,
    slice_spacing_report={}, decode_errors=[], min_value=0.0, max_value=0.0,
)
styles = [
    {"label": 1, "name": "Liver", "color": "#ff8000", "opacity": 0.4, "visible": True},
    {"label": 2, "name": "Kidney", "color": "#20a0f0", "opacity": 0.6, "visible": True},
]
window = slicer_module.Slicer3DWindow(
    images, mask_volume=active, prepared_volume=prepared,
    mask_name="Liver", mask_visible=True, active_mask_visible=False,
    segment_label_volume=labels, segment_styles=styles,
)
window.set_segments(labels, styles)
args, kwargs = window.volume_view.segment_request
assert args[0] is labels
assert args[1][0]["name"] == "Liver" and args[1][1]["name"] == "Kidney"
assert kwargs["snapshot_in_worker"] is True
window.set_mask(active, name="Liver", visible=False)
assert window._mask_visible is True
assert window._active_mask_visible is False
assert window._mpr_pending_request["mask"] is None
window.shutdown_background()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_selected_organ_overlay_and_3d_pick_drive_linked_mpr(tmp_path):
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QWidget
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
import medview.widgets.slicer3d_window as slicer_module

app = QApplication([])

class FakeVolumeView(QWidget):
    volumeReady = Signal()
    maskSurfaceReady = Signal(int)
    statusMessage = Signal(str)
    pointPicked = Signal(float, float, float)
    _vtk_ok = True
    def set_volume_async(self, *args, **kwargs):
        self.volume_request = (args, kwargs)
    def set_mask_surface_async(self, *args, **kwargs):
        self.mask_request = (args, kwargs)
    def shutdown_background(self):
        pass

slicer_module.VolumeViewWidget = FakeVolumeView
shape = (5, 8, 9)
volume = np.zeros(shape, dtype=np.float32)
geometry = VolumeGeometry(
    shape=shape,
    origin=np.array([31.0, -52.0, 17.0]),
    row_dir=np.array([0.0, 1.0, 0.0]),
    col_dir=np.array([0.0, 0.0, 1.0]),
    slice_dir=np.array([0.5, 0.0, np.sqrt(0.75)]),
    spacing_row=1.7,
    spacing_col=0.6,
    spacing_slice=2.2,
)
images = [SimpleNamespace(
    window_center=40.0,
    window_width=400.0,
    modality="CT",
    series_description="synthetic abdomen",
    study_description="",
    body_part_examined="ABDOMEN",
    frame_index=0,
    slice_location=float(i),
    dataset=SimpleNamespace(
        ImagePositionPatient=[31.0 + 1.1 * i, -52.0, 17.0 + 2.2 * np.sqrt(0.75) * i],
        ProtocolName="",
    ),
) for i in range(shape[0])]
prepared = PreparedVolume(
    images=images,
    volume=volume,
    geometry=geometry,
    spacing_row=geometry.spacing_row,
    spacing_col=geometry.spacing_col,
    spacing_slice=geometry.spacing_slice,
    slice_spacing_report={},
    decode_errors=[],
    min_value=0.0,
    max_value=0.0,
)
window = slicer_module.Slicer3DWindow(
    images, prepared_volume=prepared, mask_name="Liver", mask_color="#ff8000"
)
volume_kwargs = window.volume_view.volume_request[1]
assert tuple(volume_kwargs["origin_xyz"]) == tuple(geometry.origin)
assert np.allclose(volume_kwargs["direction_xyz"], geometry.direction_matrix_xyz)
assert tuple(volume_kwargs["spacing_xyz"]) == (
    geometry.spacing_col, geometry.spacing_row, geometry.spacing_slice
)
selected_mask = np.zeros(shape, dtype=np.uint8)
selected_mask[3, 5, 6] = 1
window.set_mask(
    selected_mask, name="Liver", color="#ff8000", opacity=0.7, visible=True
)
mask_kwargs = window.volume_view.mask_request[1]
assert tuple(mask_kwargs["origin_xyz"]) == tuple(geometry.origin)
assert np.allclose(mask_kwargs["direction_xyz"], geometry.direction_matrix_xyz)
assert mask_kwargs["snapshot_in_worker"] is True
active_mask_request = window.volume_view.mask_request
window.set_mask(np.zeros((1, 2, 3), dtype=np.uint8))
assert window.mask_volume is selected_mask
assert window.volume_view.mask_request is active_mask_request
assert "Mask shape mismatch" in window.seg_info.text()

# Colored overlay pixels retain the grayscale outside the mask and blend the
# selected segment color inside it.
gray = np.full((2, 2), 100, dtype=np.uint8)
mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)
image = slicer_module._compose_mask_overlay(gray, mask, (255, 0, 0), 0.5)
assert image.pixelColor(0, 0).getRgb()[:3] == (100, 100, 100)
assert image.pixelColor(1, 0).getRgb()[:3] == (178, 50, 50)

patient_point = geometry.voxel_to_patient(3, 5, 6)
window._on_3d_point_picked(*[float(value) for value in patient_point])
assert window._current_crosshair_zyx() == (3, 5, 6), window._current_crosshair_zyx()
assert "Liver point" in window.status.text()
window.shutdown_background()
window.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_volume_mapper_auto_selects_render_backend(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from types import SimpleNamespace
import vtk
from medview.widgets.volume_view import VolumeViewWidget

class FakeRenderer:
    def __init__(self): self.volumes = []
    def AddVolume(self, volume): self.volumes.append(volume)
    def RemoveVolume(self, volume): self.volumes.remove(volume)
class FakeCheck:
    def isChecked(self): return True

view = SimpleNamespace(
    _volume=None,
    _mapper=None,
    _mapper_error_observer_id=None,
    _volume_render_fallback_used=False,
    _renderer=FakeRenderer(),
    _image_data=vtk.vtkImageData(),
    _on_vtk_error=lambda *_args: None,
    chk_volume=FakeCheck(),
)
VolumeViewWidget._build_volume_actor(view)
assert view._mapper.GetRequestedRenderMode() == vtk.vtkSmartVolumeMapper.DefaultRenderMode
assert len(view._renderer.volumes) == 1
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_volume_render_retries_with_cpu_ray_cast_after_gpu_error(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from types import SimpleNamespace
import vtk
from medview.widgets.volume_view import VolumeViewWidget

class FakeMapper:
    def __init__(self): self.fallback = False
    def GetLastUsedRenderMode(self): return vtk.vtkSmartVolumeMapper.GPURenderMode
    def SetRequestedRenderModeToRayCast(self): self.fallback = True
class FakeRenderWindow:
    def __init__(self): self.calls = 0
    def Render(self):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("simulated GPU shader failure")
class FakeSignal:
    def __init__(self): self.messages = []
    def emit(self, message): self.messages.append(str(message))

render_window = FakeRenderWindow()
mapper = FakeMapper()
view = SimpleNamespace(
    _vtk_ok=True,
    vtk_widget=SimpleNamespace(GetRenderWindow=lambda: render_window),
    _mapper=mapper,
    _last_vtk_error=None,
    _vtk_interactor_initialized=True,
    _render_context_verified=False,
    _volume_render_fallback_used=False,
    statusMessage=FakeSignal(),
)
assert VolumeViewWidget._render(view) is True
assert mapper.fallback is True
assert view._volume_render_fallback_used is True
assert render_window.calls == 2
assert any("CPU ray casting" in message for message in view.statusMessage.messages)
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_volume_view_reports_missing_opengl_context(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from types import SimpleNamespace
import vtk
from medview.widgets.volume_view import VolumeViewWidget

class FakeMapper:
    def GetLastUsedRenderMode(self): return vtk.vtkSmartVolumeMapper.GPURenderMode
    def SetRequestedRenderModeToRayCast(self): pass
class FakeRenderWindow:
    def __init__(self): self.calls = 0
    def Render(self): self.calls += 1
    def ReportCapabilities(self): return "Display ID not set"
class FakeSignal:
    def __init__(self): self.messages = []
    def emit(self, message): self.messages.append(str(message))

fallback_reasons = []
def activate_cpu(reason):
    fallback_reasons.append(str(reason))
    return True

render_window = FakeRenderWindow()
view = SimpleNamespace(
    _vtk_ok=True,
    vtk_widget=SimpleNamespace(GetRenderWindow=lambda: render_window),
    _mapper=FakeMapper(),
    _last_vtk_error=None,
    _vtk_interactor_initialized=True,
    _render_context_verified=False,
    _volume_render_fallback_used=False,
    statusMessage=FakeSignal(),
    _activate_cpu_fallback=activate_cpu,
)
assert VolumeViewWidget._render(view) is True
assert render_window.calls == 0
assert fallback_reasons and "no active OpenGL context" in fallback_reasons[-1]
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_vtk_context_initialization_is_deferred_until_visible(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from PySide6.QtWidgets import QApplication
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
view = VolumeViewWidget()
assert view._vtk_interactor_initialized is False
assert view._orientation_widget_enabled is False
view.shutdown_background()
view.hide()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_standalone_3d_popup_uses_screen_fitted_model_view(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QWidget
from medview.mpr.volume_geometry import VolumeGeometry
from medview.volume_preparation import PreparedVolume
import medview.widgets.standalone_3d_popup as popup_module

class FakeVolumeView(QWidget):
    volumeReady = Signal()
    statusMessage = Signal(str)
    maskSurfaceReady = Signal(int)
    segmentSurfacesReady = Signal(int, int)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.chk_volume = QCheckBox()
        self.chk_mask = QCheckBox()
        self._has_volume = False
        self.volume_request = None
        self.segment_request = None
        self.camera_reset_count = 0
    def set_volume_async(self, *args, **kwargs):
        self.volume_request = (args, kwargs)
        self._has_volume = True
    def has_volume(self): return self._has_volume
    def set_segment_surfaces_async(self, *args, **kwargs):
        self.segment_request = (args, kwargs)
    def set_mask_surface_async(self, *args, **kwargs): pass
    def reset_camera(self): self.camera_reset_count += 1
    def shutdown_background(self): pass

popup_module.VolumeViewWidget = FakeVolumeView
app = QApplication([])
shape = (4, 6, 8)
geometry = VolumeGeometry(
    shape=shape,
    origin=np.array([10.0, 20.0, 30.0]),
    row_dir=np.array([1.0, 0.0, 0.0]),
    col_dir=np.array([0.0, 1.0, 0.0]),
    slice_dir=np.array([0.0, 0.0, 1.0]),
    spacing_row=1.2,
    spacing_col=0.8,
    spacing_slice=2.0,
)
prepared = PreparedVolume(
    images=[SimpleNamespace(modality="CT")],
    volume=np.zeros(shape, dtype=np.float32),
    geometry=geometry,
    spacing_row=1.2,
    spacing_col=0.8,
    spacing_slice=2.0,
    slice_spacing_report={},
    decode_errors=[],
    min_value=-1000.0,
    max_value=500.0,
)
labels = np.zeros(shape, dtype=np.uint8)
labels[1:3, 2:5, 3:6] = 2
styles = [{"label": 2, "name": "Liver", "color": "#ff8000", "opacity": 0.8, "visible": True}]
popup = popup_module.Standalone3DPopup(
    prepared,
    mask_volume=(labels == 2).astype(np.uint8),
    label_volume=labels,
    segment_styles=styles,
    title="3D Model — Liver",
)
view = popup.volume_view
assert view.volume_request[1]["spacing_xyz"] == (0.8, 1.2, 2.0)
assert view.chk_volume.isChecked() is False
assert view.chk_mask.isChecked() is True
view.volumeReady.emit()
assert view.segment_request[0][0] is labels
assert view.segment_request[0][1] == styles
view.segmentSurfacesReady.emit(1, int(np.count_nonzero(labels)))
assert view.camera_reset_count == 1
view.segmentSurfacesReady.emit(1, int(np.count_nonzero(labels)))
assert view.camera_reset_count == 1
popup.show()
app.processEvents()
screen = popup.screen()
if screen is not None:
    assert popup.width() <= screen.availableGeometry().width()
    assert popup.height() <= screen.availableGeometry().height()
popup.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout
