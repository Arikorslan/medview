"""Qt/VTK native-window lifetime regressions that do not assert GPU success."""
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


def test_3d_hosts_parent_qvtk_before_layout_and_finalize_once(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication, QSplitter, QWidget
from medview.widgets.slicer3d_window import Slicer3DWindow
from medview.widgets.standalone_3d_popup import Standalone3DPopup
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
root = QWidget()
slicer = Slicer3DWindow([], parent=root, standalone=False)
assert slicer.volume_view.parentWidget() is slicer._mpr_container
assert isinstance(slicer._mpr_container.parentWidget(), QSplitter)
assert slicer._mpr_container.parentWidget().parentWidget() is slicer
assert slicer.volume_view._vtk_native_window_id == int(slicer.volume_view.vtk_widget.winId())

# Avoid starting image work: this fixture is solely for checking the popup's
# parent chain. The production method remains unchanged for the test's lifetime.
original_set_volume_async = VolumeViewWidget.set_volume_async
VolumeViewWidget.set_volume_async = lambda *_args, **_kwargs: None
geometry = SimpleNamespace(origin=np.zeros(3), direction_matrix_xyz=np.eye(3))
prepared = SimpleNamespace(
    geometry=geometry,
    spacing_col=1.0,
    spacing_row=1.0,
    spacing_slice=1.0,
    images=[],
    volume=np.zeros((4, 4, 4), dtype=np.float32),
    min_value=0.0,
    max_value=1.0,
)
popup = Standalone3DPopup(prepared)
VolumeViewWidget.set_volume_async = original_set_volume_async
assert popup.volume_view.parentWidget() is popup
assert popup.centralWidget() is popup.volume_view
assert popup.volume_view._vtk_native_window_id == int(popup.volume_view.vtk_widget.winId())

# Explicit shutdown and Qt closeEvent may both finalize the QVTK child. Both
# paths are intentionally idempotent; no context-success assertion is made.
slicer.volume_view.shutdown_background()
slicer.volume_view.shutdown_background()
assert slicer.volume_view._vtk_finalized is True
slicer.close()
popup.volume_view.shutdown_background()
assert popup.volume_view._vtk_finalized is True
popup.close()
root.close()
app.processEvents()
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_render_diagnostic_builds_synthetic_sphere_without_a_gui_context(tmp_path):
    pytest.importorskip("vtk")
    code = r'''
import runpy
from pathlib import Path

root = Path.cwd()
namespace = runpy.run_path(str(root / "scripts" / "diagnose_3d_render.py"))
report, surface = namespace["mask_diagnostic"](namespace["make_sphere"]())
assert report["geometry_valid"] is True
assert report["nonzero_voxels"] == 33552
assert report["extracted_points"] > 0
assert report["extracted_polygons"] > 0
assert surface.GetNumberOfPoints() == report["extracted_points"]
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_native_window_change_finalizes_old_binding_before_rebind(tmp_path):
    code = r'''
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QWidget
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])

class FakeRenderWindow:
    def __init__(self): self.window_info = []
    def SetWindowInfo(self, value): self.window_info.append(str(value))
class FakeQVTK:
    def __init__(self):
        self.native_id = 200
        self.finalize_calls = 0
        self.render_window = FakeRenderWindow()
    def winId(self): return self.native_id
    def Finalize(self): self.finalize_calls += 1
    def GetRenderWindow(self): return self.render_window
class FakeOrientation:
    def __init__(self): self.enabled = []
    def SetEnabled(self, value): self.enabled.append(int(value))

class Harness(QWidget):
    statusMessage = Signal(str)
    _require_gui_thread = VolumeViewWidget._require_gui_thread
    _refresh_native_window_binding = VolumeViewWidget._refresh_native_window_binding
    def __init__(self):
        super().__init__()
        self._vtk_ok = True
        self.vtk_widget = FakeQVTK()
        self._vtk_native_window_id = 100
        self._vtk_interactor_initialized = True
        self._vtk_finalized = False
        self._render_context_verified = True
        self._last_vtk_error = "stale error from old native context"
        self._orientation_widget_enabled = True
        self._orientation_widget = FakeOrientation()

view = Harness()
assert view._refresh_native_window_binding() is True
assert view.vtk_widget.finalize_calls == 1
assert view.vtk_widget.render_window.window_info == ["200"]
assert view._orientation_widget.enabled == [0]
assert view._vtk_native_window_id == 200
assert view._vtk_interactor_initialized is False
assert view._vtk_finalized is False
assert view._render_context_verified is False
assert view._last_vtk_error is None
# Repeating with the same native ID is a no-op; a later ID change while not
# initialized updates the binding without finalizing an already-closed context.
assert view._refresh_native_window_binding() is True
assert view.vtk_widget.finalize_calls == 1
view.vtk_widget.native_id = 300
assert view._refresh_native_window_binding() is True
assert view.vtk_widget.render_window.window_info == ["200", "300"]
assert view.vtk_widget.finalize_calls == 1
assert view._vtk_native_window_id == 300
print("OK")
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_blank_vtk_view_can_switch_to_cpu_with_mask_retained(tmp_path):
    pytest.importorskip('vtk')
    code = r'''
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from medview.widgets.volume_view import VolumeViewWidget

app = QApplication([])
view = VolumeViewWidget()
assert view.vtk_widget is not None
assert not view.vtk_widget.testAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
volume = np.zeros((32, 32, 32), dtype=np.int16)
mask = np.zeros_like(volume, dtype=np.uint8)
mask[8:24, 8:24, 8:24] = 1
view.set_volume(volume, (1, 1, 1))
view.chk_volume.setChecked(False)
view.set_mask_surface_async(mask, (1, 1, 1), color=(1, 0, 0), opacity=1.0)
assert view._cpu_renderer._segmentation_voxel_count == 4096
view.btn_cpu_preview.click()
assert view.cpu_fallback_active
assert not view.btn_cpu_preview.isEnabled()
assert view._cpu_renderer._segmentation_voxel_count == 4096
image = view._cpu_renderer.render_frame(120, 120)
assert image.shape == (120, 120, 4)
assert np.any(image[:, :, 0].astype(int) > image[:, :, 1].astype(int) + 30)
view.shutdown_background()
view.close()
app.processEvents()
print('OK')
'''
    result = _run_offscreen(tmp_path, code)
    assert result.returncode == 0, result.stderr[-4000:]
    assert 'OK' in result.stdout
