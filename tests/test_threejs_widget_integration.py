"""Verify the existing 3D slicer opens/reuses the parallel Three.js window."""
from __future__ import annotations

from typing import ClassVar

from PySide6.QtCore import QObject, Signal

import medview.widgets.threejs_view as threejs_module
from medview.widgets.slicer3d_window import Slicer3DWindow


class _FakeView(QObject):
    pointPickedLPS = Signal(float, float, float)
    organSelected = Signal(str)
    visibilityChanged = Signal(str, bool)
    styleChanged = Signal(str, str, float)
    removeRequested = Signal(str)
    rendererStatus = Signal(str)
    viewerError = Signal(str)
    meshLoaded = Signal(str, int, int)


class _FakeThreeJSWindow(QObject):
    created: ClassVar[list] = []

    def __init__(self, parent=None):
        super().__init__()
        self.view = _FakeView(self)
        self.loaded = []
        self.shown = False
        type(self).created.append(self)

    def show(self):
        self.shown = True

    def raise_(self):
        pass

    def activateWindow(self):
        pass

    def load_organ_records(self, records, specs, *, organ_ids=None):
        self.loaded.append((records, specs, organ_ids))


class _Host:
    _open_threejs_preview = Slicer3DWindow._open_threejs_preview

    def __init__(self):
        self._closing = False
        self._organ_data = {"liver": object()}
        self._organ_specs = {"liver": {"visible": True, "color": "#d47a61"}}
        self._threejs_window = None
        self.picked_points = []

    def _on_threejs_window_destroyed(self, *_args):
        self._threejs_window = None

    def _on_3d_point_picked(self, *args):
        self.picked_points.append(args)

    def _on_threejs_organ_selected(self, *_args):
        pass

    def _on_threejs_visibility_changed(self, *_args):
        pass

    def _on_threejs_style_changed(self, *_args):
        pass

    def _on_threejs_remove_requested(self, *_args):
        pass

    def _on_threejs_renderer_status(self, *_args):
        pass

    def _on_threejs_viewer_error(self, *_args):
        pass

    def _on_threejs_mesh_loaded(self, *_args):
        pass


def test_existing_slicer_launches_and_reuses_the_parallel_threejs_window(monkeypatch):
    _FakeThreeJSWindow.created.clear()
    monkeypatch.setattr(threejs_module, "ThreeJSOrganWindow", _FakeThreeJSWindow, raising=False)
    host = _Host()

    host._open_threejs_preview()
    window = host._threejs_window
    assert window is not None
    assert window.shown is True
    assert len(window.loaded) == 1
    assert window.loaded[0][0] is host._organ_data
    assert window.loaded[0][1] is host._organ_specs
    window.view.pointPickedLPS.emit(-91.0, 22.0, 17.5)
    assert host.picked_points == [(-91.0, 22.0, 17.5)]

    host._open_threejs_preview()
    assert host._threejs_window is window
    assert len(_FakeThreeJSWindow.created) == 1
    assert len(window.loaded) == 2


def test_threejs_uses_prepared_display_mask_even_when_source_file_exists(tmp_path):
    """The viewer must use the same aligned/processed mask and grid as VTK."""
    from types import SimpleNamespace

    import numpy as np

    source = tmp_path / 'combined.nii'
    source.write_bytes(b'placeholder for an existing multi-label source')
    original = np.zeros((3, 3, 3), dtype=np.uint8)
    display = np.zeros((4, 4, 4), dtype=np.uint8)
    display[1:3, 1:3, 1:3] = 1
    grid = object()
    record = SimpleNamespace(
        organ_id='liver', name='Liver', source_path=str(source),
        original_mask=original, original_grid=object(),
        display_mask_zyx=display, display_grid=grid,
        original_voxel_count=10, original_volume_mm3=20.0,
    )
    calls = []
    host = SimpleNamespace(_closing=False, add_organ_mask=lambda *a, **kw: calls.append((a, kw)))
    threejs_module.ThreeJSViewWidget.load_organ_records(
        host, [record], {'liver': {'color': '#ff0000', 'opacity': 0.5, 'visible': False}}
    )
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is display
    assert args[1] is grid
    assert kwargs['organ_id'] == 'liver'
    assert kwargs['color'] == '#ff0000'
    assert kwargs['opacity'] == 0.5
    assert kwargs['visible'] is False
    assert kwargs['input_metadata']['source_path'] == str(source)
    assert kwargs['input_metadata']['mesh_input'] == 'prepared_display_mask'
