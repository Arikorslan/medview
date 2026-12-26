from pathlib import Path

import numpy as np

from medview.segmentation.rendering.threejs_coordinates import lps_to_three_scene, three_scene_to_lps


def test_threejs_patient_scene_coordinate_roundtrip():
    lps = np.asarray([[12.5, -48.0, 101.25], [-3.0, 2.0, 9.0]])
    scene = lps_to_three_scene(lps)
    assert np.allclose(scene, [[12.5, 101.25, 48.0], [-3.0, 9.0, -2.0]])
    assert np.allclose(three_scene_to_lps(scene), lps)


def test_threejs_bridge_exposes_segment_pick_slot():
    from medview.segmentation.rendering.threejs_view import _ViewerBridge

    bridge = _ViewerBridge()
    picked = []
    bridge.segmentPicked.connect(picked.append)

    assert bridge.metaObject().indexOfSlot("reportSegmentPicked(QString)") >= 0
    bridge.reportSegmentPicked("segment-3")
    assert picked == ["segment-3"]


def test_threejs_viewer_uses_vendored_modules_and_local_model_loader():

    root = Path(__file__).resolve().parents[1] / "medview" / "segmentation" / "rendering" / "threejs"
    html = (root / "index.html").read_text(encoding="utf-8")
    assert "https://cdn" not in html
    assert 'window.medviewLoadModel=' in html
    assert 'window.medviewLoadModels=' in html
    assert 'window.medviewLoadModels=(models,append=false)=>' in html
    assert 'window.medviewSetVisible=' in html
    assert 'window.medviewSetCrosshair=' in html
    assert 'id="opacitySlider"' in html
    assert "addEventListener('contextmenu'" in html
    assert 'function setOpacity' in html
    assert 'reportPointPickedLPS' in html
    assert 'function smoothSurfaceGeometry' in html
    assert 'smoothSurfaceGeometry(o.geometry)' in html
    assert 'medviewNoise3' in html
    for relative in (
        "vendor/three.module.js",
        "vendor/examples/jsm/controls/OrbitControls.js",
        "vendor/examples/jsm/loaders/GLTFLoader.js",
        "vendor/examples/jsm/utils/BufferGeometryUtils.js",
    ):
        assert (root / relative).is_file()


def test_threejs_pane_appends_models_and_replaces_duplicate_ids(tmp_path, monkeypatch):
    from medview.segmentation.rendering import threejs_view

    class FakeQStandardPaths:
        class StandardLocation:
            CacheLocation = object()

        @staticmethod
        def writableLocation(_location):
            return str(tmp_path)

    monkeypatch.setattr(threejs_view, "QStandardPaths", FakeQStandardPaths)

    class FakePane:
        def __init__(self):
            self._asset_paths = []
            self._pending_models = []
            self._assets_by_id = {}
            self._segment_color_overrides = {}
            self._group_color_overrides = {}
            self._page_ready = True
            self.loads = []

        def _rebuild_visibility_list(self, models):
            self._models_by_id = {str(model["id"]): model for model in models}

        def _load_models(self, models, *, append=False):
            self.loads.append((models, append))

    pane = FakePane()
    threejs_view.ThreeJSSurfacePane.load_glbs(
        pane, [(b"vessel", "segment-3", "Renal artery", "#cc3333")]
    )
    threejs_view.ThreeJSSurfacePane.load_glbs(
        pane,
        [(b"spleen", "segment-4", "Spleen", "#aa66cc")],
        append=True,
    )
    assert list(pane._models_by_id) == ["segment-3", "segment-4"]
    assert pane.loads[-1][1] is True
    assert [model["id"] for model in pane.loads[-1][0]] == ["segment-4"]

    threejs_view.ThreeJSSurfacePane.load_glbs(
        pane,
        [(b"updated vessel", "segment-3", "Renal artery", "#cc3333")],
        append=True,
    )
    assert list(pane._models_by_id) == ["segment-3", "segment-4"]
    assert pane._assets_by_id["segment-3"] == b"updated vessel"

    threejs_view.ThreeJSSurfacePane.load_glbs(
        pane, [(b"replacement", "segment-9", "Kidney", "#44aa88")]
    )
    assert list(pane._models_by_id) == ["segment-9"]
    assert pane.loads[-1][1] is False
