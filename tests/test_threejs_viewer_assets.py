from pathlib import Path

import numpy as np

from medview.segmentation.rendering.threejs_coordinates import lps_to_three_scene, three_scene_to_lps


def test_threejs_patient_scene_coordinate_roundtrip():
    lps = np.asarray([[12.5, -48.0, 101.25], [-3.0, 2.0, 9.0]])
    scene = lps_to_three_scene(lps)
    assert np.allclose(scene, [[12.5, 101.25, 48.0], [-3.0, 9.0, -2.0]])
    assert np.allclose(three_scene_to_lps(scene), lps)


def test_threejs_viewer_uses_vendored_modules_and_local_model_loader():

    root = Path(__file__).resolve().parents[1] / "medview" / "segmentation" / "rendering" / "threejs"
    html = (root / "index.html").read_text(encoding="utf-8")
    assert "https://cdn" not in html
    assert 'window.medviewLoadModel=' in html
    assert 'window.medviewLoadModels=' in html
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
