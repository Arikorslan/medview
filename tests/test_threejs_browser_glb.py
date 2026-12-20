"""Browser GLTFLoader and Three.js scene-registry tests (no WebGL required)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import MeshBuildOptions, build_organ_glb

pytest.importorskip("trimesh")
pytest.importorskip("skimage")
pytest.importorskip("PySide6.QtWebChannel")
ROOT = Path(__file__).resolve().parents[1]


def test_vendored_gltfloader_alignment_styling_visibility_and_repeated_disposal(tmp_path):
    shape = (22, 22, 32)
    mask_a = np.zeros(shape, dtype=np.uint8)
    mask_b = np.zeros(shape, dtype=np.uint8)
    mask_a[5:17, 6:16, 7:15] = 1
    mask_b[5:17, 6:16, 18:26] = 1
    grid = PatientGrid(
        shape_zyx=shape,
        spacing_xyz=(1.2, 1.5, 2.1),
        origin_xyz=(-42.0, 18.0, 5.0),
        direction_xyz=np.eye(3),
    )
    options = MeshBuildOptions(smoothing_iterations=0, target_face_count=20_000)
    asset_a = build_organ_glb(
        mask_a, grid, organ_id="liver", name="Liver", options=options,
        cache_dir=tmp_path / "cache",
    )
    asset_b = build_organ_glb(
        mask_b, grid, organ_id="kidney", name="Kidney", options=options,
        cache_dir=tmp_path / "cache",
    )

    web_root = tmp_path / "web"
    web_root.mkdir()
    resource_root = ROOT / "medview" / "resources" / "threejs"
    shutil.copytree(resource_root / "vendor", web_root / "vendor")
    shutil.copy2(resource_root / "organ_registry.js", web_root / "organ_registry.js")
    shutil.copy2(resource_root / "load_coordinator.js", web_root / "load_coordinator.js")
    (web_root / "liver.glb").write_bytes(asset_a.glb_bytes)
    (web_root / "kidney.glb").write_bytes(asset_b.glb_bytes)
    (web_root / "index.html").write_text(
        """<!doctype html><html><body><pre id="result">pending</pre>
<script type="importmap">{"imports":{"three":"./vendor/three/build/three.module.js","three/addons/":"./vendor/three/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrganSceneRegistry } from './organ_registry.js';
import { OrganLoadCoordinator } from './load_coordinator.js';
const output = document.getElementById('result');
const loader = new GLTFLoader();
const readGlb = async (path) => {
  const buffer = await (await fetch(path)).arrayBuffer();
  return await new Promise((resolve, reject) => loader.parse(buffer, '', resolve, reject));
};
const boundsArrays = (box) => ({min: box.min.toArray(), max: box.max.toArray()});
try {
  const [liver, kidney] = await Promise.all([readGlb('./liver.glb'), readGlb('./kidney.glb')]);
  const scene = new THREE.Scene();
  const registry = new OrganSceneRegistry(scene);
  const liverRecord = registry.add({id:'liver', name:'Liver', root:liver.scene, color:'#d47a61', opacity:0.95, metadata:{mesh_face_count:120}});
  const kidneyRecord = registry.add({id:'kidney', name:'Kidney', root:kidney.scene, color:'#4f9a8d', opacity:0.8});
  const combined = registry.getBounds();
  const sharedGridDelta = kidneyRecord.bounds.getCenter(new THREE.Vector3()).sub(liverRecord.bounds.getCenter(new THREE.Vector3())).toArray();

  registry.select('liver');
  registry.setStyle('liver', '#22aa77', 0.42);
  let liverMaterial;
  liverRecord.root.traverse((node) => { if (node.isMesh) liverMaterial = node.material; });
  const styled = {color:liverMaterial.color.getHexString(), opacity:liverMaterial.opacity, transparent:liverMaterial.transparent, depthWrite:liverMaterial.depthWrite};
  registry.setVisibility('liver', false);
  const onlyKidney = boundsArrays(registry.getBounds());
  registry.isolate('liver');
  const isolated = {liver:liverRecord.visible, kidney:kidneyRecord.visible, selected:registry.selectedId};

  let replacementGeometryDisposed = false;
  const oldKidneyGeometry = kidneyRecord.root.children.find((node) => node.isMesh)?.geometry;
  oldKidneyGeometry?.addEventListener('dispose', () => { replacementGeometryDisposed = true; });
  const replacement = await readGlb('./kidney.glb');
  const replacementRecord = registry.add({id:'kidney', name:'Kidney replacement', root:replacement.scene, color:'#688bc5', opacity:1, visible:true});
  const selectedSurvivedReplacement = registry.selectedId === 'liver';
  const liverGeometry = liverRecord.root.children.find((node) => node.isMesh)?.geometry;
  let liverGeometryDisposed = false;
  liverGeometry?.addEventListener('dispose', () => { liverGeometryDisposed = true; });
  registry.remove('liver');
  const liverRemoved = liverGeometryDisposed && !registry.organs.has('liver');

  let cycles = 0;
  for (let index = 0; index < 5; index += 1) {
    const cycle = await readGlb('./liver.glb');
    registry.add({id:'cycle', name:`Cycle ${index}`, root:cycle.scene});
    if (!registry.remove('cycle')) throw new Error('repeated removal failed');
    cycles += 1;
  }
  const remaining = registry.organs.size;
  registry.clear();
  // Deterministic out-of-order parse completion and removal while loading.
  const loads = new OrganLoadCoordinator();
  const oldToken = loads.begin('liver', {color:'#ff0000', opacity:1, visible:true});
  const newToken = loads.begin('liver', {color:'#00ff00', opacity:0.7, visible:true});
  loads.setStyle('liver', '#123456', 0.4);
  loads.setVisibility('liver', false);
  const oldRejected = loads.take('liver', oldToken) === null;
  const latest = loads.take('liver', newToken);
  const afterRemovalToken = loads.begin('spleen', {color:'#ffffff', opacity:1, visible:true});
  loads.invalidate('spleen');
  const removedRejected = loads.take('spleen', afterRemovalToken) === null;
  const final = {
    meshes:liverRecord.meshCount + kidneyRecord.meshCount,
    combined:boundsArrays(combined),
    liver:boundsArrays(liverRecord.bounds),
    kidney:boundsArrays(kidneyRecord.bounds),
    sharedGridDelta,
    styled,
    onlyKidney,
    isolated,
    replacementGeometryDisposed,
    selectedSurvivedReplacement,
    replacementName:replacementRecord.name,
    liverRemoved,
    cycles,
    remaining,
    finalSceneChildren:scene.children.length,
    loadOrder: {oldRejected, removedRejected, color:latest.color, opacity:latest.opacity, visible:latest.visible},
  };
  output.textContent = JSON.stringify(final);
} catch (error) {
  output.textContent = JSON.stringify({error:error?.stack || String(error)});
}
</script></body></html>""",
        encoding="utf-8",
    )

    def gltf_bounds(asset):
        lower, upper = asset.bounds_lps_mm
        return {
            "min": [lower[0], lower[2], -upper[1]],
            "max": [upper[0], upper[2], -lower[1]],
        }

    bounds_a = gltf_bounds(asset_a)
    bounds_b = gltf_bounds(asset_b)
    expected_combined = {
        "min": [min(bounds_a["min"][axis], bounds_b["min"][axis]) for axis in range(3)],
        "max": [max(bounds_a["max"][axis], bounds_b["max"][axis]) for axis in range(3)],
    }
    code = r'''
import sys
from pathlib import Path
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_asset_server import ThreeJSAssetServer
root = Path(sys.argv[1])
app = QApplication([])
server = ThreeJSAssetServer(root)
view = QWebEngineView()
view.resize(640, 480)
view.show()
page = view.page()
def inspect():
    page.runJavaScript("document.getElementById('result').textContent", lambda value: done(value))
def done(value):
    if value and value != 'pending':
        print(value)
        app.quit()
    else:
        QTimer.singleShot(100, inspect)
page.setUrl(QUrl(server.url))
QTimer.singleShot(100, inspect)
QTimer.singleShot(18000, app.quit)
app.exec()
server.close()
'''
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        QT_QPA_PLATFORM="offscreen",
        QTWEBENGINE_DISABLE_SANDBOX="1",
        PYTHONPATH=str(ROOT),
    )
    process = subprocess.run(
        [sys.executable, "-c", code, str(web_root)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(ROOT),
    )
    assert process.returncode == 0, process.stderr
    lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
    assert lines, process.stdout + "\n" + process.stderr
    result = json.loads(lines[-1])
    assert "error" not in result, result
    assert result["meshes"] == 2
    np.testing.assert_allclose(result["liver"]["min"], bounds_a["min"], atol=1e-4)
    np.testing.assert_allclose(result["liver"]["max"], bounds_a["max"], atol=1e-4)
    np.testing.assert_allclose(result["kidney"]["min"], bounds_b["min"], atol=1e-4)
    np.testing.assert_allclose(result["kidney"]["max"], bounds_b["max"], atol=1e-4)
    np.testing.assert_allclose(result["combined"]["min"], expected_combined["min"], atol=1e-4)
    np.testing.assert_allclose(result["combined"]["max"], expected_combined["max"], atol=1e-4)
    np.testing.assert_allclose(result["sharedGridDelta"], [13.2, 0.0, 0.0], atol=1e-4)
    assert result["styled"] == {
        "color": "22aa77", "opacity": 0.42, "transparent": True, "depthWrite": False
    }
    assert result["onlyKidney"]["min"] == result["kidney"]["min"]
    assert result["isolated"] == {"liver": True, "kidney": False, "selected": "liver"}
    assert result["replacementGeometryDisposed"] is True
    assert result["selectedSurvivedReplacement"] is True
    assert result["replacementName"] == "Kidney replacement"
    assert result["liverRemoved"] is True
    assert result["cycles"] == 5
    assert result["remaining"] == 1
    assert result["finalSceneChildren"] == 0
    assert result["loadOrder"] == {
        "oldRejected": True, "removedRejected": True,
        "color": "#123456", "opacity": 0.4, "visible": False,
    }
