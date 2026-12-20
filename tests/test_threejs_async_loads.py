"""Exercise the real viewer's GLB callbacks with a deterministic fake loader."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_real_viewer_load_callbacks_reject_stale_and_removed_meshes(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    resources = ROOT / "medview" / "resources" / "threejs"
    shutil.copy2(resources / "load_coordinator.js", tmp_path / "load_coordinator.mjs")
    script = tmp_path / "test.mjs"
    script.write_text(r'''
import {readFileSync} from 'node:fs';
import {OrganLoadCoordinator} from './load_coordinator.mjs';
const source = readFileSync(process.argv[2], 'utf8');
const extract = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
const methods = [
  extract('function removeOrganInternal(', '\nlet selectedOrganId'),
  extract('function loadOrgan(', '\nfunction renderOrganList('),
  extract('function setVisibility(', '\nfunction allVisibleBounds('),
].join('\n');
const build = new Function('OrganLoadCoordinator', `
  const organLoads = new OrganLoadCoordinator();
  const overlayLoads = new OrganLoadCoordinator();
      const organs = new Map();
      const ghostOriginalOpacity = new Map(); let ghostFocusId = null;
      function restoreGhostOpacity() { ghostOriginalOpacity.clear(); ghostFocusId = null; }
      const parses = []; const disposed = []; const errors = [];
  const fetch = async () => ({ok:true, arrayBuffer: async () => new ArrayBuffer(1)});
  const renderer = {}; const loader = {parse(buffer, base, success, fail) { parses.push({success, fail}); }};
  const organRegistry = {
    selectedId: null,
    add(input) { organs.set(input.id, input); return input; },
    remove(id) { return organs.delete(id); },
    setStyle(id,color,opacity) { const v=organs.get(id); v.color=color; v.opacity=opacity; return true; },
    setVisibility(id, visible) { const v=organs.get(id); v.visible=visible; return true; },
  };
  const bridge = { reportMeshLoaded() {}, reportViewerError(e) { errors.push(e); } };
  const statusLine = {textContent:''}; let selectedOrganId = null; let userMovedCamera = true;
      function renderOrganList() {} function renderOnce() {} function fitAll() {}
      function applyCutawayClipping() {}
      function showToast() {} function showWebGLError() {}
  function disposeThreeObject(root) { disposed.push(root.id); }
  ${methods}
  return {loadOrgan,removeOrgan,setStyle,setVisibility,parses,organs,disposed,errors};
`);
const v = build(OrganLoadCoordinator);
const load = (id, name) => v.loadOrgan(id,name,'/__mesh/abc.glb','#aa0000',1,true,'{}');
load('liver','old');
load('liver','new');
await new Promise(resolve => setImmediate(resolve));
v.setStyle('liver','#123456',0.4);
v.setVisibility('liver',false);
v.parses[1].success({scene:{id:'new'}});
v.parses[0].success({scene:{id:'old'}});
const latest = v.organs.get('liver');
if (latest.name !== 'new' || latest.color !== '#123456' || latest.opacity !== 0.4 || latest.visible !== false)
  throw new Error('latest state lost or stale mesh won');
if (!v.disposed.includes('old')) throw new Error('stale mesh not disposed');
load('spleen','removed');
await new Promise(resolve => setImmediate(resolve));
v.removeOrgan('spleen');
v.parses[2].success({scene:{id:'removed'}});
if (v.organs.has('spleen') || !v.disposed.includes('removed')) throw new Error('removed organ resurrected');
load('kidney','broken');
await new Promise(resolve => setImmediate(resolve));
v.parses[3].fail(new Error('invalid GLB'));
if (!v.errors.some(s => s.includes('invalid GLB'))) throw new Error('failure not reported');
console.log(JSON.stringify({ok:true, disposed:v.disposed}));
''', encoding="utf-8")
    result = subprocess.run(
        ["node", str(script), str(resources / "viewer.js")],
        text=True, capture_output=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["ok"] is True
