"""Rebuild the bundled viewer for Qt WebEngine. Node/npx is only needed here."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'medview' / 'resources' / 'threejs'
FILES = [
    'viewer.js', 'organ_registry.js', 'load_coordinator.js', 'anatomical_view.js',
    'vendor/three/build/three.module.js', 'vendor/three/build/three.core.js',
    'vendor/three/examples/jsm/controls/OrbitControls.js',
    'vendor/three/examples/jsm/loaders/GLTFLoader.js',
    'vendor/three/examples/jsm/utils/BufferGeometryUtils.js',
    'vendor/three/examples/jsm/utils/SkeletonUtils.js',
]

def main():
    subprocess.run(['npx', '--yes', 'esbuild@0.25.12', str(R/'viewer.js'),
                    '--bundle', '--format=iife', '--target=chrome108',
                    f'--outfile={R / "viewer.bundle.js"}', '--legal-comments=eof'],
                   cwd=ROOT, check=True)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    data={'builder':'esbuild@0.25.12','target':'chrome108',
          'sources':{p:digest(R/p) for p in FILES}, 'bundle_sha256':digest(R/'viewer.bundle.js')}
    (R/'viewer.bundle.manifest.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__': main()
