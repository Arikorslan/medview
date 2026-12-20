"""Security and module-serving smoke tests for the embedded viewer assets."""
from __future__ import annotations

from urllib.error import HTTPError
from urllib.request import urlopen

import pytest


def _asset_server_class():
    pytest.importorskip("PySide6.QtWebChannel")
    from medview.widgets.threejs_asset_server import ThreeJSAssetServer

    return ThreeJSAssetServer


def test_local_asset_server_serves_bundled_modules_and_qt_webchannel():
    ThreeJSAssetServer = _asset_server_class()
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "medview" / "resources" / "threejs"
    server = ThreeJSAssetServer(root)
    try:
        with urlopen(server.url, timeout=3) as response:
            html = response.read().decode("utf-8")
            assert response.status == 200
            assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert "viewer_bootstrap.js" in html
        assert "./qtwebchannel.js" in html

        base = server.url.removesuffix("index.html")
        with urlopen(base + "viewer.js", timeout=3) as response:
            viewer = response.read().decode("utf-8")
            assert response.status == 200
            assert "OrbitControls" in viewer
        with urlopen(base + "vendor/three/build/three.module.js", timeout=3) as response:
            assert response.status == 200
            assert "REVISION" in response.read(4096).decode("utf-8", errors="ignore")
        with urlopen(base + "qtwebchannel.js", timeout=3) as response:
            qwebchannel = response.read().decode("utf-8")
            assert response.status == 200
            assert "QWebChannel" in qwebchannel
    finally:
        server.close()


def test_local_asset_server_rejects_path_traversal():
    from pathlib import Path

    ThreeJSAssetServer = _asset_server_class()
    root = Path(__file__).resolve().parents[1] / "medview" / "resources" / "threejs"
    server = ThreeJSAssetServer(root)
    try:
        base = server.url.removesuffix("index.html")
        try:
            urlopen(base + "%2e%2e/README.md", timeout=3)
        except HTTPError as exc:
            assert exc.code == 404
        else:
            raise AssertionError("The loopback asset server exposed a file outside its root")
    finally:
        server.close()


def test_mesh_transfer_is_private_local_and_revocable():
    from pathlib import Path
    server = _asset_server_class()(Path(__file__).resolve().parents[1] / "medview/resources/threejs")
    try:
        payload = b"glTF" + b"x" * (3 * 1024 * 1024)
        path = server.publish_mesh(payload)
        assert path.startswith("/__mesh/")
        base = server.url.removesuffix("/index.html")
        with urlopen(base + path, timeout=5) as response:
            assert response.read() == payload
            assert response.headers["Content-Type"] == "model/gltf-binary"
        server.revoke_mesh(path)
        with pytest.raises(HTTPError) as exc:
            urlopen(base + path, timeout=3)
        assert exc.value.code == 404
    finally:
        server.close()


def test_javascript_mime_ignores_host_file_associations(monkeypatch):
    from pathlib import Path
    import mimetypes
    from urllib.request import urlopen
    monkeypatch.setattr(mimetypes, "guess_type", lambda *_a, **_kw: ("text/plain", None))
    server = _asset_server_class()(Path(__file__).resolve().parents[1] / "medview/resources/threejs")
    try:
        base=server.url.removesuffix("index.html")
        for path in ("viewer_bootstrap.js", "viewer.bundle.js", "viewer.js", "organ_registry.js",
                     "vendor/three/build/three.module.js",
                     "vendor/three/examples/jsm/loaders/GLTFLoader.js"):
            with urlopen(base + path, timeout=5) as response:
                assert response.headers.get_content_type() == "text/javascript", path
    finally:
        server.close()


def test_prebuilt_viewer_matches_its_recorded_sources():
    import hashlib
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1] / 'medview/resources/threejs'
    manifest=json.loads((root/'viewer.bundle.manifest.json').read_text(encoding='utf-8'))
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest(root/'viewer.bundle.js')==manifest['bundle_sha256']
    for name, expected in manifest['sources'].items():
        assert digest(root/name)==expected, f'{name} changed: rebuild viewer.bundle.js'
