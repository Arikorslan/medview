"""Loopback-only static asset server for Qt WebEngine ES-module loading.

Chromium can restrict ES module imports from ``file://`` pages. This server
serves only the bundled viewer files on an ephemeral 127.0.0.1 port, avoiding
CDNs and remote dependencies while giving Three.js modules a normal same-origin
HTTP URL. The Qt-provided QWebChannel bootstrap is served from Qt's resource.
"""
from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
from threading import Lock
from threading import Thread
from urllib.parse import unquote, urlsplit

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtWebChannel import QWebChannel as _QWebChannel  # noqa: F401

# Importing QtWebChannel registers its compiled qwebchannel.js resource.


class _ViewerRequestHandler(SimpleHTTPRequestHandler):
    server_version = "MedViewThreeJS/1.0"
    sys_version = ""

    def log_message(self, _format: str, *_args) -> None:
        # Do not log local asset requests, paths or query strings into stdout.
        return

    def guess_type(self, path: str) -> str:
        # Windows registry file associations can report .js as text/plain.
        # Chromium rejects ES modules unless the server sends JavaScript MIME.
        suffix = Path(path).suffix.lower()
        if suffix in {".js", ".mjs"}:
            return "text/javascript"
        if suffix == ".css":
            return "text/css"
        if suffix in {".html", ".htm"}:
            return "text/html"
        return super().guess_type(path)

    def list_directory(self, _path):
        self.send_error(404, "Directory listing is disabled")

    def translate_path(self, path: str) -> str:
        parts = urlsplit(path)
        decoded = unquote(parts.path).lstrip("/")
        root = Path(self.directory).resolve()
        candidate = (root / decoded).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return str(root / "__not_found__")
        return str(candidate)

    def _request_is_local(self) -> bool:
        peer = str(self.client_address[0]).lower()
        host = str(self.headers.get("Host", "")).split(":", 1)[0].strip("[]").lower()
        return peer in {"127.0.0.1", "::1", "::ffff:127.0.0.1"} and host in {
            "127.0.0.1",
            "localhost",
        }

    def do_GET(self) -> None:
        if not self._request_is_local():
            self.send_error(403, "Loopback viewer assets only")
            return
        path = urlsplit(self.path).path
        if path.startswith("/__mesh/") or path.startswith("/__volume/"):
            with self.server.mesh_lock:
                payload = self.server.mesh_payloads.get(path)
            if payload is None:
                self.send_error(404, "Mesh not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream" if path.startswith("/__volume/") else "model/gltf-binary")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if path == "/qtwebchannel.js":
            payload = self.server.qtwebchannel_js
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if not self._request_is_local():
            self.send_error(403, "Loopback viewer assets only")
            return
        super().do_HEAD()

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class ThreeJSAssetServer:
    """Serve the bundled Three.js page on a private, ephemeral loopback port."""

    def __init__(self, resource_root: str | Path):
        self.resource_root = Path(resource_root).resolve()
        if not (self.resource_root / "index.html").is_file():
            raise FileNotFoundError(f"Three.js viewer page not found: {self.resource_root / 'index.html'}")
        channel_file = QFile(":/qtwebchannel/qwebchannel.js")
        if not channel_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError("Qt's qwebchannel.js resource could not be opened")
        try:
            self._qwebchannel_js = bytes(channel_file.readAll())
        finally:
            channel_file.close()
        if not self._qwebchannel_js:
            raise RuntimeError("Qt's qwebchannel.js resource is empty")

        handler = partial(_ViewerRequestHandler, directory=str(self.resource_root))
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self._server.qtwebchannel_js = self._qwebchannel_js
        self._server.mesh_lock = Lock()
        self._server.mesh_payloads = {}
        self._thread = Thread(
            target=self._server.serve_forever,
            name="MedViewThreeJSAssets",
            daemon=True,
        )
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/index.html"
        self._closed = False

    def publish_mesh(self, payload: bytes) -> str:
        """Publish one in-memory GLB under an unguessable same-origin path."""
        if self._closed:
            raise RuntimeError("Viewer asset server is closed")
        path = f"/__mesh/{secrets.token_urlsafe(32)}.glb"
        with self._server.mesh_lock:
            self._server.mesh_payloads[path] = bytes(payload)
        return path

    def publish_volume(self, payload: bytes) -> str:
        """Publish an in-memory image volume, never a persistent file."""
        if self._closed:
            raise RuntimeError("Viewer asset server is closed")
        path = f"/__volume/{secrets.token_urlsafe(32)}.bin"
        with self._server.mesh_lock:
            self._server.mesh_payloads[path] = bytes(payload)
        return path

    def mesh_bytes(self, path: str) -> bytes | None:
        """Return a snapshot of a currently published mesh, without HTTP."""
        with self._server.mesh_lock:
            return self._server.mesh_payloads.get(str(path))

    def revoke_mesh(self, path: str) -> None:
        with self._server.mesh_lock:
            self._server.mesh_payloads.pop(str(path), None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._server.mesh_lock:
            self._server.mesh_payloads.clear()
        self._server.shutdown()
        self._server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

