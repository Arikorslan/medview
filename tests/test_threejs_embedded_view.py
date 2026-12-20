"""Offscreen smoke test for Qt WebEngine page and QWebChannel readiness.

This test deliberately does not require a hardware WebGL context. A headless
renderer may report WebGL unavailable; the acceptance condition is that the
embedded page reports that truthfully and never substitutes a CPU renderer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtWebEngineCore")
ROOT = Path(__file__).resolve().parents[1]


def test_embedded_threejs_page_reports_webchannel_and_renderer_diagnostics(tmp_path):
    code = r'''
import json
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from medview.widgets.threejs_view import ThreeJSViewWidget

app = QApplication([])
view = ThreeJSViewWidget()
if not view.web_engine_available:
    print(json.dumps({"unavailable": view._status_label.text()}))
    sys.exit(0)
view.resize(960, 640)
view.show()
result = {"page_ready": False, "renderer_status": None, "page_url": ""}
view._bridge.pageReady.connect(lambda: result.__setitem__("page_ready", True))
view.rendererStatus.connect(lambda value: result.__setitem__("renderer_status", value))
view.web_view.loadFinished.connect(lambda _ok: result.__setitem__("page_url", view.web_view.url().toString()))

def finish():
    if result["page_ready"] and result["renderer_status"]:
        result["url"] = view.web_view.url().toString()
        print(json.dumps(result))
        app.quit()
    else:
        QTimer.singleShot(100, finish)

QTimer.singleShot(100, finish)
QTimer.singleShot(18000, app.quit)
app.exec()
view.shutdown_background()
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
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=35,
        cwd=str(ROOT),
    )
    assert process.returncode == 0, process.stderr
    lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
    assert lines, process.stdout + "\n" + process.stderr
    result = json.loads(lines[-1])
    assert "unavailable" not in result, result
    assert result["page_ready"] is True
    assert result["url"].startswith("http://127.0.0.1:")
    renderer = json.loads(result["renderer_status"])
    assert isinstance(renderer.get("webgl"), bool)
    if not renderer["webgl"]:
        assert renderer.get("error")


def test_missing_viewer_module_shows_error_instead_of_endless_starting(tmp_path):
    """Module loader failures are visible even before viewer.js executes."""
    import shutil
    root = ROOT / 'medview/resources/threejs'
    staged = tmp_path / 'viewer'
    shutil.copytree(root, staged)
    (staged / 'viewer.bundle.js').unlink()
    code = r'''
import json,sys
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView
from medview.widgets.threejs_asset_server import ThreeJSAssetServer
app=QApplication([]); server=ThreeJSAssetServer(sys.argv[1]); view=QWebEngineView()
view.resize(600,400); view.show(); view.setUrl(QUrl(server.url))
def check():
 view.page().runJavaScript("JSON.stringify({hidden:document.getElementById('webgl-error').hidden,message:document.getElementById('webgl-error-message').textContent,badge:document.getElementById('webgl-badge').textContent})", done)
def done(raw):
 if not raw:
  QTimer.singleShot(100,check);return
 x=json.loads(raw)
 if x['hidden']:
  QTimer.singleShot(100,check);return
 print(json.dumps(x),flush=True);app.quit()
QTimer.singleShot(200,check);QTimer.singleShot(12000,app.quit);app.exec();server.close()
'''
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', QTWEBENGINE_DISABLE_SANDBOX='1', PYTHONPATH=str(ROOT))
    result=subprocess.run([sys.executable,'-c',code,str(staged)],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=20)
    assert result.returncode == 0, result.stderr
    lines=[line for line in result.stdout.splitlines() if line.startswith('{')]
    assert lines, result.stderr
    state=json.loads(lines[-1])
    assert not state['hidden']
    assert 'could not load' in state['message'].lower(), state
    assert 'startup failed' in state['badge'].lower()
