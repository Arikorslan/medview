"""PACS connection-failure messages and non-blocking C-STORE."""
import os
from pathlib import Path
import subprocess
import sys


def _code_env(tmp_path):
    return dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
                QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))


def test_refused_connection_reports_real_cause(tmp_path):
    env = _code_env(tmp_path)
    code = r'''
import socket
from medview.pacs import PacsConfig, echo, find_studies, store_files

# Reserve a free local port, then close it so connections are actively refused.
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()

cfg = PacsConfig(calling_aet="MEDVIEW", called_aet="ANY-SCP", host="127.0.0.1", port=port, download_dir="/tmp/x")
for fn, args in ((echo, (cfg,)), (find_studies, (cfg,)), (store_files, (cfg, ["sample_data/CT-MONO2-16-brain.dcm"]))):
    result = fn(*args)
    assert not result.success
    msg = result.message
    assert "Could not connect" in msg and "refused" in msg, (fn.__name__, msg)
    assert "rejected" not in msg.lower(), (fn.__name__, msg)
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env,
                         cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)


def test_cstore_runs_off_gui_thread(tmp_path):
    env = _code_env(tmp_path)
    code = r'''
import threading
import time
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox
from medview.main_window import MainWindow

app = QApplication([])
w = MainWindow()
w.resize(1100, 700)
w.show()
app.processEvents()
w._load_paths_sync([Path("sample_data/CT-MONO2-16-brain.dcm")])
deadline = time.time() + 10
while time.time() < deadline:
    app.processEvents()
    if w.viewport.image is not None and w.viewport.image.pixels_loaded:
        break
    time.sleep(0.005)
assert w.viewport.image is not None and w.viewport.image.pixels_loaded

seen = []
QMessageBox.exec = lambda self: (seen.append((self.windowTitle(), threading.current_thread().name)), 0)[1]

t0 = time.time()
w.store_current_to_pacs()
elapsed = time.time() - t0
assert elapsed < 0.5, f"store_current_to_pacs blocked the GUI thread for {elapsed:.2f}s"

deadline = time.time() + 8
while time.time() < deadline and not seen:
    app.processEvents()
    time.sleep(0.01)
assert seen, "no notification shown"
assert all(t == "MainThread" for _, t in seen), seen
assert seen[0][0] == "C-STORE failed", seen
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env,
                         cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
