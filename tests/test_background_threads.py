"""Offscreen regression tests: closing windows/threads must not abort Qt."""
import os
from pathlib import Path
import subprocess
import sys


def test_closing_dialog_with_running_thread_does_not_abort(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import time
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from medview.widgets.segmentation_dialog import SegmentationDialog
from medview.background import running_count

app = QApplication([])
s = SegmentationDialog([])
s.resize(900, 600)
s.show()
app.processEvents()


def slow():
    time.sleep(1.2)
    return {"ok": True}


s._run_ai_call(slow)
app.processEvents()
assert s._ai_thread.isRunning()
s.deleteLater()  # previously: "QThread: Destroyed while thread '' is still running" + abort
QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
app.processEvents()
deadline = time.time() + 5
while time.time() < deadline and running_count() > 0:
    app.processEvents()
    time.sleep(0.05)
assert running_count() == 0
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'QThread: Destroyed while thread' not in res.stderr


def test_closing_main_window_mid_load_does_not_abort(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from medview.main_window import MainWindow

app = QApplication([])
w = MainWindow()
w.resize(1100, 700)
w.show()
app.processEvents()
sample = Path("sample_data/CT-MONO2-16-brain.dcm")
w._start_async_load([sample] * 40)  # enough work to still be running
app.processEvents()
w.close()
app.processEvents()
time.sleep(0.6)
app.processEvents()
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True,
                         timeout=60, cwd=str(Path(__file__).resolve().parents[1]))
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'QThread: Destroyed while thread' not in res.stderr


def test_python_warnings_go_to_session_log(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import warnings
from medview.diagnostics import setup_logging, session_log_text
setup_logging()
warnings.warn("Invalid value for VR UI: '1.2.3.4.5' test")
assert "Invalid value for VR UI" in session_log_text()
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=40)
    assert res.returncode == 0, (res.stdout, res.stderr)
    # Captured into the log, not printed to the console.
    assert 'Invalid value for VR UI' not in res.stderr
