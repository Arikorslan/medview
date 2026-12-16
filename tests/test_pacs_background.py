"""Offscreen regression test: PACS worker results must be handled on the GUI thread.

Previously the dialog connected the worker's `finished` signal straight to a
plain Python callback, which PySide6 invokes in the emitting (worker) thread.
The callback then updated widgets and opened a modal QMessageBox off the GUI
thread - the dialog appeared but the UI froze and Qt warned
"QObject::setParent: Cannot set parent, new parent is in a different thread".
"""
import os
from pathlib import Path
import subprocess
import sys


def test_pacs_worker_callbacks_run_on_gui_thread(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import threading
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from medview import notifications
from medview.pacs import PacsResult
from medview.widgets import pacs_dialog as pd

app = QApplication([])
seen = []
original_exec = QMessageBox.exec


def fake_exec(self):
    seen.append((self.windowTitle(), threading.current_thread().name))
    return 0


QMessageBox.exec = fake_exec


def slow_worker_result(*args, **kwargs):
    time.sleep(0.2)
    return PacsResult(False, "Association rejected by 127.0.0.1:104.")


dialog = pd.PacsDialog()
dialog.show()
app.processEvents()

# Start a worker directly through the dialog's runner, mimicking a button click.
callback_threads = []
dialog._run_worker(slow_worker_result, on_done=lambda result: callback_threads.append(threading.current_thread().name))

deadline = time.time() + 5
while time.time() < deadline and not callback_threads:
    app.processEvents()
    time.sleep(0.02)

assert callback_threads == ["MainThread"], callback_threads
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'new parent is in a different thread' not in res.stderr


def test_pacs_buttons_without_selection_notify_without_blocking_worker(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = r'''
import threading
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from medview.widgets import pacs_dialog as pd

app = QApplication([])
seen = []


def fake_exec(self):
    seen.append((self.windowTitle(), threading.current_thread().name))
    return 0


QMessageBox.exec = fake_exec

dialog = pd.PacsDialog()
dialog.show()
app.processEvents()

# No study/series selected: these must notify on the GUI thread, not hang.
dialog.find_series_btn.click()
app.processEvents()
dialog.get_btn.click()
app.processEvents()
assert seen and all(t == "MainThread" for _, t in seen), seen

# A worker-backed button must also complete and re-enable the buttons.
def fake_result(*args, **kwargs):
    time.sleep(0.15)
    from medview.pacs import PacsResult
    return PacsResult(False, "Association rejected by 127.0.0.1:104.")


pd.find_studies = fake_result
dialog.find_btn.click()
deadline = time.time() + 5
while time.time() < deadline and dialog.status_label.text().startswith("Searching"):
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
assert dialog.echo_btn.isEnabled() and dialog.find_btn.isEnabled(), "buttons stayed disabled"
titles = [t for t, _ in seen]
assert "C-FIND failed" in titles, titles
assert all(t == "MainThread" for _, t in seen), seen
print("OK")
'''
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert 'new parent is in a different thread' not in res.stderr
