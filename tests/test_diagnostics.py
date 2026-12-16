import logging
import os
import subprocess
import sys
from pathlib import Path


def test_session_log_is_created_and_records_all_levels(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = '''
import logging
from medview.diagnostics import setup_logging, session_log_text
p = setup_logging()
assert setup_logging() == p
for level in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
    logging.getLogger("medview.test").log(level, "level-%s", level)
s = session_log_text()
for level in (10, 20, 30, 40, 50): assert f"level-{level}" in s
assert p.exists()
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True)


def test_alert_copy_requires_confirmation_and_copies_session(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), QT_QPA_PLATFORM='offscreen', PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    code = '''
import logging
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from medview.diagnostics import setup_logging
from medview import notifications
app = QApplication([])
setup_logging()
logging.getLogger("medview.test").info("sample diagnostic entry")
def click_alert():
    box = next(w for w in app.topLevelWidgets() if isinstance(w, QMessageBox) and w.isVisible())
    button = next(b for b in box.buttons() if b.text() == "Copy session logs")
    def confirm():
        dialog = next(w for w in app.topLevelWidgets() if isinstance(w, QMessageBox) and w.isVisible() and w is not box)
        dialog.done(QMessageBox.StandardButton.Yes)
    QTimer.singleShot(10, confirm)
    button.click()
    assert "sample diagnostic entry" in app.clipboard().text()
    box.done(QMessageBox.StandardButton.Ok)
QTimer.singleShot(10, click_alert)
notifications.warning(None, "Open failed", "Could not open this file.")
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=20)
