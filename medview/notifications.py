"""Consistent alerts and explicit, privacy-aware diagnostics sharing."""
from __future__ import annotations

import logging
import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from .diagnostics import session_log_text

log = logging.getLogger('medview.alerts')


def copy_session_logs(parent=None):
    confirm = QMessageBox.question(parent, 'Copy diagnostic logs?',
        'Logs may contain patient information, file paths, network addresses or other sensitive details. '
        'Review them and remove sensitive information before sharing.\n\nCopy the current session logs to the clipboard?',
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
    if confirm == QMessageBox.StandardButton.Yes:
        app = QApplication.instance()
        if app is not None:
            app.clipboard().setText(session_log_text())


def _alert(parent, title, message, *, warning):
    title = str(title or ('Action could not be completed' if warning else 'MedView'))
    message = str(message or '')
    active_exception = sys.exc_info()[0] is not None
    if warning:
        log.warning('%s: %s', title, message, exc_info=active_exception)
    else:
        # Informational text may include patient names/paths; avoid recording it unnecessarily.
        log.info('Notice displayed: %s', title)
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Icon.Warning if warning else QMessageBox.Icon.Information)
    box.setTextFormat(Qt.TextFormat.PlainText)
    if warning and active_exception:
        box.setText(f'{title}.')
        box.setInformativeText('The action could not be completed. Review the details below, then try again or contact support.')
        box.setDetailedText(message)
    else:
        box.setText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    copy_button = box.addButton('Copy session logs', QMessageBox.ButtonRole.ActionRole)
    copy_button.setToolTip('Copy diagnostic logs from this session after a privacy reminder')
    # ActionRole does not close the alert; the user can still review it.
    copy_button.clicked.connect(lambda: copy_session_logs(box))
    return box.exec()


def warning(parent, title, message):
    return _alert(parent, title, message, warning=True)


def information(parent, title, message):
    return _alert(parent, title, message, warning=False)


def attach_copy_button(box):
    """Add diagnostics access without changing an existing dialog’s choices."""
    button = box.addButton("Copy session logs", QMessageBox.ButtonRole.ActionRole)
    button.clicked.connect(lambda: copy_session_logs(box))
    return button


def question(parent, title, message, buttons=QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
             default_button=QMessageBox.StandardButton.NoButton):
    """Ask the original question without changing its choices or safe default."""
    log.info('Confirmation displayed: %s', title)
    box = QMessageBox(parent)
    box.setWindowTitle(str(title))
    box.setIcon(QMessageBox.Icon.Question)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(str(message))
    box.setStandardButtons(buttons)
    if default_button != QMessageBox.StandardButton.NoButton:
        box.setDefaultButton(default_button)
    copy_button = box.addButton('Copy session logs', QMessageBox.ButtonRole.ActionRole)
    copy_button.clicked.connect(lambda: copy_session_logs(box))
    return box.exec()
