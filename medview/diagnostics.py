"""Local, per-run diagnostics. Logs may contain sensitive information; never upload automatically."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
from datetime import datetime
from uuid import uuid4

_log_path: Path | None = None
_handler: logging.Handler | None = None


def setup_logging() -> Path | None:
    global _log_path, _handler
    if _handler is not None:
        return _log_path
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    try:
        directory = Path.home() / '.medview' / 'logs'
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / f"medview-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.log"
        # Exclusive creation limits accidental access on systems supporting POSIX permissions.
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        handler = RotatingFileHandler(path, maxBytes=4 * 1024 * 1024, backupCount=2, encoding='utf-8')
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s'))
        root.addHandler(handler)
        _log_path, _handler = path, handler
    except OSError as exc:
        print(f'MedView: could not create local diagnostic log: {exc}', file=sys.stderr)
        return None

    # Keep third-party networking chatter out of the session log; failures are
    # already reported to the user with a clearer explanation.
    logging.getLogger('pynetdicom').setLevel(logging.WARNING)

    # Route Python warnings (e.g. pydicom VR validation warnings from odd DICOM
    # files) into the session log instead of spamming the console. The file's
    # metadata is often non-conformant; the warning is informational.
    try:
        logging.captureWarnings(True)
        logging.getLogger('py.warnings').setLevel(logging.WARNING)
    except Exception:
        pass

    previous_hook = sys.excepthook
    def unhandled(kind, value, tb):
        logging.getLogger('medview.crash').critical('Unhandled exception', exc_info=(kind, value, tb))
        previous_hook(kind, value, tb)
    sys.excepthook = unhandled
    if hasattr(threading, 'excepthook'):
        old_thread_hook = threading.excepthook
        def thread_unhandled(args):
            logging.getLogger('medview.crash').critical('Unhandled thread exception', exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
            old_thread_hook(args)
        threading.excepthook = thread_unhandled
    logging.getLogger('medview').info('Application session started; Python %s', sys.version.split()[0])
    return path


def session_log_text() -> str:
    if _handler:
        _handler.flush()
    if not _log_path:
        return 'Diagnostic logging is unavailable for this session.'
    pieces = []
    # oldest retained segment first; only files belonging to this session
    for path in (Path(str(_log_path) + '.2'), Path(str(_log_path) + '.1'), _log_path):
        try:
            if path.exists():
                pieces.append(path.read_text(encoding='utf-8', errors='replace'))
        except OSError:
            pieces.append('[A log segment could not be read.]\n')
    return ''.join(pieces) or 'No diagnostic entries are available yet.'
