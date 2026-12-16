"""Safe handling of background QThreads.

Qt aborts the process with ``QThread: Destroyed while thread '' is still
running`` if a QThread object is destroyed while its thread is still alive.
Workers doing blocking I/O (network calls, file imports) cannot always be
stopped instantly, so instead of letting a parent widget destroy their
QThread on close, threads are detached and retained here until they finish.
"""
from __future__ import annotations

import atexit
from typing import Callable, Optional

from PySide6.QtCore import QThread

# Running threads kept alive after their owner went away. They remove
# themselves when they finish.
_orphans: list[QThread] = []
_atexit_registered = False


def retain_thread(thread: Optional[QThread]) -> None:
    """Keep ``thread`` referenced until it finishes so Qt never destroys it running."""
    if thread is None:
        return
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(shutdown_all)
        _atexit_registered = True
    # Prune threads that have finished (the finished-signal hook is not
    # guaranteed to run on the GUI thread, so clean up lazily as well).
    _prune()
    if thread not in _orphans:
        # Detach from the owning widget: a parented QThread is destroyed with
        # its parent even while the Python reference is still alive.
        try:
            thread.setParent(None)
        except Exception:
            pass
        _orphans.append(thread)

        def _done(t=thread):
            try:
                if t in _orphans:
                    _orphans.remove(t)
            except Exception:
                pass

        try:
            thread.finished.connect(_done)
        except Exception:
            pass


def stop_thread(thread: Optional[QThread], cancel: Optional[Callable[[], None]] = None,
                timeout_ms: int = 3000) -> bool:
    """Politely stop ``thread``; detach it if it does not stop within the timeout.

    Returns True when the thread is no longer running.
    """
    if thread is None:
        return True
    try:
        if cancel is not None:
            cancel()
    except Exception:
        pass
    try:
        if thread.isRunning():
            thread.quit()
            if thread.wait(timeout_ms):
                return True
            # Still blocked (e.g. in a network call): keep a reference so the
            # QThread is not destroyed while running.
            retain_thread(thread)
            return False
    except RuntimeError:
        # Underlying C++ object already deleted.
        return True
    except Exception:
        pass
    return not thread.isRunning()


def _prune() -> None:
    for t in list(_orphans):
        try:
            if not t.isRunning():
                _orphans.remove(t)
        except RuntimeError:
            try:
                _orphans.remove(t)
            except Exception:
                pass
        except Exception:
            pass


def shutdown_all(timeout_ms: int = 2000) -> None:
    """Wait for retained threads to finish at app exit; terminate as last resort."""
    deadline_ms = max(0, int(timeout_ms))
    for t in list(_orphans):
        try:
            if t.isRunning():
                t.quit()
                t.wait(deadline_ms)
        except RuntimeError:
            pass
        except Exception:
            pass
    for t in list(_orphans):
        try:
            if t.isRunning():
                # Last resort at application exit: forcibly stop a thread that
                # cannot finish (e.g. blocked on a long network call).
                t.terminate()
                t.wait(500)
        except RuntimeError:
            pass
        except Exception:
            pass
        try:
            if t in _orphans:
                _orphans.remove(t)
        except Exception:
            pass


def running_count() -> int:
    """Number of retained threads still running (diagnostics/tests)."""
    _prune()
    return len(_orphans)
