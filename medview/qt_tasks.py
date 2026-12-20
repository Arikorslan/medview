"""Helpers for keeping long-running Qt application work off the GUI thread."""
from __future__ import annotations

from dataclasses import dataclass
from inspect import Parameter, signature
from threading import Event
from time import monotonic
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QProgressBar, QProgressDialog, QWidget
from shiboken6 import isValid as _qt_object_is_valid


class TaskCancelled(BaseException):
    """Raised when a cooperative background task observes a cancel request."""


_PROGRESS_UPDATE_INTERVAL_SECONDS = 0.05


class _TaskWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(int, int, str)  # Coalesced UI updates.
    progress_detail = Signal(int, int, str)  # Unthrottled worker-side diagnostics.

    def __init__(self, fn: Callable[..., Any], cancel_event: Event):
        super().__init__()
        self.fn = fn
        self.cancel_event = cancel_event

    def run(self) -> None:
        try:
            if self.cancel_event.is_set():
                raise TaskCancelled("Cancelled by user")

            last_progress_emit = 0.0
            final_progress_emitted = False

            def report(value: int = 0, maximum: int = 0, text: str = "") -> None:
                nonlocal last_progress_emit, final_progress_emitted
                if self.cancel_event.is_set():
                    raise TaskCancelled("Cancelled by user")
                update = (int(value), int(maximum), str(text))
                self.progress_detail.emit(*update)

                # High-volume workers may report every slice/chunk. Sending each
                # update through Qt's queued signal can build a large GUI-event
                # backlog (and make unrelated actions such as opening Segmentation
                # appear frozen). Keep cancellation polling at call frequency, but
                # cap UI updates at 20 Hz and always forward a final determinate
                # update once.
                now = monotonic()
                is_final = update[1] > 0 and update[0] >= update[1]
                should_emit = (
                    now - last_progress_emit >= _PROGRESS_UPDATE_INTERVAL_SECONDS
                    or (is_final and not final_progress_emitted)
                )
                if should_emit:
                    self.progress.emit(*update)
                    last_progress_emit = now
                    if is_final:
                        final_progress_emitted = True

            progress_mode = _progress_mode(self.fn)
            if progress_mode == "positional":
                result = self.fn(report)
            elif progress_mode == "keyword":
                result = self.fn(progress=report)
            else:
                result = self.fn()
            if self.cancel_event.is_set():
                raise TaskCancelled("Cancelled by user")
            self.finished.emit(result)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class _TaskBridge(QObject):
    done = Signal(object)
    fail = Signal(str)
    cancel = Signal()
    update = Signal(int, int, str)


@dataclass
class BackgroundTaskHandle:
    """References and cancellation state for one background task."""

    thread: QThread
    worker: _TaskWorker
    bridge: _TaskBridge
    progress_dialog: QProgressDialog | None
    cancel_event: Event

    def cancel(self) -> None:
        self.cancel_event.set()

    def is_running(self) -> bool:
        try:
            return self.thread.isRunning()
        except RuntimeError:
            return False


def _progress_mode(fn: Callable[..., Any]) -> str:
    """Return how a progress callback can be passed to ``fn``."""
    try:
        params = tuple(signature(fn).parameters.values())
    except (TypeError, ValueError):
        return "none"
    for param in params:
        if param.name == "progress":
            return "positional" if param.kind == Parameter.POSITIONAL_ONLY else "keyword"
    if any(param.kind == Parameter.VAR_KEYWORD for param in params):
        return "keyword"
    return "none"


def run_background_task(
    owner: QWidget,
    *,
    title: str,
    label: str,
    fn: Callable[..., Any],
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    on_cancel: Callable[[], None] | None = None,
    maximum: int = 0,
    cancellable: bool = True,
    modal: bool = True,
    minimum_duration_ms: int = 0,
) -> BackgroundTaskHandle:
    """Run ``fn`` in a QThread and marshal progress/results to the GUI thread.

    The progress callback accepted by ``fn`` is ``progress(value, maximum,
    text)``. UI progress signals are coalesced to at most 20 updates per second
    (with one final determinate update); cancellation is still checked on every
    callback invocation. Tasks that cannot check progress still run off-thread
    and their result is discarded if cancelled.
    """
    cancel_event = Event()
    thread = QThread(owner)
    worker = _TaskWorker(fn, cancel_event)
    bridge = _TaskBridge(owner)
    worker.moveToThread(thread)

    delay_ms = max(0, int(minimum_duration_ms))
    dialog = QProgressDialog(label, "Cancel" if cancellable else "", 0, maximum, owner)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal if modal else Qt.WindowModality.NonModal)
    dialog.setMinimumDuration(delay_ms)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    progress_bar = dialog.findChild(QProgressBar)
    if not cancellable:
        dialog.setCancelButton(None)

    handle = BackgroundTaskHandle(thread, worker, bridge, dialog, cancel_event)
    task_state = {"active": True}
    tasks = getattr(owner, "_background_tasks", None)
    if tasks is None:
        tasks = []
        setattr(owner, "_background_tasks", tasks)
    tasks.append(handle)

    def dispose_dialog() -> None:
        try:
            if _qt_object_is_valid(dialog):
                dialog.close()
                dialog.deleteLater()
        except RuntimeError:
            pass

    def finish_ui() -> None:
        task_state["active"] = False
        dispose_dialog()
        try:
            tasks.remove(handle)
        except (ValueError, RuntimeError):
            pass

    def handle_done(result: Any) -> None:
        finish_ui()
        if on_done is not None:
            on_done(result)

    def handle_failed(message: str) -> None:
        finish_ui()
        if on_error is not None:
            on_error(message)

    def handle_cancelled() -> None:
        finish_ui()
        if on_cancel is not None:
            on_cancel()

    def handle_progress(value: int, total: int, text: str) -> None:
        if not task_state["active"] or not _qt_object_is_valid(dialog):
            return
        try:
            if progress_bar is not None and _qt_object_is_valid(progress_bar):
                if int(total) <= 0:
                    progress_bar.setRange(0, 0)
                else:
                    progress_bar.setRange(0, int(total))
                    # QProgressDialog.setValue() processes events when modal,
                    # which can re-enter completion handlers. Update its child
                    # bar directly so completion cannot delete it mid-call.
                    progress_bar.setValue(max(0, min(int(value), int(total))))
            if text:
                dialog.setLabelText(str(text))
        except RuntimeError:
            # A task can finish just as its owning window is closed.
            pass

    dialog.canceled.connect(handle.cancel)
    thread.started.connect(worker.run)
    worker.finished.connect(bridge.done)
    worker.failed.connect(bridge.fail)
    worker.cancelled.connect(bridge.cancel)
    worker.progress.connect(bridge.update)
    bridge.done.connect(handle_done)
    bridge.fail.connect(handle_failed)
    bridge.cancel.connect(handle_cancelled)
    bridge.update.connect(handle_progress)
    # QThread.quit() is thread-safe; direct connections stop the worker event
    # loop before GUI completion callbacks can start a nested task.
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    worker.failed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    worker.cancelled.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.finished.connect(worker.deleteLater)
    thread._medview_keepalive = (worker, bridge, dialog, handle)  # type: ignore[attr-defined]

    def release_task_references() -> None:
        try:
            tasks.remove(handle)
        except ValueError:
            pass
        try:
            thread._medview_keepalive = ()  # type: ignore[attr-defined]
        except RuntimeError:
            pass

    thread.finished.connect(release_task_references)
    if delay_ms == 0:
        dialog.show()
    else:
        show_timer = QTimer(dialog)
        show_timer.setSingleShot(True)
        show_timer.timeout.connect(lambda: dialog.show() if handle.is_running() else None)
        show_timer.start(delay_ms)
    from .background import retain_thread
    retain_thread(thread)
    thread.start()
    return handle
