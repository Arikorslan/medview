from __future__ import annotations

from types import SimpleNamespace

from medview.widgets.segmentation_dialog import SegmentationDialog


class _FakeTimer:
    def __init__(self):
        self.active = True
        self.stop_calls = 0
        self.start_calls = 0

    def isActive(self):
        return self.active

    def start(self):
        self.active = True
        self.start_calls += 1

    def stop(self):
        self.active = False
        self.stop_calls += 1


def _readiness_dialog_stub():
    calls = []
    logs = []
    dialog = SimpleNamespace(
        _ai_ready_attempts=0,
        _ai_ready_generation=1,
        _ai_ready_inflight=False,
        _ai_ready_timer=_FakeTimer(),
        ai_status_label=SimpleNamespace(setText=lambda _text: None),
        _ai_client=object(),
        _ai_refresh_calls=0,
    )
    dialog._ai_ensure_client = lambda: dialog._ai_client
    dialog._ai_log_msg = logs.append
    dialog._ai_refresh = lambda: setattr(dialog, "_ai_refresh_calls", dialog._ai_refresh_calls + 1)

    def run_ai_call(work, on_done=None, on_error=None):
        calls.append({"work": work, "done": on_done, "error": on_error})

    dialog._run_ai_call = run_ai_call
    return dialog, calls, logs


def test_readiness_poll_never_starts_overlapping_health_calls():
    dialog, calls, _logs = _readiness_dialog_stub()

    SegmentationDialog._ai_poll_readiness(dialog)
    SegmentationDialog._ai_poll_readiness(dialog)
    SegmentationDialog._ai_poll_readiness(dialog)

    assert len(calls) == 1
    assert dialog._ai_ready_attempts == 1
    assert dialog._ai_ready_inflight is True

    calls[0]["error"]("not ready")
    assert dialog._ai_ready_inflight is False

    SegmentationDialog._ai_poll_readiness(dialog)
    assert len(calls) == 2
    assert dialog._ai_ready_attempts == 2


def test_stale_readiness_success_cannot_refresh_after_poll_generation_changes():
    dialog, calls, _logs = _readiness_dialog_stub()
    SegmentationDialog._ai_poll_readiness(dialog)
    stale_success = calls[0]["done"]

    dialog._ai_ready_generation += 1
    dialog._ai_ready_timer.stop()
    stale_success({"status": "ok"})

    assert dialog._ai_ready_inflight is False
    assert dialog._ai_refresh_calls == 0
