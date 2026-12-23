from __future__ import annotations

import threading
import time

from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

from medview.ai.service_manager import AIServiceConfig, AIServiceManager


def test_service_config_tracks_documented_endpoint_environment(monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_HOST", "127.0.0.1")
    monkeypatch.setenv("MEDVIEW_AI_PORT", "8877")
    cfg = AIServiceConfig()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8877
    assert cfg.base_url == "http://127.0.0.1:8877/api/v1"


def test_service_start_probe_does_not_block_the_gui_thread():
    app = QCoreApplication.instance() or QCoreApplication([])
    manager = AIServiceManager(AIServiceConfig())
    release_probe = threading.Event()
    launched_on_gui_thread = []
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(10)

    def fake_launch():
        launched_on_gui_thread.append(QCoreApplication.instance().thread() == manager.thread())
        manager._start_pending = False
        loop.quit()

    def fake_probe():
        release_probe.wait(2.0)
        return False

    manager._is_service_reachable = fake_probe
    manager._launch_service_process = fake_launch
    started = time.monotonic()
    assert manager.start_service() is True
    assert time.monotonic() - started < 0.2
    assert manager._start_pending is True

    timer.timeout.connect(lambda: loop.quit() if launched_on_gui_thread else None)
    timer.start()
    QTimer.singleShot(1000, loop.quit)
    release_probe.set()
    loop.exec()
    timer.stop()

    assert launched_on_gui_thread == [True]
    assert manager._start_pending is False
    manager.deleteLater()
    app.processEvents()


def test_cancelled_old_probe_cannot_launch_after_a_new_start_request():
    app = QCoreApplication.instance() or QCoreApplication([])
    manager = AIServiceManager(AIServiceConfig())
    first_probe_started = threading.Event()
    second_probe_started = threading.Event()
    release_first_probe = threading.Event()
    release_second_probe = threading.Event()
    probe_count = 0
    launched = []
    loop = QEventLoop()

    def fake_probe():
        nonlocal probe_count
        probe_count += 1
        if probe_count == 1:
            first_probe_started.set()
            release_first_probe.wait(2.0)
        else:
            second_probe_started.set()
            release_second_probe.wait(2.0)
        return False

    def fake_launch():
        launched.append(True)
        manager._start_pending = False
        if loop.isRunning():
            loop.quit()

    manager._is_service_reachable = fake_probe
    manager._launch_service_process = fake_launch
    assert manager.start_service() is True
    assert first_probe_started.wait(1.0)
    manager.stop_service()
    assert manager.start_service() is True
    assert second_probe_started.wait(1.0)

    release_first_probe.set()
    QTimer.singleShot(150, loop.quit)
    loop.exec()
    assert launched == []  # stale response ignored; fresh probe is still pending
    assert manager._start_pending is True

    release_second_probe.set()
    QTimer.singleShot(1000, loop.quit)
    loop.exec()
    assert launched == [True]
    assert manager._start_pending is False
    manager.deleteLater()
    app.processEvents()


def test_service_stop_uses_nonblocking_terminate():
    app = QCoreApplication.instance() or QCoreApplication([])
    manager = AIServiceManager(AIServiceConfig())

    class FakeProcess:
        def __init__(self):
            self.terminated = False

        def state(self):
            from PySide6.QtCore import QProcess
            return QProcess.ProcessState.Running if not self.terminated else QProcess.ProcessState.NotRunning

        def terminate(self):
            self.terminated = True

    fake = FakeProcess()
    manager._process = fake
    started = time.monotonic()
    manager.stop_service()
    assert time.monotonic() - started < 0.2
    assert fake.terminated
    manager.deleteLater()
    app.processEvents()
