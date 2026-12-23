"""QProcess manager for the local MONAI AI service.

The service runs as an independent process. The GUI controls start/stop and
monitors health, but does not run inference in-process.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import os
import sys
import threading
import time

from PySide6.QtCore import QObject, QProcess, QTimer, Signal


@dataclass
class AIServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    python_executable: str = ""
    project_root: str = ""

    def __post_init__(self) -> None:
        # Keep the GUI pointed at the same local endpoint as a manually started
        # service configured through the documented environment variables.
        if self.host == "127.0.0.1":
            self.host = os.environ.get("MEDVIEW_AI_HOST", self.host).strip() or self.host
        if self.port == 8765:
            raw_port = os.environ.get("MEDVIEW_AI_PORT", "").strip()
            if raw_port:
                try:
                    port = int(raw_port)
                    if 1 <= port <= 65535:
                        self.port = port
                except ValueError:
                    pass

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/api/v1"


class AIServiceManager(QObject):
    statusChanged = Signal(str)
    outputReceived = Signal(str)
    errorReceived = Signal(str)
    started = Signal()
    stopped = Signal(int)
    _reachabilityChecked = Signal(int, bool)

    def __init__(self, config: AIServiceConfig | None = None, parent=None):
        super().__init__(parent)
        self.config = config or AIServiceConfig()
        self._process: Optional[QProcess] = None
        self._start_pending = False
        self._start_generation = 0
        self._reachabilityChecked.connect(self._on_reachability_checked)

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning

    def _resolve_python_executable(self, project_root: str) -> str:
        # Priority: explicit config > env var > local .venv-ai > current interpreter
        if self.config.python_executable:
            return self.config.python_executable
        env_py = os.environ.get("MEDVIEW_AI_PYTHON", "").strip()
        if env_py:
            return env_py
        root = Path(project_root)
        candidates = [
            root / ".venv-ai" / "Scripts" / "python.exe",  # Windows
            root / ".venv-ai" / "bin" / "python",           # Linux/mac
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return sys.executable

    def _is_service_reachable(self) -> bool:
        """Probe health with short retries to avoid spawning a duplicate service
        after one transient timeout while an existing API is busy or starting.
        This always runs in the manager's background probe thread.
        """
        import urllib.request
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.config.base_url + "/health", method="GET")
                with urllib.request.urlopen(req, timeout=1.25) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            if attempt < 2:
                time.sleep(0.35)
        return False

    def start_service(self) -> bool:
        if self.is_running():
            self.statusChanged.emit("AI service already running")
            return True
        if self._start_pending:
            self.statusChanged.emit("AI service start is already being checked")
            return True

        # Both the health probe and process startup can take seconds. The probe
        # runs off the GUI thread; QProcess itself is launched asynchronously.
        self._start_pending = True
        self._start_generation += 1
        generation = self._start_generation
        self.statusChanged.emit(f"Checking whether an AI service is already reachable at {self.config.base_url}...")
        threading.Thread(
            target=self._probe_service_reachability,
            args=(generation,),
            name="medview-ai-service-probe",
            daemon=True,
        ).start()
        return True

    def _probe_service_reachability(self, generation: int) -> None:
        reachable = self._is_service_reachable()
        try:
            self._reachabilityChecked.emit(generation, reachable)
        except RuntimeError:
            # The owning window may have been closed while the short probe ran.
            pass

    def _on_reachability_checked(self, generation: int, reachable: bool) -> None:
        if not self._start_pending or generation != self._start_generation:
            return
        if reachable:
            self._start_pending = False
            self.statusChanged.emit(f"AI service is already reachable at {self.config.base_url}")
            self.started.emit()
            return
        self._launch_service_process()

    def _launch_service_process(self) -> None:
        project_root = self.config.project_root or self._default_project_root()
        python_exe = self._resolve_python_executable(project_root)

        start_script = Path(project_root) / "scripts" / "start_ai_service.py"
        proc = QProcess(self)
        proc.setProgram(python_exe)
        if start_script.exists():
            proc.setArguments(["-u", str(start_script)])
        else:
            proc.setArguments(["-u", "-m", "ai_service.main"])
        proc.setWorkingDirectory(project_root)

        from PySide6.QtCore import QProcessEnvironment
        penv = QProcessEnvironment.systemEnvironment()
        penv.insert("MEDVIEW_AI_HOST", self.config.host)
        penv.insert("MEDVIEW_AI_PORT", str(self.config.port))
        token = os.environ.get("MEDVIEW_AI_TOKEN", "").strip()
        if token:
            penv.insert("MEDVIEW_AI_TOKEN", token)
        existing_pp = penv.value("PYTHONPATH")
        penv.insert("PYTHONPATH", project_root + (os.pathsep + existing_pp if existing_pp else ""))
        proc.setProcessEnvironment(penv)

        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.readyReadStandardError.connect(self._on_error)
        proc.started.connect(self._on_process_started)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error_occurred)

        self._process = proc
        self.statusChanged.emit(f"Starting AI service on {self.config.host}:{self.config.port} (python: {python_exe})...")
        proc.start()

    def _on_process_started(self) -> None:
        self._start_pending = False
        self.statusChanged.emit("AI service process started")
        self.started.emit()

    def stop_service(self) -> None:
        if self._start_pending and not self.is_running():
            self._start_pending = False
            self._start_generation += 1  # invalidate any outstanding health-probe result
            self.statusChanged.emit("AI service start cancelled")
            return
        if not self._process:
            self.statusChanged.emit("AI service is not running")
            return
        if self._process.state() == QProcess.ProcessState.NotRunning:
            self.statusChanged.emit("AI service is not running")
            return
        proc = self._process
        self.statusChanged.emit("Stopping AI service...")
        proc.terminate()
        QTimer.singleShot(3000, lambda process=proc: self._kill_if_running(process))

    def _kill_if_running(self, process: QProcess) -> None:
        try:
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
        except RuntimeError:
            pass

    def _default_project_root(self) -> str:
        # medview/medview/ai/service_manager.py -> project root is .../medview
        return str(Path(__file__).resolve().parents[2])

    def _on_output(self) -> None:
        if not self._process:
            return
        data = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data.strip():
            self.outputReceived.emit(data.rstrip())

    def _on_error(self) -> None:
        if not self._process:
            return
        data = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace")
        if data.strip():
            self.errorReceived.emit(data.rstrip())

    def _on_finished(self, code: int, _status) -> None:
        self._start_pending = False
        self.statusChanged.emit(f"AI service exited (code {code})")
        self.stopped.emit(code)

    def _on_error_occurred(self, err) -> None:
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            was_starting = self._start_pending
            self._start_pending = False
            if was_starting:
                self.stopped.emit(-1)
        self.errorReceived.emit(f"AI service process error: {err}")
        self.statusChanged.emit("AI service process error")
