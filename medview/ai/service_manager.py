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

from PySide6.QtCore import QObject, QProcess, QTimer, Signal


@dataclass
class AIServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    python_executable: str = ""
    project_root: str = ""

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/api/v1"


class AIServiceManager(QObject):
    statusChanged = Signal(str)
    outputReceived = Signal(str)
    errorReceived = Signal(str)
    started = Signal()
    stopped = Signal(int)

    def __init__(self, config: AIServiceConfig | None = None, parent=None):
        super().__init__(parent)
        self.config = config or AIServiceConfig()
        self._process: Optional[QProcess] = None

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
        try:
            import urllib.request
            req = urllib.request.Request(self.config.base_url + "/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start_service(self) -> bool:
        if self.is_running():
            self.statusChanged.emit("AI service already running")
            return True
        if self._is_service_reachable():
            self.statusChanged.emit(f"AI service is already reachable at {self.config.base_url}")
            self.started.emit()
            return True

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

        env = proc.processEnvironment()
        # inherit system env
        from PySide6.QtCore import QProcessEnvironment
        penv = QProcessEnvironment.systemEnvironment()
        penv.insert("MEDVIEW_AI_HOST", self.config.host)
        penv.insert("MEDVIEW_AI_PORT", str(self.config.port))
        # Pass through optional auth token for local-service hardening.
        token = os.environ.get("MEDVIEW_AI_TOKEN", "").strip()
        if token:
            penv.insert("MEDVIEW_AI_TOKEN", token)
        # Ensure project root is importable
        existing_pp = penv.value("PYTHONPATH")
        penv.insert("PYTHONPATH", project_root + (os.pathsep + existing_pp if existing_pp else ""))
        proc.setProcessEnvironment(penv)

        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.readyReadStandardError.connect(self._on_error)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error_occurred)

        self._process = proc
        self.statusChanged.emit(f"Starting AI service on {self.config.host}:{self.config.port} (python: {python_exe})...")
        proc.start()
        started = proc.waitForStarted(5000)
        if not started:
            self.statusChanged.emit("Failed to start AI service process")
            return False
        self.statusChanged.emit("AI service process started")
        self.started.emit()
        return True

    def stop_service(self) -> None:
        if not self._process:
            self.statusChanged.emit("AI service is not running")
            return
        if self._process.state() == QProcess.ProcessState.NotRunning:
            self.statusChanged.emit("AI service is not running")
            return
        self.statusChanged.emit("Stopping AI service...")
        self._process.terminate()
        if not self._process.waitForFinished(3000):
            self._process.kill()
            self._process.waitForFinished(2000)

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
        self.statusChanged.emit(f"AI service exited (code {code})")
        self.stopped.emit(code)

    def _on_error_occurred(self, err) -> None:
        self.errorReceived.emit(f"AI service process error: {err}")
        self.statusChanged.emit("AI service process error")
