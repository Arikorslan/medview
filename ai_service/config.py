"""AI service configuration.

Configuration is intentionally simple (env vars + defaults). No hardcoded secrets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


@dataclass
class ServiceConfig:
    host: str = field(default_factory=lambda: _env("MEDVIEW_AI_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("MEDVIEW_AI_PORT", 8765))
    data_dir: Path = field(default_factory=lambda: Path(_env("MEDVIEW_AI_DATA_DIR", str(Path.home() / ".medview_ai"))))
    models_dir: Path | None = field(default_factory=lambda: _env_path("MEDVIEW_AI_MODELS_DIR"))
    jobs_dir: Path = field(default_factory=lambda: Path())
    results_dir: Path = field(default_factory=lambda: Path())
    logs_dir: Path = field(default_factory=lambda: Path())
    max_concurrent_jobs: int = field(default_factory=lambda: _env_int("MEDVIEW_AI_MAX_CONCURRENT_JOBS", 1))
    default_device: str = field(default_factory=lambda: _env("MEDVIEW_AI_DEVICE", "auto"))  # auto|cpu|cuda
    allow_remote: bool = field(default_factory=lambda: _env_bool("MEDVIEW_AI_ALLOW_REMOTE", False))
    auth_token: str = field(default_factory=lambda: _env("MEDVIEW_AI_TOKEN", ""))
    # A remote (non-loopback) bind with no token would expose an unauthenticated
    # service that accepts local filesystem paths. That now has to be asked for
    # by name instead of happening silently.
    allow_unauthenticated_remote: bool = field(
        default_factory=lambda: _env_bool("MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE", False)
    )
    log_level: str = field(default_factory=lambda: _env("MEDVIEW_AI_LOG_LEVEL", "info"))

    def finalize(self) -> "ServiceConfig":
        self.data_dir = self.data_dir.expanduser().resolve()
        configured_models_dir = self.models_dir or self.data_dir / "models"
        self.models_dir = configured_models_dir.expanduser().resolve()
        self.jobs_dir = self.data_dir / "jobs"
        self.results_dir = self.data_dir / "results"
        self.logs_dir = self.data_dir / "logs"
        # Safety: default to localhost only unless explicitly enabled.
        if not self.allow_remote and self.host not in {"127.0.0.1", "localhost", "::1"}:
            self.host = "127.0.0.1"
        if (
            self.host not in {"127.0.0.1", "localhost", "::1"}
            and not self.auth_token
            and not self.allow_unauthenticated_remote
        ):
            raise ValueError(
                f"MedView AI service refuses to listen on {self.host} without an "
                "auth token: MEDVIEW_AI_TOKEN is empty. Set MEDVIEW_AI_TOKEN, or "
                "set MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE=1 if you really want "
                "an unauthenticated service reachable from the network."
            )
        for p in [self.data_dir, self.models_dir, self.jobs_dir, self.results_dir, self.logs_dir]:
            p.mkdir(parents=True, exist_ok=True)
        return self


def load_config() -> ServiceConfig:
    return ServiceConfig().finalize()
