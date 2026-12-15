"""Simple in-memory job manager with background worker threads."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
import threading
import uuid
import traceback
import json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    job_id: str
    model_id: str
    status: str = "queued"  # queued|running|completed|failed|cancelled
    progress: float = 0.0
    message: str = ""
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    error: Optional[str] = None
    request: dict[str, Any] = field(default_factory=dict)
    result: Optional[dict[str, Any]] = None
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
            "result": self.result,
        }


class JobManager:
    def __init__(self, jobs_dir: Path, max_concurrent: int = 1):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.max_concurrent = max(1, int(max_concurrent))
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(self.max_concurrent)

    def create_job(self, model_id: str, request: dict[str, Any]) -> Job:
        job = Job(job_id=str(uuid.uuid4()), model_id=model_id, request=request, message="Queued")
        with self._lock:
            self._jobs[job.job_id] = job
            self._persist(job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in {"queued", "running"})

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.status in {"completed", "failed", "cancelled"}:
                return False
            job.cancel_requested = True
            job.message = "Cancellation requested"
            job.updated_at = _now()
            self._persist(job)
            return True

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job.cancel_requested)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for k, v in fields.items():
                setattr(job, k, v)
            job.updated_at = _now()
            self._persist(job)

    def submit(self, job_id: str, fn: Callable[[Job, Callable[[float, str], None]], dict[str, Any]]) -> None:
        t = threading.Thread(target=self._run_job, args=(job_id, fn), daemon=True, name=f"ai-job-{job_id[:8]}")
        t.start()

    def _run_job(self, job_id: str, fn: Callable[[Job, Callable[[float, str], None]], dict[str, Any]]) -> None:
        self._sem.acquire()
        try:
            job = self.get(job_id)
            if job is None:
                return
            if self.is_cancelled(job_id):
                self.update(job_id, status="cancelled", message="Cancelled before start")
                return
            self.update(job_id, status="running", progress=0.01, message="Starting")

            def progress(p: float, msg: str = "") -> None:
                p = max(0.0, min(1.0, float(p)))
                if self.is_cancelled(job_id):
                    raise RuntimeError("Job cancelled by user")
                self.update(job_id, progress=p, message=msg or "Running")

            result = fn(job, progress)

            if self.is_cancelled(job_id):
                self.update(job_id, status="cancelled", message="Cancelled")
            else:
                self.update(job_id, status="completed", progress=1.0, message="Completed", result=result)
        except Exception as e:
            msg = str(e)
            if "cancelled" in msg.lower():
                self.update(job_id, status="cancelled", message="Cancelled", error=msg)
            else:
                tb = traceback.format_exc(limit=5)
                self.update(job_id, status="failed", message="Failed", error=f"{msg}\n{tb}")
        finally:
            try:
                self._sem.release()
            except Exception:
                pass

    def _persist(self, job: Job) -> None:
        try:
            p = self.jobs_dir / f"{job.job_id}.json"
            p.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        except Exception:
            pass
