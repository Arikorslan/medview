"""HTTP client for the local MedView AI service.

All methods are blocking and should be called from a worker thread, not the GUI thread.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import json
import urllib.request
import urllib.error


@dataclass
class AIClientConfig:
    base_url: str = "http://127.0.0.1:8765/api/v1"
    token: str = ""
    timeout_s: float = 30.0

    def __post_init__(self):
        # Allow env-configured token for local-service hardening.
        if not self.token:
            try:
                import os
                self.token = os.environ.get("MEDVIEW_AI_TOKEN", "").strip()
            except Exception:
                pass


class AIServiceClient:
    def __init__(self, config: AIClientConfig | None = None):
        self.config = config or AIClientConfig()

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = self.config.base_url.rstrip("/") + "/" + path.lstrip("/")
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.config.token:
            headers["X-MedView-AI-Token"] = self.config.token
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.config.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
                detail = parsed.get("detail") or body
            except Exception:
                detail = body
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise RuntimeError(f"Could not reach AI service at {url}: {e}") from e

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=3.0)

    def system(self) -> dict[str, Any]:
        return self._request("GET", "/system")

    def list_models(self) -> dict[str, Any]:
        return self._request("GET", "/models")

    def get_model(self, model_id: str) -> dict[str, Any]:
        return self._request("GET", f"/models/{model_id}")

    def load_model(self, model_id: str) -> dict[str, Any]:
        return self._request("POST", f"/models/{model_id}/load", {})

    def unload_model(self, model_id: str) -> dict[str, Any]:
        return self._request("POST", f"/models/{model_id}/unload", {})

    def install_model(self, model_id: str, *, license_accepted: bool = False) -> dict[str, Any]:
        # Model installs can take a while (download); use a longer timeout.
        path = f"/models/{model_id}/install"
        if license_accepted:
            path += "?license_accepted=true"
        return self._request("POST", path, {}, timeout=600.0)

    def submit_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/jobs", payload)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}", timeout=10.0)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/jobs/{job_id}/cancel", {})

    def get_result(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}/result", timeout=30.0)
