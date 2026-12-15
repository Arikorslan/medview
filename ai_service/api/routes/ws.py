"""WebSocket progress endpoint (simple polling-style push)."""
from __future__ import annotations

import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ...jobs.job_manager import JobManager

router = APIRouter(tags=["ws"])


def mount_ws_routes(app, job_manager: JobManager):
    @app.websocket("/api/v1/ws/jobs/{job_id}")
    async def job_progress_ws(websocket: WebSocket, job_id: str):
        await websocket.accept()
        try:
            while True:
                job = job_manager.get(job_id)
                if job is None:
                    await websocket.send_json({"error": "Job not found", "job_id": job_id})
                    break
                payload = job.to_dict() if hasattr(job, 'to_dict') else job
                await websocket.send_json(payload)
                status = payload.get("status") if isinstance(payload, dict) else getattr(job, 'status', None)
                if status in {"completed", "failed", "cancelled"}:
                    break
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            return
        except Exception:
            try:
                await websocket.close()
            except Exception:
                pass
