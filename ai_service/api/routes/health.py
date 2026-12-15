from __future__ import annotations

from fastapi import APIRouter
from shared.ai_protocol.schemas import HealthResponse
from ... import __version__

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="medview-ai-service", version=__version__)
