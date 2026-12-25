"""FastAPI app for MedView AI service."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .config import load_config
from .security import tokens_match
from .engine.inference_engine import ENGINE_VERSION
from .models.model_registry import ModelRegistry
from .jobs.job_manager import JobManager
from .api.routes.health import router as health_router
from .api.routes.system import router as system_router
from .api.routes.models import router as models_router
from .api.routes.jobs import router as jobs_router
from .api.routes.ws import mount_ws_routes


def create_app() -> FastAPI:
    cfg = load_config()
    registry = ModelRegistry(cfg.models_dir)
    registry.load()
    jobs = JobManager(cfg.jobs_dir, max_concurrent=cfg.max_concurrent_jobs)

    app = FastAPI(title="MedView AI Service", version="0.1.0")
    app.state.config = cfg
    app.state.registry = registry
    app.state.jobs = jobs

    # Local-only CORS (desktop app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1", "http://localhost"],
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        token = cfg.auth_token
        if token:
            provided = request.headers.get("X-MedView-AI-Token") or ""
            # allow health without token
            if request.url.path.endswith("/health"):
                return await call_next(request)
            # Constant-time comparison: a plain != leaks the matching prefix
            # length through timing.
            if not tokens_match(provided, token):
                # Return a response directly: raising HTTPException inside a
                # Starlette BaseHTTPMiddleware is not passed through FastAPI's
                # exception handlers and surfaces as HTTP 500, not 401.
                from fastapi.responses import JSONResponse
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        return await call_next(request)

    api_prefix = "/api/v1"
    app.include_router(health_router, prefix=api_prefix, tags=["health"])
    app.include_router(system_router, prefix=api_prefix, tags=["system"])
    app.include_router(models_router, prefix=api_prefix, tags=["models"])
    app.include_router(jobs_router, prefix=api_prefix, tags=["jobs"])
    mount_ws_routes(app, jobs, auth_token=cfg.auth_token)

    @app.get("/")
    def root():
        return {"service": "medview-ai-service", "status": "ok", "api": api_prefix, "engine_version": ENGINE_VERSION}

    return app


app = create_app()


def main() -> None:
    import uvicorn
    cfg = load_config()
    print(f"MedView AI service engine_version={ENGINE_VERSION}")
    uvicorn.run("ai_service.main:app", host=cfg.host, port=cfg.port, reload=False, log_level=cfg.log_level)


if __name__ == "__main__":
    main()
