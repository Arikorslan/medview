from __future__ import annotations

import importlib.metadata
import sys
from fastapi import APIRouter, Request
from shared.ai_protocol.schemas import SystemResponse, GPUInfo
from ...engine.device_manager import detect_environment
from ...engine.inference_engine import ENGINE_VERSION

router = APIRouter()


@router.get("/system", response_model=SystemResponse)
def system_status(request: Request) -> SystemResponse:
    cfg = request.app.state.config
    reg = request.app.state.registry
    jobs = request.app.state.jobs
    st = detect_environment(cfg.default_device)
    gpu = GPUInfo(**st.to_dict())
    loaded = [m.id for m in reg.list_models() if m.loaded]
    torch_version = ""
    monai_version = ""
    totalsegmentator_version = ""
    try:
        import torch  # type: ignore
        torch_version = str(getattr(torch, "__version__", ""))
    except Exception:
        pass
    try:
        import monai  # type: ignore
        monai_version = str(getattr(monai, "__version__", ""))
    except Exception:
        pass
    try:
        totalsegmentator_version = importlib.metadata.version("TotalSegmentator")
    except importlib.metadata.PackageNotFoundError:
        pass
    except Exception:
        pass
    return SystemResponse(
        status="ok",
        gpu=gpu,
        active_jobs=jobs.active_count(),
        loaded_models=loaded,
        python_executable=sys.executable,
        python_version=sys.version.split()[0],
        torch_version=torch_version,
        monai_version=monai_version,
        totalsegmentator_version=totalsegmentator_version,
        models_dir=str(cfg.models_dir),
        data_dir=str(cfg.data_dir),
        engine_version=ENGINE_VERSION,
    )
