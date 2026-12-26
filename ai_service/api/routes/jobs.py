from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, Request, HTTPException
from shared.ai_protocol.schemas import (
    InferenceRequest, JobSubmitResponse, JobStatus, JobCancelResponse, JobResultResponse
)
from ...engine.inference_engine import InferenceEngine

router = APIRouter()
_DEFAULT_MAX_INPUT_BYTES = 2 * 1024 * 1024 * 1024


def _max_input_bytes() -> int:
    """Read the optional upload guard without disabling it on a bad env value."""
    import os

    raw = os.environ.get("MEDVIEW_AI_MAX_INPUT_BYTES", str(_DEFAULT_MAX_INPUT_BYTES))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_INPUT_BYTES
    return value if value > 0 else _DEFAULT_MAX_INPUT_BYTES


@router.post("/jobs", response_model=JobSubmitResponse)
def submit_job(req: InferenceRequest, request: Request) -> JobSubmitResponse:
    app = request.app
    reg = app.state.registry
    jobs = app.state.jobs
    cfg = app.state.config

    model = reg.get(req.model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model_id}")
    if model.input_requirements.get("medview_inference_ready") is False:
        raise HTTPException(status_code=400, detail="This bundle is download-only because MedView has no input/inference adapter for it yet.")
    if model.backend not in {"threshold", "monai_bundle", "totalsegmentator", "nnunet_v2", "vesselfm", "kipa22", "rsuper", "swinunetr_v4"}:
        raise HTTPException(status_code=400, detail=f"Unsupported model backend: {model.backend}")
    if model.backend == "vesselfm":
        from ...models import vesselfm

        if not vesselfm.license_is_accepted(model):
            raise HTTPException(
                status_code=403,
                detail="Accept the VesselFM research-only, non-commercial terms before running inference.",
            )
        if not model.installed:
            raise HTTPException(status_code=400, detail="VesselFM is not installed; install it before running inference.")
    if model.backend == "kipa22":
        from ...models import kipa22

        if not kipa22.license_is_accepted(model):
            raise HTTPException(
                status_code=403,
                detail="Confirm your KiPA22 model-use rights and non-commercial research use before running inference.",
            )
        if not model.installed:
            raise HTTPException(status_code=400, detail="KiPA22 is not installed; install it before running inference.")
    if model.backend == "rsuper":
        from ...models import rsuper

        if not rsuper.license_is_accepted(model):
            raise HTTPException(
                status_code=403,
                detail="Accept the R-Super non-commercial model license before running inference.",
            )
        if not model.installed:
            raise HTTPException(status_code=400, detail="R-Super is not installed; install it before running inference.")
    if model.backend == "swinunetr_v4":
        from ...models import swinunetr_v4

        if not swinunetr_v4.license_is_accepted(model):
            raise HTTPException(
                status_code=403,
                detail="Accept the SwinUNETR V4 research-only terms before running inference.",
            )
        if not model.installed:
            raise HTTPException(status_code=400, detail="SwinUNETR V4 is not installed; install it before running inference.")
    if model.backend == "monai_bundle" and not model.installed:
        raise HTTPException(status_code=400, detail=f"Model bundle '{model.bundle_id}' is not installed.")
    if model.backend == "nnunet_v2" and not model.installed:
        raise HTTPException(
            status_code=400,
            detail=f"nnU-Net model '{model.id}' is not installed; install it before running inference.",
        )
    if model.backend == "totalsegmentator" and not model.installed:
        raise HTTPException(
            status_code=400,
            detail=(
                "TotalSegmentator is not installed in the AI-service Python environment. "
                "Install it there, then restart the service."
            ),
        )

    # Validate input
    input_path = Path(req.input_path).expanduser()
    try:
        resolved = input_path.resolve()
    except Exception as err:
        raise HTTPException(status_code=400, detail="Invalid input path") from err
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=400, detail=f"Input path does not exist or is not a file: {input_path}")

    # Restrict to allowed roots + allowed extensions (basic local-service hardening).
    allowed_exts = (".npz", ".npy", ".nii", ".nii.gz", ".nrrd", ".mha", ".mhd", ".dcm")
    name_l = resolved.name.lower()
    if not any(name_l.endswith(ext) for ext in allowed_exts):
        raise HTTPException(status_code=400, detail="Input file type is not allowed")

    allowed_roots = [Path.home().resolve(), Path(cfg.data_dir).resolve(), Path(cfg.results_dir).resolve()]
    # temp dirs (platform-dependent)
    import tempfile, os as _os
    for cand in [tempfile.gettempdir(), _os.environ.get("TMP"), _os.environ.get("TEMP"), _os.environ.get("TMPDIR")]:
        if cand:
            try:
                allowed_roots.append(Path(cand).resolve())
            except Exception:
                pass
    # Optional explicit allowlist (semicolon-separated)
    extra = str(_os.environ.get("MEDVIEW_AI_ALLOWED_INPUT_ROOTS", "") or "")
    for raw_part in extra.split(";"):
        part = raw_part.strip()
        if part:
            try:
                allowed_roots.append(Path(part).expanduser().resolve())
            except Exception:
                pass

    def _is_under(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except Exception:
            return False

    if not any(_is_under(resolved, root) for root in allowed_roots):
        raise HTTPException(status_code=400, detail="Input path is outside allowed locations")

    # Basic size guard (prevents accidental huge loads).
    try:
        size = resolved.stat().st_size
        max_bytes = _max_input_bytes()
        if size > max_bytes:
            raise HTTPException(status_code=400, detail="Input file is too large")
    except HTTPException:
        raise
    except Exception:
        pass

    # Output dir must stay under service data/results dirs.
    requested_out = Path(req.output_dir).expanduser().resolve() if req.output_dir else (cfg.results_dir / "jobs")
    out_roots = [Path(cfg.data_dir).resolve(), Path(cfg.results_dir).resolve()]
    if not any(_is_under(requested_out, root) for root in out_roots):
        # Fall back to safe default instead of writing to arbitrary locations.
        requested_out = (cfg.results_dir / "jobs").resolve()
    out_dir = requested_out
    out_dir.mkdir(parents=True, exist_ok=True)

    job = jobs.create_job(req.model_id, req.model_dump())

    def run(job_obj, progress):
        engine = InferenceEngine(cfg.models_dir)
        job_out = out_dir / job_obj.job_id
        job_out.mkdir(parents=True, exist_ok=True)
        if model.backend == "threshold":
            result = engine.run_test_threshold(
                model_id=req.model_id,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "nnunet_v2":
            result = engine.run_nnunet_v2(
                model=model,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "vesselfm":
            result = engine.run_vesselfm(
                model_id=req.model_id,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "kipa22":
            result = engine.run_kipa22(
                model_id=req.model_id,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "rsuper":
            result = engine.run_rsuper(
                model=model,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "swinunetr_v4":
            result = engine.run_swinunetr_v4(
                model=model,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        elif model.backend == "totalsegmentator":
            result = engine.run_totalsegmentator(
                model_id=req.model_id,
                task_name=model.task_id,
                modality=model.modality,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        else:
            if not model.bundle_id:
                raise RuntimeError(f"MONAI bundle model '{model.id}' is missing its bundle_id")
            result = engine.run_bundle(
                model_id=req.model_id,
                bundle_id=model.bundle_id,
                input_path=str(resolved),
                output_dir=str(job_out),
                geometry=req.geometry.model_dump(),
                device=req.device or cfg.default_device,
                parameters=req.parameters,
                progress=progress,
                is_cancelled=lambda: jobs.is_cancelled(job_obj.job_id),
            )
        return {
            "mask_path": result.mask_path,
            "mask_meta_path": result.mask_meta_path,
            "labels": result.labels,
            "stats": result.stats,
            "geometry": req.geometry.model_dump(),
        }

    jobs.submit(job.job_id, run)
    return JobSubmitResponse(job_id=job.job_id, status=job.status)


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, request: Request) -> JobStatus:
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(**job.to_dict())


@router.post("/jobs/{job_id}/cancel", response_model=JobCancelResponse)
def cancel_job(job_id: str, request: Request) -> JobCancelResponse:
    jobs = request.app.state.jobs
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    ok = jobs.cancel(job_id)
    job = jobs.get(job_id)
    return JobCancelResponse(job_id=job_id, status=job.status if job else "unknown", cancelled=ok)


@router.get("/jobs/{job_id}/result", response_model=JobResultResponse)
def get_job_result(job_id: str, request: Request) -> JobResultResponse:
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    result = job.result or {}
    return JobResultResponse(
        job_id=job.job_id,
        status=job.status,
        mask_path=result.get("mask_path"),
        mask_meta_path=result.get("mask_meta_path"),
        geometry=result.get("geometry"),
        labels=result.get("labels", {}) or {},
        stats=result.get("stats", {}) or {},
    )
