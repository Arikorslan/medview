from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import tempfile
from threading import Lock

from fastapi import APIRouter, Request, HTTPException
from shared.ai_protocol.schemas import ModelsResponse, ModelInfo

router = APIRouter()
_install_lock = Lock()


def _model_payload(model) -> dict:
    """Return registry metadata, including adapter and validation status."""
    return model.to_dict()


@router.get("/models", response_model=ModelsResponse)
def list_models(request: Request) -> ModelsResponse:
    reg = request.app.state.registry
    reg.refresh_install_status()
    return ModelsResponse(models=[ModelInfo(**_model_payload(m)) for m in reg.list_models()])


@router.get("/models/{model_id}", response_model=ModelInfo)
def get_model(model_id: str, request: Request) -> ModelInfo:
    reg = request.app.state.registry
    m = reg.get(model_id)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return ModelInfo(**_model_payload(m))


@router.post("/models/{model_id}/load", response_model=ModelInfo)
def load_model(model_id: str, request: Request) -> ModelInfo:
    reg = request.app.state.registry
    m = reg.get(model_id)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if m.input_requirements.get("medview_inference_ready") is False:
        raise HTTPException(status_code=400, detail="This bundle is download-only because MedView has no input/inference adapter for it yet.")
    # For now, "load" marks as ready. Real bundle preloading can be added.
    if m.bundle_id and not m.installed:
        raise HTTPException(status_code=400, detail=f"Model bundle '{m.bundle_id}' is not installed.")
    if m.backend == "nnunet_v2" and not m.installed:
        raise HTTPException(
            status_code=400,
            detail=(
                f"nnU-Net model '{m.id}' is not installed in the AI service models directory. "
                "Use Install in the AI tab, or place the nnUNet_results tree at "
                f"'{m.id}/' inside the models directory."
            ),
        )
    if m.backend == "totalsegmentator" and not m.installed:
        raise HTTPException(
            status_code=400,
            detail=(
                "TotalSegmentator is not installed in the AI-service Python environment. "
                "Install it there (for example, with scripts/ai/setup_ai_env.py --with-totalsegmentator), "
                "then restart the service."
            ),
        )
    if m.backend == "vesselfm":
        from ...models import vesselfm

        if not vesselfm.license_is_accepted(m):
            raise HTTPException(
                status_code=403,
                detail="Accept the VesselFM research-only, non-commercial terms from the AI model panel before loading it.",
            )
        if not m.installed:
            raise HTTPException(status_code=400, detail="VesselFM is not installed; install it from the AI model panel.")
    if m.backend == "kipa22":
        from ...models import kipa22

        if not kipa22.license_is_accepted(m):
            raise HTTPException(
                status_code=403,
                detail="Confirm your KiPA22 model-use rights and non-commercial research use from the AI model panel before loading it.",
            )
        if not m.installed:
            raise HTTPException(status_code=400, detail="KiPA22 is not installed; install it from the AI model panel.")
    if m.backend == "rsuper":
        from ...models import rsuper

        if not rsuper.license_is_accepted(m):
            raise HTTPException(
                status_code=403,
                detail="Accept the R-Super CC BY-NC-ND 4.0 non-commercial license from the AI model panel before loading it.",
            )
        if not m.installed:
            raise HTTPException(status_code=400, detail="R-Super is not installed; install it from the AI model panel.")
    if m.backend == "swinunetr_v4":
        from ...models import swinunetr_v4

        if not swinunetr_v4.license_is_accepted(m):
            raise HTTPException(
                status_code=403,
                detail="Accept the SwinUNETR V4 research-only terms from the AI model panel before loading it.",
            )
        if not m.installed:
            raise HTTPException(status_code=400, detail="SwinUNETR V4 is not installed; install it from the AI model panel.")
    reg.set_loaded(model_id, True)
    return ModelInfo(**_model_payload(m))


@router.post("/models/{model_id}/unload", response_model=ModelInfo)
def unload_model(model_id: str, request: Request) -> ModelInfo:
    reg = request.app.state.registry
    m = reg.get(model_id)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    reg.set_loaded(model_id, False)
    return ModelInfo(**_model_payload(m))


@router.post("/models/{model_id}/install", response_model=ModelInfo)
def install_model(model_id: str, request: Request, license_accepted: bool = False) -> ModelInfo:
    """Install a registered model into the service models directory.

    Model IDs and download sources come only from the local registry.
    """
    reg = request.app.state.registry
    m = reg.get(model_id)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if m.backend == "totalsegmentator":
        raise HTTPException(
            status_code=400,
            detail=(
                "TotalSegmentator is a Python runtime, not a MONAI bundle. Install the optional package "
                "in the AI-service environment (see docs/AI_SERVICE.md); its task weights are downloaded "
                "by upstream on first inference."
            ),
        )
    if m.backend == "vesselfm":
        from ...models import vesselfm

        if not vesselfm.license_is_accepted(m) and not license_accepted:
            raise HTTPException(
                status_code=403,
                detail="VesselFM installation requires explicit acceptance of its research-only, non-commercial terms.",
            )
        if license_accepted:
            m.license_accepted = True
            m.license_accepted_at = datetime.now(timezone.utc).isoformat()
            m.license_accepted_revision = vesselfm.MODEL_REVISION
            reg.save()
        models_dir = Path(request.app.state.config.models_dir)
        with _install_lock:
            try:
                vesselfm.install(models_dir)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"VesselFM model download failed for '{m.id}': {e}",
                ) from e
            reg.refresh_install_status()
            m = reg.get(model_id)
            if not m or not m.installed:
                raise HTTPException(status_code=500, detail="VesselFM download was not registered")
            reg.save()
            return ModelInfo(**_model_payload(m))
    if m.backend == "kipa22":
        from ...models import kipa22

        if not kipa22.license_is_accepted(m) and not license_accepted:
            raise HTTPException(
                status_code=403,
                detail=(
                    "KiPA22 installation requires explicit acknowledgment of non-commercial research use, "
                    "the upstream challenge dataset terms, and your responsibility to confirm rights to the "
                    "baseline code and weights."
                ),
            )
        if license_accepted:
            m.license_accepted = True
            m.license_accepted_at = datetime.now(timezone.utc).isoformat()
            m.license_accepted_revision = kipa22.MODEL_REVISION
            reg.save()
        models_dir = Path(request.app.state.config.models_dir)
        with _install_lock:
            try:
                kipa22.install(models_dir)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"KiPA22 model download failed for '{m.id}': {e}",
                ) from e
            reg.refresh_install_status()
            m = reg.get(model_id)
            if not m or not m.installed:
                raise HTTPException(status_code=500, detail="KiPA22 download was not registered")
            reg.save()
            return ModelInfo(**_model_payload(m))
    if m.backend == "rsuper":
        from ...models import rsuper

        if not rsuper.license_is_accepted(m) and not license_accepted:
            raise HTTPException(
                status_code=403,
                detail=(
                    "R-Super installation requires explicit acceptance of the CC BY-NC-ND 4.0 "
                    "license, including its non-commercial and no-derivatives restrictions."
                ),
            )
        if license_accepted:
            m.license_accepted = True
            m.license_accepted_at = datetime.now(timezone.utc).isoformat()
            m.license_accepted_revision = rsuper.MODEL_REVISION
            reg.save()
        models_dir = Path(request.app.state.config.models_dir)
        with _install_lock:
            try:
                rsuper.install(models_dir)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"R-Super model/source download failed for '{m.id}': {e}",
                ) from e
            reg.refresh_install_status()
            m = reg.get(model_id)
            if not m or not m.installed:
                raise HTTPException(status_code=500, detail="R-Super download was not registered")
            reg.save()
            return ModelInfo(**_model_payload(m))
    if m.backend == "swinunetr_v4":
        from ...models import swinunetr_v4

        if not swinunetr_v4.license_is_accepted(m) and not license_accepted:
            raise HTTPException(
                status_code=403,
                detail=(
                    "SwinUNETR V4 installation requires acceptance of its upstream research-only "
                    "medical disclaimer."
                ),
            )
        if license_accepted:
            m.license_accepted = True
            m.license_accepted_at = datetime.now(timezone.utc).isoformat()
            m.license_accepted_revision = swinunetr_v4.MODEL_REVISION
            reg.save()
        models_dir = Path(request.app.state.config.models_dir)
        with _install_lock:
            try:
                swinunetr_v4.install(models_dir)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"SwinUNETR V4 model download failed for '{m.id}': {e}",
                ) from e
            reg.refresh_install_status()
            m = reg.get(model_id)
            if not m or not m.installed:
                raise HTTPException(status_code=500, detail="SwinUNETR V4 download was not registered")
            reg.save()
            return ModelInfo(**_model_payload(m))
    if m.backend == "nnunet_v2":
        from ...models import nnunet_v2

        models_dir = Path(request.app.state.config.models_dir)
        with _install_lock:
            try:
                nnunet_v2.install(models_dir, m)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"nnU-Net model download failed for '{m.id}': {e}",
                ) from e
            reg.refresh_install_status()
            m = reg.get(model_id)
            if not m or not m.installed:
                raise HTTPException(status_code=500, detail="nnU-Net download was not registered")
            reg.save()
            return ModelInfo(**_model_payload(m))

    if not m.bundle_id:
        # Built-in non-bundle models are already available.
        m.installed = True
        reg.save()
        return ModelInfo(**_model_payload(m))

    models_dir = Path(request.app.state.config.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_]+", m.bundle_id):
        raise HTTPException(status_code=400, detail="Invalid bundle identifier")
    bundle_dir = models_dir / m.bundle_id
    with _install_lock:
        if bundle_dir.is_dir() and any(bundle_dir.iterdir()):
            m.installed = True
            return ModelInfo(**_model_payload(m))
        try:
            from monai.bundle import download  # type: ignore
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"MONAI is not installed in the AI service environment ({e}).") from e
        # Never expose a partially downloaded directory as installed.
        try:
            with tempfile.TemporaryDirectory(prefix=".bundle-download-", dir=models_dir) as stage:
                download(name=m.bundle_id, bundle_dir=stage)
                staged = Path(stage) / m.bundle_id
                if not staged.is_dir() or not any(staged.iterdir()):
                    raise RuntimeError("Download completed without a bundle directory")
                if not (staged / "configs" / "metadata.json").is_file():
                    raise RuntimeError("Bundle is missing configs/metadata.json")
                weights = staged / "models"
                weight_extensions = {".pt", ".pth", ".ts", ".onnx", ".safetensors"}
                if not weights.is_dir() or not any(
                    f.is_file() and f.suffix.lower() in weight_extensions and f.stat().st_size > 0
                    for f in weights.rglob("*")
                ):
                    raise RuntimeError("Bundle contains no recognizable model weights")
                if bundle_dir.exists():
                    if bundle_dir.is_dir() and not any(bundle_dir.iterdir()):
                        bundle_dir.rmdir()
                    else:
                        raise RuntimeError("Target bundle directory already exists")
                staged.rename(bundle_dir)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Bundle download failed for '{m.bundle_id}': {e}") from e
        reg.refresh_install_status()
        m = reg.get(model_id)
        if not m or not m.installed:
            raise HTTPException(status_code=500, detail="Bundle download was not registered")
        reg.save()
        return ModelInfo(**_model_payload(m))
