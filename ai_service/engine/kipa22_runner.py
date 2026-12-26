"""KiPA22 DenseBiasNet inference with multi-class label output."""
from __future__ import annotations

import gc
import importlib.util
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..imaging.volume_io import load_volume, save_mask
from ..models import kipa22


def _resolve_device(torch: Any, requested: str) -> Any:
    value = str(requested or "auto").strip().lower()
    if value in {"", "auto"}:
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif value == "cuda":
        value = "cuda:0"

    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported KiPA22 device: {value}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but the AI-service environment cannot access a CUDA GPU")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is not available")
    return device


def _load_model(models_dir: Path, device: Any, torch: Any) -> Any:
    root = kipa22.model_root(models_dir)
    source_path = root / kipa22.MODEL_CODE_FILENAME
    checkpoint_path = root / kipa22.CHECKPOINT_FILENAME
    if not kipa22.verify_artifact(source_path, kipa22.MODEL_CODE_FILENAME):
        raise RuntimeError("KiPA22 model implementation is missing or failed integrity verification")
    if not kipa22.verify_artifact(checkpoint_path, kipa22.CHECKPOINT_FILENAME):
        raise RuntimeError("KiPA22 checkpoint is missing or failed integrity verification")

    spec = importlib.util.spec_from_file_location("medview_kipa22_densebiasnet", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load the pinned KiPA22 model implementation: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.DenseBiasNet(n_channels=1, n_classes=5)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def run_kipa22(
    engine: Any,
    *,
    model_id: str,
    input_path: str,
    output_dir: str,
    geometry: dict[str, Any],
    device: str = "auto",
    parameters: dict[str, Any] | None = None,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
):
    """Run the pinned KiPA22 baseline and return its five-class segmentation."""
    from .inference_engine import ENGINE_VERSION, InferenceOutput, _merged_physical_geometry

    if not kipa22.is_installed(engine.models_dir):
        raise FileNotFoundError(
            f"KiPA22 is not installed at {kipa22.model_root(engine.models_dir)}. "
            "Install it from the AI model list before running inference."
        )
    requested_parameters = dict(parameters or {})
    if requested_parameters:
        unsupported = ", ".join(sorted(requested_parameters))
        raise ValueError(f"KiPA22 does not support inference parameters: {unsupported}")

    def report(value: float, message: str) -> None:
        if progress:
            progress(value, message)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    if cancelled():
        raise RuntimeError("Job cancelled by user")

    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input volume not found: {in_path}")
    report(0.05, "Validating KiPA22 input")
    volume, in_meta = load_volume(in_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    input_shape = tuple(int(value) for value in volume.shape)
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(input_shape):
        raise ValueError(f"Input shape {list(input_shape)} does not match geometry manifest {expected_shape}")
    modality = str(geometry.get("modality") or in_meta.get("modality") or "").strip().upper()
    if modality and modality != "CT":
        raise ValueError(f"KiPA22 is a CT model; received modality={modality}.")
    if not np.isfinite(volume).all():
        raise ValueError("KiPA22 input contains non-finite intensity values")

    try:
        import torch  # type: ignore
    except Exception as exc:
        raise RuntimeError("KiPA22 requires PyTorch in the AI-service environment.") from exc

    actual_device = _resolve_device(torch, device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report(0.18, "Loading KiPA22 DenseBiasNet checkpoint")
    started = time.monotonic()

    # This matches the official KiPA22 baseline input transform.
    image_array = np.clip(np.asarray(volume, dtype=np.float32), 0.0, 2048.0) / 2048.0
    image_tensor = torch.as_tensor(image_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    del image_array, volume

    def infer_on_device(inference_device: Any) -> Any:
        model = _load_model(Path(engine.models_dir), inference_device, torch)
        image = image_tensor.to(device=inference_device)
        if inference_device.type == "cuda":
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                probabilities = model(image)
            probabilities = probabilities.cpu()
        else:
            with torch.inference_mode():
                probabilities = model(image)
        del image, model
        return probabilities

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.32, f"Running KiPA22 on {actual_device}")
    oom_message: str | None = None
    probabilities: Any | None = None
    try:
        probabilities = infer_on_device(actual_device)
    except torch.cuda.OutOfMemoryError as exc:
        if actual_device.type != "cuda":
            raise
        if cancelled():
            raise RuntimeError("Job cancelled by user") from exc
        oom_message = str(exc)

    if oom_message is not None:
        report(0.34, "CUDA memory exhausted; retrying KiPA22 on CPU (may be slower)")
        logging.getLogger(__name__).warning(
            "KiPA22 CUDA inference ran out of memory; retrying on CPU: %s", oom_message
        )
        gc.collect()
        torch.cuda.empty_cache()
        actual_device = torch.device("cpu")
        probabilities = infer_on_device(actual_device)

    if probabilities is None:
        raise RuntimeError("KiPA22 inference did not produce model output")
    if not isinstance(probabilities, torch.Tensor):
        raise TypeError("KiPA22 inference returned a non-tensor result")
    if probabilities.ndim != 5 or probabilities.shape[:2] != (1, 5):
        raise ValueError(f"KiPA22 returned unexpected output shape {tuple(probabilities.shape)}")
    if tuple(probabilities.shape[2:]) != input_shape:
        raise ValueError(
            f"KiPA22 returned spatial shape {tuple(probabilities.shape[2:])}, expected {input_shape}"
        )
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("KiPA22 returned non-finite class probabilities")
    mask = torch.argmax(probabilities[0], dim=0).to(dtype=torch.uint8).cpu().numpy()
    del image_tensor, probabilities
    if actual_device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = time.monotonic() - started

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.88, "Saving KiPA22 multi-class mask and provenance")
    physical = _merged_physical_geometry(in_meta, geometry)
    spacing_xyz = physical.get("spacing_xyz_mm", [1.0, 1.0, 1.0])
    origin_xyz = physical.get("origin_xyz_mm", [0.0, 0.0, 0.0])
    direction = physical.get("direction")
    labels = dict(kipa22.LABELS)
    metadata = {
        "model_id": model_id,
        "backend": "kipa22",
        "model_repo": kipa22.HUB_REPO_ID,
        "model_revision": kipa22.MODEL_REVISION,
        "checkpoint": kipa22.CHECKPOINT_FILENAME,
        "input_path": str(in_path),
        "shape_zyx": list(input_shape),
        "spacing_zyx_mm": list(reversed(spacing_xyz)),
        "origin_xyz_mm": origin_xyz,
        "direction": direction,
        "geometry": geometry,
        "input_meta": in_meta,
        "labels": labels,
        "parameters": {
            "intensity_clip_hu": [0.0, 2048.0],
            "inference_mode": "full_volume (matches official KiPA22 baseline demo)",
            "precision": "cuda_mixed_float16" if actual_device.type == "cuda" else "float32",
            "device": str(actual_device),
        },
        "resampled_to_input_grid": False,
        "runtime_seconds": round(elapsed, 3),
        "engine_version": ENGINE_VERSION,
        "license_acknowledgment_revision": kipa22.MODEL_REVISION,
        "usage_note": (
            "Non-commercial research only. Confirm rights to use the official baseline artifacts; "
            "review the KiPA22 challenge CC BY-NC-ND 3.0 dataset terms. Not clinically validated; "
            "human review is required."
        ),
    }
    mask_path = out_dir / f"{model_id}_mask.nii.gz"
    saved_mask_path = save_mask(mask_path, mask, metadata=metadata)
    meta_path = out_dir / f"{model_id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stats = engine._mask_stats(mask)
    stats.update({"device": str(actual_device), "runtime_seconds": round(elapsed, 3)})
    report(1.0, "KiPA22 segmentation complete")
    return InferenceOutput(
        mask_path=str(saved_mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
