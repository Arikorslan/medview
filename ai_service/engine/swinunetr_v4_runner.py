"""SwinUNETR V4 liver and tumor inference."""
from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..imaging.volume_io import load_volume, save_mask, save_volume_nifti
from ..models import swinunetr_v4

_ROI_SIZE = (96, 96, 64)
_TARGET_SPACING = (1.5, 1.5, 2.0)
_GPU_SW_BATCH_SIZE = 4


def _resolve_device(torch: Any, requested: str) -> Any:
    value = str(requested or "auto").strip().lower()
    if value in {"", "auto"}:
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif value == "cuda":
        value = "cuda:0"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported SwinUNETR V4 device: {value}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but the AI-service environment cannot access a CUDA GPU")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is not available")
    return device


def _load_model(models_dir: Path, device: Any, torch: Any) -> Any:
    from monai.networks.nets import SwinUNETR  # type: ignore

    checkpoint_path = swinunetr_v4.checkpoint_path(models_dir)
    if not swinunetr_v4.is_installed(models_dir):
        raise FileNotFoundError(f"SwinUNETR V4 checkpoint is not installed: {checkpoint_path}")

    model = SwinUNETR(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,
        feature_size=48,
        use_checkpoint=False,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def _make_preprocessor(monai_transforms: Any) -> Any:
    return monai_transforms.Compose(
        [
            monai_transforms.LoadImaged(keys="image"),
            monai_transforms.EnsureChannelFirstd(keys="image"),
            monai_transforms.Orientationd(keys="image", axcodes="RAS"),
            monai_transforms.Spacingd(
                keys="image",
                pixdim=_TARGET_SPACING,
                mode="bilinear",
            ),
            monai_transforms.ScaleIntensityRanged(
                keys="image",
                a_min=-200,
                a_max=250,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            monai_transforms.CropForegroundd(keys="image", source_key="image"),
        ]
    )


def _infer_logits(
    image: Any,
    *,
    model: Any,
    device: Any,
    sw_batch_size: int,
    torch: Any,
    inferers: Any,
) -> Any:
    inferer = inferers.SlidingWindowInferer(
        roi_size=_ROI_SIZE,
        sw_batch_size=sw_batch_size,
        overlap=0.25,
        mode="gaussian",
        sw_device=device,
        device=torch.device("cpu"),
    )
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return inferer(image, model)
        return inferer(image, model)


def _run_on_device(
    image: Any,
    *,
    models_dir: Path,
    device: Any,
    sw_batch_size: int,
    torch: Any,
    inferers: Any,
) -> Any:
    model = _load_model(models_dir, device, torch)
    try:
        return _infer_logits(
            image,
            model=model,
            device=device,
            sw_batch_size=sw_batch_size,
            torch=torch,
            inferers=inferers,
        )
    finally:
        del model


def _restore_labelmap(
    labelmap: Any,
    *,
    data: dict[str, Any],
    preprocessor: Any,
    torch: Any,
    transforms: Any,
    input_shape: tuple[int, int, int],
) -> np.ndarray:
    keep_largest = transforms.KeepLargestConnectedComponent(applied_labels=[1])
    data["pred"] = keep_largest(labelmap)
    restored = transforms.Invertd(
        keys="pred",
        transform=preprocessor,
        orig_keys="image",
        nearest_interp=True,
        to_tensor=True,
    )(data)["pred"]
    if isinstance(restored, torch.Tensor):
        restored = restored.detach().cpu().numpy()
    restored = np.asarray(restored)
    if restored.ndim == 4 and restored.shape[0] == 1:
        restored = restored[0]
    if restored.ndim != 3:
        raise ValueError(f"SwinUNETR V4 inverse transform returned unexpected shape {restored.shape}")
    mask = np.transpose(restored, (2, 1, 0))
    if tuple(mask.shape) != input_shape:
        raise ValueError(
            f"SwinUNETR V4 output shape {list(mask.shape)} does not match input shape "
            f"{list(input_shape)} after restoring the original image grid"
        )
    if not np.isin(mask, (0, 1, 2)).all():
        raise ValueError("SwinUNETR V4 returned a label outside its documented classes 0, 1, and 2")
    return mask.astype(np.uint8, copy=False)


def run_swinunetr_v4(
    engine: Any,
    *,
    model: Any,
    input_path: str,
    output_dir: str,
    geometry: dict[str, Any],
    device: str = "auto",
    parameters: dict[str, Any] | None = None,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
):
    """Run the pinned SwinUNETR V4 checkpoint and restore its three-class mask."""
    from .inference_engine import ENGINE_VERSION, InferenceOutput, _merged_physical_geometry

    models_dir = Path(engine.models_dir)
    if not swinunetr_v4.is_installed(models_dir):
        raise FileNotFoundError(
            f"SwinUNETR V4 is not installed at {swinunetr_v4.model_root(models_dir)}. "
            "Install it from the AI model list before running inference."
        )
    if not swinunetr_v4.license_is_accepted(model):
        raise PermissionError("Accept the SwinUNETR V4 research-only terms before running inference.")
    requested_parameters = dict(parameters or {})
    if requested_parameters:
        unsupported = ", ".join(sorted(requested_parameters))
        raise ValueError(f"SwinUNETR V4 does not support inference parameters: {unsupported}")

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

    report(0.05, "Validating SwinUNETR V4 input")
    volume, in_meta = load_volume(in_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    input_shape = tuple(int(value) for value in volume.shape)
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(input_shape):
        raise ValueError(f"Input shape {list(input_shape)} does not match geometry manifest {expected_shape}")
    modality = str(geometry.get("modality") or in_meta.get("modality") or "").strip().upper()
    if modality and modality != "CT":
        raise ValueError(f"SwinUNETR V4 is a CT model; received modality={modality}.")
    if not np.isfinite(volume).all():
        raise ValueError("SwinUNETR V4 input contains non-finite intensity values")

    try:
        import torch  # type: ignore
        from monai import inferers, transforms  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "SwinUNETR V4 requires PyTorch and MONAI in the AI-service environment."
        ) from exc

    actual_device = _resolve_device(torch, device)
    out_dir = Path(output_dir)
    work_dir = out_dir / "swinunetr_v4"
    input_dir = work_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    physical = _merged_physical_geometry(in_meta, geometry)
    spacing_xyz = physical.get("spacing_xyz_mm", [1.0, 1.0, 1.0])
    staged_input = input_dir / "case.nii.gz"
    saved_input = Path(
        save_volume_nifti(
            staged_input,
            np.asarray(volume, dtype=np.float32),
            spacing_zyx_mm=list(reversed(spacing_xyz)),
            origin_xyz_mm=physical.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
            direction=physical.get("direction"),
        )
    )
    if saved_input != staged_input or not staged_input.is_file():
        raise RuntimeError(
            "SwinUNETR V4 requires SimpleITK to stage the CT input as a geometry-preserving NIfTI."
        )
    del volume

    report(0.18, "Preprocessing CT for SwinUNETR V4")
    preprocessor = _make_preprocessor(transforms)
    data = preprocessor({"image": str(staged_input)})
    image = data.get("image")
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("SwinUNETR V4 preprocessing did not produce one channel of 3D image data")
    image = image.unsqueeze(0).to(dtype=torch.float32)

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.32, f"Running SwinUNETR V4 on {actual_device}")
    started = time.monotonic()
    used_sw_batch_size = _GPU_SW_BATCH_SIZE if actual_device.type == "cuda" else 1
    try:
        logits = _run_on_device(
            image,
            models_dir=models_dir,
            device=actual_device,
            sw_batch_size=used_sw_batch_size,
            torch=torch,
            inferers=inferers,
        )
    except torch.cuda.OutOfMemoryError as exc:
        if actual_device.type != "cuda":
            raise
        if cancelled():
            raise RuntimeError("Job cancelled by user") from exc
        logging.getLogger(__name__).warning(
            "SwinUNETR V4 CUDA inference ran out of memory at sliding-window batch size %d: %s",
            used_sw_batch_size,
            exc,
        )
        gc.collect()
        torch.cuda.empty_cache()
        used_sw_batch_size = 1
        report(0.34, "CUDA memory exhausted; retrying SwinUNETR V4 with one sliding window")
        try:
            logits = _run_on_device(
                image,
                models_dir=models_dir,
                device=actual_device,
                sw_batch_size=used_sw_batch_size,
                torch=torch,
                inferers=inferers,
            )
        except torch.cuda.OutOfMemoryError as retry_exc:
            if cancelled():
                raise RuntimeError("Job cancelled by user") from retry_exc
            gc.collect()
            torch.cuda.empty_cache()
            actual_device = torch.device("cpu")
            report(0.36, "CUDA memory still exhausted; retrying SwinUNETR V4 on CPU")
            logits = _run_on_device(
                image,
                models_dir=models_dir,
                device=actual_device,
                sw_batch_size=1,
                torch=torch,
                inferers=inferers,
            )

    elapsed = time.monotonic() - started
    if cancelled():
        raise RuntimeError("Job cancelled by user")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 5 or tuple(logits.shape[:2]) != (1, 3):
        shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
        raise ValueError(f"SwinUNETR V4 returned unexpected logits shape or type: {shape}")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("SwinUNETR V4 returned non-finite logits")
    labelmap = torch.argmax(logits[0], dim=0, keepdim=True)
    mask = _restore_labelmap(
        labelmap,
        data=data,
        preprocessor=preprocessor,
        torch=torch,
        transforms=transforms,
        input_shape=input_shape,
    )

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.9, "Saving SwinUNETR V4 mask and provenance")
    labels = dict(swinunetr_v4.LABELS)
    metadata = {
        "model_id": model.id,
        "backend": "swinunetr_v4",
        "model_repo": swinunetr_v4.HUB_REPO_ID,
        "model_revision": swinunetr_v4.MODEL_REVISION,
        "checkpoint": swinunetr_v4.CHECKPOINT_FILENAME,
        "checkpoint_sha256": swinunetr_v4.CHECKPOINT_SHA256,
        "input_path": str(in_path),
        "staged_nifti_input": str(staged_input),
        "shape_zyx": list(input_shape),
        "geometry": geometry,
        "input_meta": in_meta,
        "labels": labels,
        "preprocessing": {
            "orientation": "RAS",
            "spacing_xyz_mm": list(_TARGET_SPACING),
            "intensity_window_hu": [-200.0, 250.0],
            "crop_foreground": True,
            "resize_or_pad": False,
        },
        "inference": {
            "architecture": "SwinUNETR",
            "feature_size": 48,
            "roi_size": list(_ROI_SIZE),
            "sliding_window_batch_size": used_sw_batch_size,
            "overlap": 0.25,
            "blend_mode": "gaussian",
            "mixed_precision": actual_device.type == "cuda",
            "device": str(actual_device),
        },
        "runtime_seconds": round(elapsed, 3),
        "engine_version": ENGINE_VERSION,
        "validation_status": "adapter_available_unvalidated",
        "human_review_required": True,
        "usage_note": (
            "Research, education, and development only. Not clinically validated; "
            "not for diagnosis, treatment planning, or medical decisions on real patients."
        ),
    }
    mask_path = out_dir / f"{model.id}_mask.npz"
    save_mask(mask_path, mask, metadata=metadata)
    meta_path = out_dir / f"{model.id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stats = engine._mask_stats(mask)
    stats.update(
        {
            "device": str(actual_device),
            "runtime_seconds": round(elapsed, 3),
            "sliding_window_batch_size": used_sw_batch_size,
        }
    )
    return InferenceOutput(
        mask_path=str(mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
