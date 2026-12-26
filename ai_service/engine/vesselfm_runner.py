"""Original VesselFM CT inference with binary-mask output."""
from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..imaging.volume_io import load_volume, save_mask, save_volume_nifti
from ..models import vesselfm


def _resolve_device(torch: Any, requested: str) -> Any:
    value = str(requested or "auto").strip().lower()
    if value in {"", "auto"}:
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif value == "cuda":
        value = "cuda:0"

    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported VesselFM device: {value}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but the AI-service environment cannot access a CUDA GPU")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is not available")
    return device


def _load_model(models_dir: Path, device: Any, torch: Any) -> Any:
    from monai.networks.nets import DynUNet  # type: ignore

    checkpoint_path = vesselfm.checkpoint_path(models_dir)
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise FileNotFoundError(f"VesselFM checkpoint is missing or empty: {checkpoint_path}")

    model = DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        strides=((1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)),
        kernel_size=((3, 3, 3),) * 6,
        upsample_kernel_size=((2, 2, 2),) * 5,
        filters=(32, 64, 128, 256, 320, 320),
        res_block=True,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def _resample_isotropic(image: Any, sitk: Any) -> tuple[Any, tuple[float, float, float], bool]:
    spacing = image.GetSpacing()
    if len(spacing) != 3:
        raise ValueError("VesselFM requires a three-dimensional image spacing")
    original_spacing_xyz = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    original_spacing = np.asarray(original_spacing_xyz, dtype=np.float64)
    if np.allclose(original_spacing, original_spacing[0], rtol=0.0, atol=1e-6):
        return image, original_spacing_xyz, False

    duplicate_spacing = next(
        (
            float(spacing)
            for spacing in original_spacing
            if np.count_nonzero(np.isclose(original_spacing, spacing, rtol=0.0, atol=1e-6)) == 2
        ),
        None,
    )
    target_value = duplicate_spacing if duplicate_spacing is not None else float(np.min(original_spacing))
    target_spacing = np.full(3, target_value, dtype=np.float64)
    target_spacing_xyz = (
        float(target_spacing[0]),
        float(target_spacing[1]),
        float(target_spacing[2]),
    )
    target_size = np.maximum(
        np.round(np.asarray(image.GetSize(), dtype=np.float64) * (original_spacing / target_spacing)).astype(int),
        1,
    )

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetOutputSpacing(target_spacing_xyz)
    resampler.SetSize([int(v) for v in target_size])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    return resampler.Execute(image), target_spacing_xyz, True


def _reference_image(
    input_path: Path,
    output_dir: Path,
    volume: np.ndarray,
    in_meta: dict[str, Any],
    geometry: dict[str, Any],
    sitk: Any,
) -> tuple[Any, str | None]:
    name = input_path.name.lower()
    if name.endswith(".nii") or name.endswith(".nii.gz"):
        reference_path = input_path
        staged_path = None
    else:
        from .inference_engine import _merged_physical_geometry

        physical = _merged_physical_geometry(in_meta, geometry)
        spacing_xyz = physical.get("spacing_xyz_mm", [1.0, 1.0, 1.0])
        staged_path = output_dir / "input_volume.nii.gz"
        saved_path = save_volume_nifti(
            staged_path,
            volume,
            spacing_zyx_mm=list(reversed(spacing_xyz)),
            origin_xyz_mm=physical.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
            direction=physical.get("direction"),
        )
        reference_path = Path(saved_path)
        if not (reference_path.name.lower().endswith(".nii") or reference_path.name.lower().endswith(".nii.gz")):
            raise RuntimeError(
                "VesselFM needs SimpleITK to stage non-NIfTI inputs; install it in the AI-service environment."
            )

    image = sitk.ReadImage(str(reference_path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("VesselFM requires a single-channel 3D volume")
    if tuple(reversed(image.GetSize())) != tuple(volume.shape):
        raise ValueError("Input NIfTI geometry does not match the loaded 3D volume")
    return image, str(staged_path) if staged_path is not None else None


def run_vesselfm(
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
    """Run original VesselFM and restore its binary result to the input grid."""
    from .inference_engine import ENGINE_VERSION, InferenceOutput

    if not vesselfm.is_installed(engine.models_dir):
        raise FileNotFoundError(
            f"VesselFM is not installed at {vesselfm.model_root(engine.models_dir)}. "
            "Install it from the AI model list before running inference."
        )
    requested_parameters = dict(parameters or {})
    if requested_parameters:
        unsupported = ", ".join(sorted(requested_parameters))
        raise ValueError(f"VesselFM does not support inference parameters: {unsupported}")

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

    report(0.05, "Validating VesselFM input")
    volume, in_meta = load_volume(in_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    input_shape = tuple(int(value) for value in volume.shape)
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(input_shape):
        raise ValueError(f"Input shape {list(input_shape)} does not match geometry manifest {expected_shape}")
    modality = str(geometry.get("modality") or in_meta.get("modality") or "").strip().upper()
    if modality and modality != "CT":
        raise ValueError(f"VesselFM is a CT model; received modality={modality}.")

    try:
        import torch  # type: ignore
        import SimpleITK as sitk  # type: ignore
        from monai.inferers import SlidingWindowInfererAdapt  # type: ignore
        from monai.transforms import Compose, EnsureChannelFirst, ScaleIntensityRangePercentiles  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "VesselFM requires PyTorch, MONAI, and SimpleITK in the AI-service environment."
        ) from exc

    actual_device = _resolve_device(torch, device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_work_dir = out_dir / "vesselfm"
    model_work_dir.mkdir(parents=True, exist_ok=True)
    reference_image, staged_input = _reference_image(in_path, model_work_dir, volume, in_meta, geometry, sitk)
    del volume
    inference_image, target_spacing, resampled_to_isotropic = _resample_isotropic(reference_image, sitk)

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.18, "Loading VesselFM checkpoint")
    started = time.monotonic()

    report(0.32, f"Running VesselFM on {actual_device}")
    transforms = Compose(
        [
            EnsureChannelFirst(channel_dim="no_channel"),
            ScaleIntensityRangePercentiles(
                lower=1,
                upper=99,
                b_min=0,
                b_max=1,
                clip=True,
            ),
        ]
    )
    image_array = np.asarray(sitk.GetArrayFromImage(inference_image), dtype=np.float32)
    if not np.isfinite(image_array).all():
        raise ValueError("VesselFM input contains non-finite intensity values")
    inference_shape = tuple(int(value) for value in image_array.shape)
    transformed_image = transforms(image_array)
    if transformed_image is None:
        raise ValueError("VesselFM preprocessing did not return an image array")
    transformed_array = np.asarray(transformed_image, dtype=np.float32)
    if transformed_array.shape != (1, *inference_shape):
        raise ValueError(f"VesselFM preprocessing returned unexpected shape {transformed_array.shape}")
    image_tensor = torch.as_tensor(transformed_array, dtype=torch.float32).unsqueeze(0)
    del image_array, transformed_array

    def infer_on_device(inference_device: Any) -> tuple[Any, Any]:
        model = _load_model(Path(engine.models_dir), inference_device, torch)
        inferer = SlidingWindowInfererAdapt(
            roi_size=(128, 128, 128),
            sw_batch_size=1,
            overlap=0.5,
            mode="constant",
            sigma_scale=0.125,
            padding_mode="constant",
            sw_device=inference_device,
            device=torch.device("cpu"),
        )
        with torch.inference_mode():
            logits = inferer(image_tensor, model)
        return model, logits

    oom_message: str | None = None
    try:
        model, logits = infer_on_device(actual_device)
    except torch.cuda.OutOfMemoryError as exc:
        if actual_device.type != "cuda":
            raise
        if cancelled():
            raise RuntimeError("Job cancelled by user") from exc
        oom_message = str(exc)

    if oom_message is not None:
        report(0.34, "CUDA memory exhausted; retrying VesselFM on CPU (may be slower)")
        logging.getLogger(__name__).warning(
            "VesselFM CUDA inference ran out of memory; retrying on CPU: %s",
            oom_message,
        )
        gc.collect()
        torch.cuda.empty_cache()
        actual_device = torch.device("cpu")
        model, logits = infer_on_device(actual_device)

    if not isinstance(logits, torch.Tensor):
        raise TypeError("VesselFM inference returned a non-tensor result")
    if logits.ndim != 5 or logits.shape[:2] != (1, 1):
        raise ValueError(f"VesselFM returned unexpected logits shape {tuple(logits.shape)}")
    probabilities = torch.sigmoid(logits)[0, 0]
    if tuple(probabilities.shape) != inference_shape:
        raise ValueError(
            f"VesselFM returned spatial shape {tuple(probabilities.shape)}, "
            f"expected {inference_shape}"
        )
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("VesselFM returned non-finite probabilities")
    isotropic_mask = (probabilities > 0.5).to(dtype=torch.uint8).cpu().numpy()
    del image_tensor, logits, probabilities, model
    elapsed = time.monotonic() - started

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.84, "Restoring VesselFM mask to the input physical grid")
    mask_image = sitk.GetImageFromArray(isotropic_mask)
    del isotropic_mask
    mask_image.CopyInformation(inference_image)
    aligned_image = sitk.Resample(
        mask_image,
        reference_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    mask = np.asarray(sitk.GetArrayFromImage(aligned_image), dtype=np.uint8)
    if tuple(mask.shape) != input_shape:
        raise ValueError(
            f"VesselFM output shape {list(mask.shape)} does not match input shape {list(input_shape)} "
            "after physical-space restoration"
        )

    report(0.94, "Saving VesselFM binary mask and provenance")
    spacing_xyz = [float(v) for v in reference_image.GetSpacing()]
    origin_xyz = [float(v) for v in reference_image.GetOrigin()]
    direction = [float(v) for v in reference_image.GetDirection()]
    labels = dict(vesselfm.LABELS)
    metadata = {
        "model_id": model_id,
        "backend": "vesselfm",
        "model_repo": vesselfm.HUB_REPO_ID,
        "model_revision": vesselfm.MODEL_REVISION,
        "checkpoint": vesselfm.CHECKPOINT_FILENAME,
        "input_path": str(in_path),
        "staged_nifti_input": staged_input,
        "shape_zyx": list(input_shape),
        "spacing_zyx_mm": list(reversed(spacing_xyz)),
        "origin_xyz_mm": origin_xyz,
        "direction": direction,
        "geometry": geometry,
        "input_meta": in_meta,
        "labels": labels,
        "parameters": {
            "threshold": 0.5,
            "patch_size_zyx": [128, 128, 128],
            "overlap": 0.5,
            "test_time_scales": [1],
            "postprocessing": False,
            "device": str(actual_device),
        },
        "target_isotropic_spacing_xyz_mm": list(target_spacing),
        "resampled_to_isotropic": resampled_to_isotropic,
        "resampled_to_input_grid": True,
        "runtime_seconds": round(elapsed, 3),
        "engine_version": ENGINE_VERSION,
        "usage_note": "Research-only, non-commercial model; not clinically validated. Review the binary mask.",
    }
    mask_path = out_dir / f"{model_id}_mask.nii.gz"
    saved_mask_path = save_mask(mask_path, mask, metadata=metadata)
    meta_path = out_dir / f"{model_id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    stats = engine._mask_stats(mask)
    stats.update(
        {
            "device": str(actual_device),
            "runtime_seconds": round(elapsed, 3),
            "resampled_to_isotropic": resampled_to_isotropic,
            "resampled_to_input_grid": True,
        }
    )
    return InferenceOutput(
        mask_path=str(saved_mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
