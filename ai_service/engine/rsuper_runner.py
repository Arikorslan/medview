"""Subprocess adapter for the unmodified R-Super inference implementation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import json
import os
import subprocess
import sys
import time

import numpy as np

from ..imaging.volume_io import load_volume, save_volume_nifti, save_mask
from ..models import rsuper


def run_rsuper(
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
    from .inference_engine import (
        ENGINE_VERSION,
        InferenceOutput,
        _geometry_matches,
        _merged_physical_geometry,
        _resample_mask_to_input_grid,
        _run_cancellable_subprocess,
        _torch_cuda_available_in_subprocess,
    )

    model_id = model.id
    models_dir = Path(engine.models_dir)
    if not rsuper.is_installed(models_dir):
        raise FileNotFoundError(
            f"{model_id} is not installed at {rsuper.model_root(models_dir)}. Install the model first."
        )
    if not rsuper.license_is_accepted(model):
        raise PermissionError("Accept the R-Super non-commercial model license before running inference.")

    def report(value: float, message: str) -> None:
        if progress:
            progress(value, message)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    modality = str(geometry.get("modality") or "").upper()
    if modality and modality != "CT":
        raise ValueError(f"{model_id} is a CT-only model; received modality={modality}.")
    if cancelled():
        raise RuntimeError("Job cancelled by user")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_file = Path(input_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Input volume not found: {input_file}")

    report(0.05, "Validating R-Super input")
    volume, input_meta = load_volume(input_file)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(volume.shape):
        raise ValueError(f"Input shape {list(volume.shape)} does not match geometry manifest {expected_shape}")

    record_device = str(device or "auto").strip().lower()
    cuda_available = _torch_cuda_available_in_subprocess()
    if record_device in {"", "auto"}:
        if not cuda_available:
            raise RuntimeError(
                "R-Super requires CUDA; this checkpoint does not support CPU inference."
            )
        record_device = "cuda:0"
    elif record_device == "cpu":
        raise RuntimeError("R-Super requires CUDA; CPU inference is not supported by its upstream runner.")
    elif record_device.startswith("cuda") and not cuda_available:
        raise RuntimeError("CUDA was requested but the AI-service environment cannot access a CUDA GPU")
    gpu_index = record_device.partition(":")[2] or "0"

    source_dir = rsuper.source_root(models_dir)
    predictor = source_dir / "predict_abdomenatlas.py"
    work_dir = out_dir / "r_super"
    input_dir = work_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    input_grid = _merged_physical_geometry(input_meta, geometry)
    spacing_xyz = input_grid.get("spacing_xyz_mm", [1.0, 1.0, 1.0])
    staged_input = input_dir / "case.nii.gz"
    staged_path = Path(
        save_volume_nifti(
            staged_input,
            np.asarray(volume, dtype=np.float32),
            spacing_zyx_mm=list(reversed(spacing_xyz)),
            origin_xyz_mm=input_grid.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
            direction=input_grid.get(
                "direction",
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
        )
    )
    if not staged_path.is_file():
        raise RuntimeError("Could not stage the input as NIfTI; install SimpleITK in the AI environment.")
    if staged_path != staged_input:
        staged_input = input_dir / "case.nii.gz"
        staged_input.write_bytes(staged_path.read_bytes())

    predictions_root = work_dir / "official_output"
    predictions_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(predictor),
        "--dataset",
        "abdomenatlas",
        "--model",
        "medformer",
        "--dimension",
        "3d",
        "--load",
        str(rsuper.checkpoint_path(models_dir)),
        "--img_path",
        str(input_dir),
        "--class_list",
        str(rsuper.labels_path(models_dir)),
        "--save_path",
        str(predictions_root),
        "--gpu",
        gpu_index,
        "--overwrite",
    ]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    log_path = out_dir / f"{model_id}_inference.log"

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.2, f"Running upstream R-Super inference on {record_device}")
    started = time.monotonic()
    return_code, tail = _run_cancellable_subprocess(
        command,
        log_path=log_path,
        timeout_s=4 * 60 * 60,
        is_cancelled=is_cancelled,
        progress=progress,
        cwd=source_dir,
        env=env,
    )
    elapsed = time.monotonic() - started
    if cancelled():
        raise RuntimeError("Job cancelled by user")
    if return_code != 0:
        detail = " | ".join(tail[-12:])[-2400:] or "(no R-Super output)"
        raise RuntimeError(
            f"R-Super inference exited with code {return_code}. Log: {log_path}. Output: {detail}. "
            "Check the AI-service R-Super dependencies and available GPU memory."
        )

    labels = rsuper.read_labels(models_dir)
    label_names = rsuper.LABEL_NAMES
    case_predictions = predictions_root / "abdomenatlas" / "checkpoint" / "case" / "predictions"
    expected_paths = {
        label_name: case_predictions / f"{label_name}.nii.gz"
        for label_name in label_names
    }
    missing = [name for name, path in expected_paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "R-Super completed without producing all expected class masks "
            f"(missing {missing[:8]}). Log: {log_path}"
        )

    report(0.78, "Validating R-Super class masks")
    combined = np.zeros(volume.shape, dtype=np.uint8)
    assigned_lesion = np.zeros(volume.shape, dtype=bool)
    overlap_voxels = 0
    for label_id, label_name in enumerate(label_names, start=1):
        if cancelled():
            raise RuntimeError("Job cancelled by user")
        source_mask_path = expected_paths[label_name]
        class_mask, mask_meta = load_volume(source_mask_path)
        if class_mask.ndim != 3 or class_mask.size == 0:
            raise ValueError(f"R-Super produced an invalid mask for class {label_name}")
        if not np.issubdtype(class_mask.dtype, np.number) or not np.isfinite(class_mask).all():
            raise ValueError(f"R-Super mask for class {label_name} is non-numeric or non-finite")
        if not _geometry_matches(
            tuple(int(value) for value in volume.shape),
            input_meta,
            tuple(int(value) for value in class_mask.shape),
            mask_meta,
        ):
            class_mask = _resample_mask_to_input_grid(
                source_mask_path,
                staged_input,
                tuple(int(value) for value in volume.shape),
                geometry,
                mask=class_mask,
                mask_meta=mask_meta,
                input_meta=input_meta,
            )
        if tuple(class_mask.shape) != tuple(volume.shape):
            raise ValueError(
                f"R-Super class {label_name} has shape {list(class_mask.shape)}; "
                f"expected input shape {list(volume.shape)} after alignment"
            )
        positive = np.asarray(class_mask) > 0.5
        if label_id in rsuper.LESION_LABEL_IDS:
            overlap_voxels += int(np.count_nonzero(positive & (combined != 0)))
            assign = positive & ~assigned_lesion
            combined[assign] = label_id
            assigned_lesion |= positive
        else:
            overlap_voxels += int(np.count_nonzero(positive & (combined != 0)))
            combined[positive & (combined == 0)] = label_id

    if cancelled():
        raise RuntimeError("Job cancelled by user")
    report(0.94, "Saving R-Super mask and provenance")
    metadata = {
        "model_id": model_id,
        "backend": "rsuper",
        "input_path": str(input_file),
        "staged_nifti_input": str(staged_input),
        "shape_zyx": [int(value) for value in combined.shape],
        "geometry": geometry,
        "input_meta": input_meta,
        "labels": labels,
        "rsuper": rsuper.describe(models_dir),
        "parameters": {**(parameters or {}), "device": record_device},
        "runtime_seconds": round(elapsed, 3),
        "overlapping_class_voxels": overlap_voxels,
        "output_policy": (
            "Independent class masks are combined for MedView's single-label format. "
            "Tumor labels take priority over anatomy; the first class in checkpoint label order "
            "wins where tumor classes overlap."
        ),
        "log_path": str(log_path),
        "engine_version": ENGINE_VERSION,
        "validation_status": "adapter_available_unvalidated",
        "human_review_required": True,
        "usage_note": "Research use only; not clinically validated. CUDA memory requirements vary by input.",
    }
    mask_path = out_dir / f"{model_id}_mask.npz"
    save_mask(mask_path, combined, metadata=metadata)
    meta_path = out_dir / f"{model_id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stats = engine._mask_stats(combined)
    stats.update({
        "device": record_device,
        "runtime_seconds": round(elapsed, 3),
        "overlapping_class_voxels": overlap_voxels,
        "warning": (
            "This multi-organ model's MedView adapter has not been independently validated. "
            "R-Super requires CUDA and may need substantial GPU memory."
        ),
    })
    return InferenceOutput(
        mask_path=str(mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
