"""nnU-Net v2 inference runner for published checkpoints.

Like the TotalSegmentator backend, the upstream CLI (``nnUNetv2_predict``) runs
in a child process so a MedView job can be cancelled without leaving inference
running inside the FastAPI worker.

The installed model lives in the MedView models directory and is exposed to the
CLI as ``$nnUNet_results``; nothing is downloaded at inference time, so a run is
reproducible from the tree that ``models/nnunet_v2.py`` verified at install.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from ..imaging.volume_io import load_volume, save_mask, save_volume_nifti
from ..models import nnunet_v2

_RUN_LOCK = threading.Lock()
_PREDICT_EXE = "nnUNetv2_predict"


def _executable_candidates() -> list[Path]:
    """Where the CLI can live, in the order nnU-Net's pip install puts it."""
    names = [_PREDICT_EXE, f"{_PREDICT_EXE}.exe", f"{_PREDICT_EXE}-script.py"]
    candidates: list[Path] = []
    which = shutil.which(_PREDICT_EXE)
    if which:
        candidates.append(Path(which))
    # The AI-service environment that runs this code: Scripts/ on Windows,
    # bin/ elsewhere. Checking explicitly keeps working when the service was
    # started without activating the venv.
    bin_dir = Path(sys.executable).parent
    for name in names:
        candidates.append(bin_dir / name)
    return candidates


def predict_executable() -> Path:
    for candidate in _executable_candidates():
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "nnU-Net v2 is not installed in the AI-service Python environment "
        f"({_PREDICT_EXE} was not found next to {sys.executable}). "
        "Install it there, for example: "
        "scripts/ai/setup_ai_env.py --venv .venv-ai --with-nnunet"
    )


def _command_prefix(executable: Path) -> list[str]:
    if os.name != "nt":
        return [str(executable)]
    if executable.suffix.lower() == ".exe":
        # Windows console-script launchers embed the venv path and stop working
        # if that environment is moved. Use the active interpreter instead.
        return [
            sys.executable,
            "-c",
            "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()",
        ]
    return [sys.executable, str(executable)]


# nnU-Net 2.9.0 switched checkpoints to safetensors; 2.8 and older cannot read
# them. The published KiTS21 checkpoint is safetensors, so an environment that
# installed an older nnU-Net would otherwise fail deep inside torch loading.
_SAFETENSORS_MIN_VERSION = (2, 9)


def _installed_nnunet_version() -> tuple[int, ...] | None:
    try:
        from importlib.metadata import version

        return tuple(int(part) for part in version("nnunetv2").split(".")[:2])
    except Exception:
        return None


def check_checkpoint_readable(models_dir: str | Path, record: Any) -> None:
    """Fail early, with an upgrade instruction, if nnU-Net cannot read the weights."""
    checkpoint_file = nnunet_v2.checkpoint_path(models_dir, record)
    if checkpoint_file.suffix.lower() != ".safetensors":
        return
    installed = _installed_nnunet_version()
    if installed is None or installed >= _SAFETENSORS_MIN_VERSION:
        # Unknown version: let the CLI speak for itself rather than block a
        # working setup.
        return
    raise RuntimeError(
        f"The installed nnU-Net {'.'.join(str(v) for v in installed)} cannot read "
        f"{checkpoint_file.name}: safetensors checkpoints need nnU-Net 2.9.0 or newer "
        "(Python 3.11+). Upgrade the AI-service environment: "
        "pip install -U nnunetv2"
    )


_ENVIRONMENT_CHECK: dict[str, str] = {}


def check_environment(python_executable: str | Path | None = None, *, timeout_s: float = 180) -> None:
    """Prove the AI environment can import nnU-Net before spawning the CLI.

    `nnUNetv2_predict` is launched with the AI-service interpreter. When that
    environment cannot import torch or nnunetv2 (a broken CUDA/DLL install after
    a pip upgrade, a moved venv, a wrong architecture), the child dies during
    startup, writes nothing at all to the log, and the job reports the useless
    "exited with code 1" with no output. This preflight turns that into a named
    failure. The result is cached per process: it is a setup check, not a
    per-job one.
    """
    interpreter = str(python_executable or sys.executable)
    cached = _ENVIRONMENT_CHECK.get(interpreter)
    if cached is not None:
        if cached:
            raise RuntimeError(cached)
        return
    probe = [
        interpreter,
        "-c",
        "import importlib.metadata, torch, nnunetv2; "
        "print(torch.__version__, importlib.metadata.version('nnunetv2'))",
    ]
    try:
        completed = subprocess.run(
            probe,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
    except FileNotFoundError as exc:
        message = f"The AI-service Python interpreter was not found: {interpreter} ({exc})"
        _ENVIRONMENT_CHECK[interpreter] = message
        raise RuntimeError(message) from exc
    except subprocess.TimeoutExpired as exc:
        message = (
            f"The AI-service environment did not finish importing nnU-Net within "
            f"{int(timeout_s)}s ({interpreter}). Check the AI environment."
        )
        _ENVIRONMENT_CHECK[interpreter] = message
        raise RuntimeError(message) from exc
    if completed.returncode == 0:
        _ENVIRONMENT_CHECK[interpreter] = ""
        return
    detail = (completed.stderr or completed.stdout or "").strip()
    detail = detail[-1500:] if detail else "(no output)"
    message = (
        f"The AI-service environment cannot import nnU-Net or PyTorch, so the "
        f"inference child process stops before it can log anything.\n"
        f"Interpreter: {interpreter}\n{detail}\n"
        "Reinstall the AI environment: python scripts/ai/setup_ai_env.py --with-nnunet"
    )
    _ENVIRONMENT_CHECK[interpreter] = message
    raise RuntimeError(message)


def _direction_from_geometry(geometry: dict[str, Any], in_meta: dict[str, Any]) -> list[float] | None:
    direction = geometry.get("direction")
    if direction is not None:
        return [float(value) for value in direction]
    return in_meta.get("direction")


def stage_input(
    volume: np.ndarray,
    in_meta: dict[str, Any],
    geometry: dict[str, Any],
    staging_dir: Path,
) -> Path:
    """Write the volume as ``<case>_0000.nii.gz``, the name nnU-Net requires.

    The ``_0000`` channel suffix is part of nnU-Net's input contract; a plain
    ``case.nii.gz`` is rejected by the CLI.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    target = staging_dir / "case_0000.nii.gz"
    spacing = geometry.get("spacing_zyx_mm") or in_meta.get("spacing_zyx_mm") or [1.0, 1.0, 1.0]
    origin = geometry.get("origin_xyz_mm") or in_meta.get("origin_xyz_mm") or [0.0, 0.0, 0.0]
    saved = Path(
        save_volume_nifti(
            target,
            np.asarray(volume),
            spacing_zyx_mm=spacing,
            origin_xyz_mm=origin,
            direction=_direction_from_geometry(geometry, in_meta),
        )
    )
    if not saved.name.lower().endswith((".nii", ".nii.gz")):
        raise RuntimeError(
            "nnU-Net needs a NIfTI input. The service could not stage this volume because "
            "SimpleITK is unavailable; install it in the AI-service environment."
        )
    if saved != target:
        shutil.copyfile(saved, target)
    return target


def build_command(
    executable: Path,
    *,
    record: Any,
    models_dir: str | Path,
    input_dir: Path,
    output_dir: Path,
    device: str,
) -> list[str]:
    """The official CLI invocation for one installed fold."""
    command = [
        *_command_prefix(executable),
        "-i", str(input_dir),
        "-o", str(output_dir),
        "-d", nnunet_v2.DATASET_ID,
        "-c", nnunet_v2.configuration(record),
        "-tr", nnunet_v2.trainer(record),
        "-p", nnunet_v2.plans(record),
        "-f", nnunet_v2.fold(record),
        "-chk", nnunet_v2.checkpoint_filename(models_dir, record),
        "--disable_progress_bar",
    ]
    if device:
        command.extend(["-device", device])
    return command


def build_env(models_dir: str | Path, record: Any, scratch_dir: Path) -> dict[str, str]:
    """Environment for the CLI: results point at the MedView install."""
    env = dict(os.environ)
    raw = scratch_dir / "raw"
    preprocessed = scratch_dir / "preprocessed"
    for path in (raw, preprocessed):
        path.mkdir(parents=True, exist_ok=True)
    env["nnUNet_results"] = str(nnunet_v2.results_root(models_dir, record))
    env["nnUNet_raw"] = str(raw)
    env["nnUNet_preprocessed"] = str(preprocessed)
    # Keep the child from spawning a thread pool per core inside the service's
    # memory budget; nnU-Net defaults to (almost) all cores.
    env.setdefault("nnUNet_def_n_proc", "1")
    return env


# nnU-Net writes .nii.gz; the extra suffixes match what load_volume() and the
# MONAI output discovery accept, so an unusual build cannot silently produce
# "no prediction" for a labelmap that is there.
_PREDICTION_SUFFIXES = (".nii", ".nii.gz", ".npz", ".npy", ".nrrd")


def find_prediction(predictions_dir: Path) -> Path:
    candidates = [
        path
        for path in predictions_dir.rglob("*")
        if path.is_file() and path.name.lower().endswith(_PREDICTION_SUFFIXES)
    ]
    if len(candidates) != 1:
        listing = [str(path.relative_to(predictions_dir)) for path in candidates[:12]]
        raise RuntimeError(
            "nnU-Net prediction must produce exactly one NIfTI labelmap; "
            f"found {len(candidates)}: {listing}"
        )
    return candidates[0]


def normalise_labelmap(mask: np.ndarray, labels: dict[str, str]) -> np.ndarray:
    """Reject non-integer/out-of-range label maps and clip to known classes."""
    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D nnU-Net labelmap, got shape {arr.shape}")
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError("nnU-Net output is empty or non-numeric")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("nnU-Net output contains non-finite values")
        rounded = np.rint(arr)
        if not np.allclose(arr, rounded, rtol=0.0, atol=1e-4):
            raise ValueError("nnU-Net output contains non-integer labels")
        arr = rounded
    if float(np.min(arr)) < 0 or float(np.max(arr)) > 255:
        raise ValueError("nnU-Net output label IDs are outside MedView's supported 0–255 range")
    if labels:
        known = {int(value) for value in labels if str(value).lstrip("-").isdigit()}
        known.add(0)
        unexpected = sorted(int(v) for v in np.unique(arr) if int(v) not in known)
        if unexpected:
            raise ValueError(
                f"nnU-Net output contains label ids {unexpected} that the installed "
                "dataset.json does not define; refusing to import an unmapped labelmap"
            )
    return arr.astype(np.uint8, copy=False)


def run_nnunet_v2(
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
    """Run an installed nnU-Net v2 checkpoint and return a MedView mask."""
    from .inference_engine import (
        ENGINE_VERSION,
        InferenceOutput,
        _geometry_matches,
        _resample_mask_to_input_grid,
        _run_cancellable_subprocess,
        _torch_cuda_available_in_subprocess,
    )

    model_id = model.id
    if not nnunet_v2.is_installed(engine.models_dir, model):
        raise FileNotFoundError(
            f"{model_id} is not installed at {nnunet_v2.results_root(engine.models_dir, model)}. "
            "Install the model before running inference."
        )
    modality = str(geometry.get("modality") or "").upper()
    if modality and modality != "CT":
        raise ValueError(
            f"{model_id} is a CT model; received modality={modality}. "
            "Select a CT series for renal mass segmentation."
        )

    def report(value: float, message: str) -> None:
        if progress:
            progress(value, message)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    if cancelled():
        raise RuntimeError("Job cancelled by user")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input volume not found: {in_path}")

    report(0.05, "Validating nnU-Net input")
    volume, in_meta = load_volume(in_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(volume.shape):
        raise ValueError(f"Input shape {list(volume.shape)} does not match geometry manifest {expected_shape}")

    executable = predict_executable()
    check_environment()
    check_checkpoint_readable(engine.models_dir, model)
    record_device = str(device or "auto").strip().lower()
    if record_device in {"", "auto"}:
        record_device = "cuda" if _torch_cuda_available_in_subprocess() else "cpu"
    elif record_device.startswith("cuda") and not _torch_cuda_available_in_subprocess():
        raise RuntimeError("CUDA was requested but the AI-service environment cannot access a CUDA GPU")
    cli_device = "cuda" if record_device.startswith("cuda") else "cpu"

    staging_dir = out_dir / "nnunet" / "input"
    predictions_dir = out_dir / "nnunet" / "predictions"
    if predictions_dir.exists():
        shutil.rmtree(predictions_dir, ignore_errors=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    report(0.15, "Staging input volume for nnU-Net")
    staged_input = stage_input(volume, in_meta, geometry, staging_dir)

    parameters = dict(parameters or {})
    env = build_env(engine.models_dir, model, out_dir / "nnunet" / "scratch")
    command = build_command(
        executable,
        record=model,
        models_dir=engine.models_dir,
        input_dir=staging_dir,
        output_dir=predictions_dir,
        device=cli_device,
    )
    log_path = out_dir / f"{model_id}_nnunet.log"

    labels = nnunet_v2.read_labels(engine.models_dir, model)
    # Serialize runs: two nnU-Net processes sharing a results tree can race on
    # the same scratch folders, and each one is already multi-threaded.
    while not _RUN_LOCK.acquire(timeout=0.25):
        if cancelled():
            raise RuntimeError("Job cancelled by user")
    try:
        if cancelled():
            raise RuntimeError("Job cancelled by user")
        report(0.3, f"Running nnU-Net {nnunet_v2.variant(model)} on {cli_device}")
        started = time.monotonic()
        return_code, tail = _run_cancellable_subprocess(
            command,
            log_path=log_path,
            timeout_s=4 * 60 * 60,
            is_cancelled=is_cancelled,
            progress=progress,
            env=env,
        )
        elapsed = time.monotonic() - started
        if cancelled():
            raise RuntimeError("Job cancelled by user")
        if return_code != 0:
            detail = " | ".join(tail[-12:])[-2400:] or "(no CLI output)"
            raise RuntimeError(
                f"nnU-Net inference exited with code {return_code}. Log: {log_path}. Output: {detail}"
            )
    finally:
        _RUN_LOCK.release()

    report(0.8, "Validating nnU-Net labelmap")
    raw_path = find_prediction(predictions_dir)
    raw_mask, mask_meta = load_volume(raw_path)
    mask = normalise_labelmap(raw_mask, labels)
    resampled = not _geometry_matches(
        tuple(int(v) for v in volume.shape),
        in_meta,
        tuple(int(v) for v in mask.shape),
        mask_meta,
    )
    if resampled:
        mask = normalise_labelmap(
            _resample_mask_to_input_grid(
                raw_path,
                staged_input,
                tuple(int(v) for v in volume.shape),
                geometry,
                mask=mask,
                mask_meta=mask_meta,
                input_meta=in_meta,
            ),
            labels,
        )
    if tuple(mask.shape) != tuple(volume.shape):
        raise ValueError(
            f"nnU-Net output shape {list(mask.shape)} does not match input shape {list(volume.shape)} "
            "after physical-space restoration"
        )
    if cancelled():
        raise RuntimeError("Job cancelled by user")

    report(0.94, "Saving nnU-Net mask and provenance")
    mask_path = out_dir / f"{model_id}_mask.npz"
    metadata = {
        "model_id": model_id,
        "backend": "nnunet_v2",
        "input_path": str(in_path),
        "staged_nifti_input": str(staged_input),
        "source_mask_path": str(raw_path),
        "shape_zyx": [int(v) for v in mask.shape],
        "geometry": geometry,
        "input_meta": in_meta,
        "mask_meta": mask_meta,
        "labels": labels,
        "nnunet": nnunet_v2.describe(engine.models_dir, model),
        "parameters": {**parameters, "device": record_device},
        "runtime_seconds": round(elapsed, 3),
        "resampled_to_input_grid": resampled,
        "log_path": str(log_path),
        "engine_version": ENGINE_VERSION,
        "usage_note": "Research use only; not clinically validated.",
    }
    save_mask(mask_path, mask, metadata=metadata)
    meta_path = out_dir / f"{model_id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    stats = engine._mask_stats(mask)
    stats.update({
        "variant": nnunet_v2.variant(model),
        "fold": nnunet_v2.fold(model),
        "device": record_device,
        "runtime_seconds": round(elapsed, 3),
        "resampled_to_input_grid": resampled,
    })
    if resampled:
        stats["warning"] = (
            "Output was restored to the input physical grid with nearest-neighbor interpolation. "
            "Verify alignment visually."
        )

    return InferenceOutput(
        mask_path=str(mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
