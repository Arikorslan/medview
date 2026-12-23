"""Cancellable TotalSegmentator runner for the optional AI-service backend.

The upstream package is executed in a child process so a MedView job can be
cancelled without leaving inference running inside the FastAPI worker thread.
All model imports/downloads stay outside the GUI process.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable
import importlib.util
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from ..imaging.volume_io import load_volume, save_mask, save_volume_nifti
from ..models.totalsegmentator import package_version, task_labels


_RUN_LOCK = threading.Lock()
_SUPPORTED_TASKS = {"total": "CT", "total_mr": "MR"}


def _command_prefix() -> list[str]:
    """Run the official upstream CLI through this service's Python interpreter."""
    try:
        available = importlib.util.find_spec("totalsegmentator") is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        raise RuntimeError(
            "TotalSegmentator is not installed in the AI-service Python environment. "
            "Install the optional package there and restart the service."
        )
    return [sys.executable, "-m", "totalsegmentator.bin.TotalSegmentator"]


def _truthy_env(name: str) -> bool:
    return str(os.environ.get(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _prepare_runtime_environment(models_dir: Path) -> tuple[dict[str, str], Path]:
    """Keep TotalSegmentator config/weights under the service model directory.

    Upstream enables anonymous usage statistics for a fresh install. MedView
    opts out by default; a deliberate opt-in is available through
    MEDVIEW_AI_TOTALSEG_USAGE_STATS=1.
    """
    configured_home = os.environ.get("MEDVIEW_AI_TOTALSEG_HOME_DIR", "")
    home = Path(configured_home).expanduser() if configured_home else models_dir / "_totalsegmentator"
    home = home.resolve()
    home.mkdir(parents=True, exist_ok=True)
    config_path = home / "config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        try:
            stored = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                config = stored
        except Exception:
            # Replace malformed runtime config with a minimal safe config.
            config = {}
    config.setdefault("totalseg_id", "medview-" + uuid.uuid4().hex[:12])
    try:
        config["prediction_counter"] = max(0, int(config.get("prediction_counter", 0)))
    except (TypeError, ValueError):
        config["prediction_counter"] = 0
    config["send_usage_stats"] = _truthy_env("MEDVIEW_AI_TOTALSEG_USAGE_STATS")
    config["statistics_disclaimer_shown"] = True
    temp_config = config_path.with_name(config_path.name + ".tmp")
    temp_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.replace(temp_config, config_path)

    env = os.environ.copy()
    env["TOTALSEG_HOME_DIR"] = str(home)
    return env, home


def _resolve_device(requested: str) -> tuple[str, str]:
    """Map MedView's auto/cuda device names to TotalSegmentator's gpu/cpu names."""
    value = str(requested or "auto").strip().lower()
    if value == "cpu":
        return "cpu", ""
    if value not in {"auto", "cuda", "gpu"} and not value.startswith(("cuda:", "gpu:")):
        raise ValueError(f"Unsupported TotalSegmentator device '{requested}'. Use auto, cpu, or cuda[:index].")

    try:
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError(f"PyTorch is required by TotalSegmentator but could not be imported: {e}") from e

    available = bool(torch.cuda.is_available())
    count = int(torch.cuda.device_count()) if available else 0
    if value == "auto":
        if available:
            return "gpu", ""
        return "cpu", "CUDA is unavailable; TotalSegmentator will run on CPU."
    if value in {"cuda", "gpu"}:
        if available:
            return "gpu", ""
        return "cpu", "CUDA was requested but is unavailable; TotalSegmentator will run on CPU."

    raw_index = value.split(":", 1)[1]
    try:
        index = int(raw_index)
    except ValueError as e:
        raise ValueError(f"Invalid TotalSegmentator device index: {requested}") from e
    if index < 0:
        raise ValueError(f"Invalid TotalSegmentator device index: {requested}")
    if available and index < count:
        return f"gpu:{index}", ""
    return "cpu", f"Requested CUDA device {index} is unavailable; TotalSegmentator will run on CPU."


def _validate_parameters(parameters: dict[str, Any], labels: dict[str, str]) -> tuple[bool, list[str], int]:
    allowed = {"fast", "roi_subset", "nr_thr_saving"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ValueError(f"Unsupported TotalSegmentator parameter(s): {', '.join(sorted(map(str, unknown)))}")

    fast = parameters.get("fast", False)
    if not isinstance(fast, bool):
        raise ValueError("TotalSegmentator parameter 'fast' must be a boolean")

    raw_subset = parameters.get("roi_subset")
    if raw_subset is None:
        roi_subset: list[str] = []
    elif isinstance(raw_subset, list) and all(isinstance(item, str) and item.strip() for item in raw_subset):
        roi_subset = list(dict.fromkeys(item.strip() for item in raw_subset))
    else:
        raise ValueError("TotalSegmentator parameter 'roi_subset' must be a list of non-empty class names")

    if roi_subset:
        valid_names = set(labels.values())
        if not valid_names:
            raise RuntimeError("Could not read the installed task's label map; cannot safely validate roi_subset")
        invalid = [name for name in roi_subset if name not in valid_names]
        if invalid:
            raise ValueError(f"Unknown roi_subset class name(s) for this task: {', '.join(invalid)}")

    raw_threads = parameters.get("nr_thr_saving", 1)
    if isinstance(raw_threads, bool):
        raise ValueError("TotalSegmentator parameter 'nr_thr_saving' must be an integer from 1 to 16")
    try:
        numeric_threads = float(raw_threads)
        if not np.isfinite(numeric_threads) or not numeric_threads.is_integer():
            raise ValueError
        nr_thr_saving = int(numeric_threads)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError("TotalSegmentator parameter 'nr_thr_saving' must be an integer from 1 to 16") from e
    if nr_thr_saving < 1 or nr_thr_saving > 16:
        raise ValueError("TotalSegmentator parameter 'nr_thr_saving' must be between 1 and 16")
    return fast, roi_subset, nr_thr_saving


def _direction_from_geometry(geometry: dict[str, Any], in_meta: dict[str, Any]) -> list[float] | None:
    row = geometry.get("row_dir_xyz")
    col = geometry.get("col_dir_xyz")
    slc = geometry.get("slice_dir_xyz")
    if all(isinstance(v, (list, tuple)) and len(v) == 3 for v in (row, col, slc)):
        # ITK's row-major matrix stores physical image-axis vectors as columns.
        return [
            float(row[0]), float(col[0]), float(slc[0]),
            float(row[1]), float(col[1]), float(slc[1]),
            float(row[2]), float(col[2]), float(slc[2]),
        ]
    direction = in_meta.get("direction")
    if isinstance(direction, (list, tuple)) and len(direction) == 9:
        return [float(v) for v in direction]
    return None


def _ensure_nifti_input(
    input_path: Path,
    output_dir: Path,
    volume: np.ndarray,
    in_meta: dict[str, Any],
    geometry: dict[str, Any],
) -> tuple[Path, bool]:
    name = input_path.name.lower()
    if name.endswith(".nii") or name.endswith(".nii.gz"):
        return input_path, False

    staged_path = output_dir / "input_volume.nii.gz"
    spacing = geometry.get("spacing_zyx_mm") or in_meta.get("spacing_zyx_mm") or [1.0, 1.0, 1.0]
    origin = geometry.get("origin_xyz_mm") or in_meta.get("origin_xyz_mm") or [0.0, 0.0, 0.0]
    saved_path = save_volume_nifti(
        staged_path,
        np.asarray(volume),
        spacing_zyx_mm=spacing,
        origin_xyz_mm=origin,
        direction=_direction_from_geometry(geometry, in_meta),
    )
    saved_path = Path(saved_path)
    if not (saved_path.name.lower().endswith(".nii") or saved_path.name.lower().endswith(".nii.gz")):
        raise RuntimeError(
            "TotalSegmentator needs a NIfTI input. The service could not stage this volume because "
            "SimpleITK is unavailable; install it in the AI-service environment."
        )
    return saved_path, True


def _geometry_matches(
    ref_shape: tuple[int, ...], ref_meta: dict[str, Any],
    mask_shape: tuple[int, ...], mask_meta: dict[str, Any],
) -> bool:
    if ref_shape != mask_shape:
        return False
    for key in ("spacing_xyz_mm", "origin_xyz_mm", "direction"):
        left = ref_meta.get(key)
        right = mask_meta.get(key)
        if left is None and right is None:
            continue
        if left is None or right is None:
            return False
        if len(left) != len(right) or not np.allclose(left, right, rtol=0.0, atol=1e-4):
            return False
    return True


def _resample_to_reference(mask_path: Path, reference_path: Path) -> np.ndarray:
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "TotalSegmentator output geometry differs from the input, but SimpleITK is unavailable "
            "for physical-space nearest-neighbor restoration."
        ) from e
    source = sitk.ReadImage(str(mask_path))
    reference = sitk.ReadImage(str(reference_path))
    aligned = sitk.Resample(
        source,
        reference,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return np.asarray(sitk.GetArrayFromImage(aligned))


def _normalise_labelmap(mask: np.ndarray, label_map: dict[str, str]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D TotalSegmentator labelmap, got shape {arr.shape}")
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError("TotalSegmentator output is empty or non-numeric")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("TotalSegmentator output contains non-finite values")
        rounded = np.rint(arr)
        if not np.allclose(arr, rounded, rtol=0.0, atol=1e-4):
            raise ValueError("TotalSegmentator multilabel output contains non-integer values")
        arr = rounded
    if float(np.min(arr)) < 0 or float(np.max(arr)) > 255:
        raise ValueError("TotalSegmentator output label IDs are outside MedView's supported 0–255 range")
    observed = {int(value) for value in np.unique(arr)}
    if label_map:
        valid = {int(value) for value in label_map if str(value).lstrip("-").isdigit()}
        valid.add(0)  # Background is zero in a multilabel segmentation.
        unexpected = observed - valid
        if unexpected:
            raise ValueError(f"TotalSegmentator output contains label ID(s) absent from task metadata: {sorted(unexpected)}")
    return arr.astype(np.uint8, copy=False)


def _stop_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _is_windows_missing_part_error(return_code: int, output_lines) -> bool:
    """Recognize TotalSegmentator/nnU-Net's Windows split-part file race."""
    if os.name != "nt" or int(return_code) == 0:
        return False
    text = "\\n".join(str(line) for line in output_lines).casefold()
    return (
        "filenotfounderror" in text
        and "nnunet_tmp_" in text
        and "s01.nii.gz" in text
        and "parts" in text
    )


def _run_cli(
    command: list[str],
    *,
    work_dir: Path,
    log_path: Path,
    env: dict[str, str],
    progress: Callable[[float, str], None] | None,
    is_cancelled: Callable[[], bool] | None,
) -> tuple[int, list[str]]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        command,
        cwd=str(work_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **kwargs,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    lines.put(line)
        finally:
            lines.put(None)

    reader = threading.Thread(target=read_output, name="totalsegmentator-log-reader", daemon=True)
    reader.start()
    tail: deque[str] = deque(maxlen=40)
    started = time.monotonic()
    last_update = started
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
            while True:
                if is_cancelled and is_cancelled():
                    raise RuntimeError("Job cancelled by user")
                try:
                    line = lines.get(timeout=0.25)
                except queue.Empty:
                    if proc.poll() is not None and not reader.is_alive():
                        break
                    now = time.monotonic()
                    if progress and now - last_update >= 8:
                        elapsed = int(now - started)
                        progress(0.35, f"TotalSegmentator is still running ({elapsed}s elapsed)")
                        last_update = now
                    continue
                if line is None:
                    if proc.poll() is not None and not reader.is_alive():
                        break
                    continue
                log_file.write(line)
                tail.append(line.rstrip())
                text = line.strip()
                now = time.monotonic()
                if progress and text and now - last_update >= 0.5:
                    progress(0.35, f"TotalSegmentator: {text[:180]}")
                    last_update = now
            return_code = proc.wait()
            log_file.flush()
        return return_code, [line for line in tail if line]
    finally:
        if proc.poll() is None:
            _stop_process_tree(proc)
        reader.join(timeout=2)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass


def run_totalsegmentator(
    engine: Any,
    *,
    model_id: str,
    task_name: str,
    modality: str,
    input_path: str,
    output_dir: str,
    geometry: dict[str, Any],
    device: str = "auto",
    parameters: dict[str, Any] | None = None,
    progress: Callable[[float, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
):
    """Run an allowlisted TotalSegmentator task and return a MedView mask."""
    # Import result types lazily to avoid coupling the optional runner to module
    # initialization and to keep imports of the base engine lightweight.
    from .inference_engine import ENGINE_VERSION, InferenceOutput

    if task_name not in _SUPPORTED_TASKS:
        raise ValueError(f"Unsupported TotalSegmentator task: {task_name!r}")
    expected_modality = _SUPPORTED_TASKS[task_name]
    if str(modality or "").upper() != expected_modality:
        raise ValueError(f"Registered task {task_name!r} is for {expected_modality}, not {modality!r}")
    input_modality = str(geometry.get("modality") or "").upper()
    if input_modality and input_modality != expected_modality:
        raise ValueError(
            f"Selected TotalSegmentator task is for {expected_modality}, but input modality is {input_modality}. "
            "Select the matching CT or MR model."
        )

    def report(value: float, message: str) -> None:
        if progress:
            progress(value, message)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    if cancelled():
        raise RuntimeError("Job cancelled by user")

    requested_params = dict(parameters or {})
    labels = task_labels(task_name)
    fast, roi_subset, nr_thr_saving = _validate_parameters(requested_params, labels)
    total_device, device_note = _resolve_device(device)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend_dir = out_dir / "totalsegmentator"
    backend_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input volume not found: {in_path}")

    report(0.05, "Validating TotalSegmentator input")
    volume, in_meta = load_volume(in_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a single 3D volume (z,y,x), got shape {volume.shape}")
    expected_shape = geometry.get("shape_zyx")
    if expected_shape and list(expected_shape) != list(volume.shape):
        raise ValueError(f"Input shape {list(volume.shape)} does not match geometry manifest {expected_shape}")
    reference_path, staged_input = _ensure_nifti_input(in_path, backend_dir, volume, in_meta, geometry)
    reference_volume, reference_meta = load_volume(reference_path)
    if list(reference_volume.shape) != list(volume.shape):
        raise ValueError("Staged NIfTI input changed the volume shape; refusing inference")

    output_mask_path = backend_dir / "segmentations.nii.gz"
    log_path = backend_dir / "totalsegmentator.log"
    command = _command_prefix() + [
        "-i", str(reference_path),
        "-o", str(output_mask_path),
        "--task", task_name,
        "--device", total_device,
        "--ml",
        "--nr_thr_saving", str(nr_thr_saving),
    ]
    if fast:
        command.append("--fast")
    if roi_subset:
        command.extend(["--roi_subset", *roi_subset])

    # TotalSegmentator updates shared config/weight files. Serialize runs in
    # this process and poll cancellation while waiting for the lock.
    while not _RUN_LOCK.acquire(timeout=0.25):
        if cancelled():
            raise RuntimeError("Job cancelled by user")
    try:
        if cancelled():
            raise RuntimeError("Job cancelled by user")
        env, _runtime_home = _prepare_runtime_environment(engine.models_dir)
        if device_note:
            report(0.25, device_note + (" Use Fast mode if appropriate for your workflow." if not fast else ""))
        elif total_device == "cpu" and not fast:
            report(0.25, "Running full-resolution TotalSegmentator on CPU; this can take a long time.")
        else:
            report(0.25, f"Starting TotalSegmentator task '{task_name}' on {total_device}")
        started = time.monotonic()
        return_code, tail = _run_cli(
            command,
            work_dir=backend_dir,
            log_path=log_path,
            env=env,
            progress=progress,
            is_cancelled=is_cancelled,
        )
        elapsed = time.monotonic() - started
        fast_fallback_reason = ""
        if cancelled():
            raise RuntimeError("Job cancelled by user")
        if _is_windows_missing_part_error(return_code, tail) and not fast:
            # Upstream nnU-Net's full-resolution, five-model split can lose a
            # temporary s01 part on Windows. Retry once with TotalSegmentator's
            # official 3 mm fast model, which produces the same class set at a
            # lower spatial resolution. Expose this change in job progress and
            # provenance rather than silently claiming a full-resolution run.
            fast_fallback_reason = (
                "Full-resolution TotalSegmentator hit the Windows nnU-Net temporary-part "
                "FileNotFoundError; retried with the upstream --fast 3 mm model."
            )
            report(0.28, fast_fallback_reason + " The result has lower spatial resolution.")
            try:
                output_mask_path.unlink(missing_ok=True)
            except OSError:
                pass
            fallback_log_path = backend_dir / "totalsegmentator-fast-fallback.log"
            fallback_command = [*command, "--fast"]
            fallback_started = time.monotonic()
            return_code, tail = _run_cli(
                fallback_command,
                work_dir=backend_dir,
                log_path=fallback_log_path,
                env=env,
                progress=progress,
                is_cancelled=is_cancelled,
            )
            elapsed += time.monotonic() - fallback_started
            log_path = fallback_log_path
            fast = True
            if cancelled():
                raise RuntimeError("Job cancelled by user")
            if return_code == 0:
                report(0.80, "Fast-mode retry succeeded; all task labels are present at lower spatial resolution.")
        if return_code != 0:
            detail = " | ".join(tail[-12:])[-2400:] or "(no CLI output)"
            if fast_fallback_reason:
                detail = f"Full-resolution Windows attempt failed and Fast retry also failed. {detail}"
            raise RuntimeError(
                f"TotalSegmentator exited with code {return_code}. Log: {log_path}. Output: {detail}"
            )
    finally:
        _RUN_LOCK.release()

    if not output_mask_path.exists() or output_mask_path.stat().st_size == 0:
        detail = " | ".join(tail[-12:])[-1600:] if "tail" in locals() else ""
        raise RuntimeError(
            "TotalSegmentator completed without producing its requested multilabel NIfTI output. "
            f"Expected: {output_mask_path}. Log: {log_path}. {detail}"
        )

    report(0.82, "Validating TotalSegmentator multilabel output")
    raw_mask, mask_meta = load_volume(output_mask_path)
    mask = _normalise_labelmap(raw_mask, labels)
    resampled = not _geometry_matches(
        tuple(int(v) for v in reference_volume.shape),
        reference_meta,
        tuple(int(v) for v in mask.shape),
        mask_meta,
    )
    if resampled:
        mask = _resample_to_reference(output_mask_path, reference_path)
        mask = _normalise_labelmap(mask, labels)
    if tuple(mask.shape) != tuple(volume.shape):
        raise ValueError(
            f"TotalSegmentator output shape {list(mask.shape)} does not match input shape {list(volume.shape)} "
            "after physical-space restoration"
        )
    if cancelled():
        raise RuntimeError("Job cancelled by user")

    report(0.94, "Saving TotalSegmentator mask and provenance")
    mask_path = out_dir / f"{model_id}_mask.npz"
    metadata = {
        "model_id": model_id,
        "backend": "totalsegmentator",
        "task_id": task_name,
        "input_path": str(in_path),
        "reference_nifti_path": str(reference_path),
        "source_mask_path": str(output_mask_path),
        "shape_zyx": [int(v) for v in mask.shape],
        "geometry": geometry,
        "input_meta": in_meta,
        "reference_meta": reference_meta,
        "mask_meta": mask_meta,
        "windows_fast_fallback_reason": fast_fallback_reason or None,
        "parameters": {
            "fast": fast,
            "roi_subset": roi_subset,
            "nr_thr_saving": nr_thr_saving,
            "device": total_device,
        },
        "totalsegmentator_version": package_version(),
        "runtime_seconds": round(elapsed, 3),
        "staged_nifti_input": staged_input,
        "resampled_to_input_grid": resampled,
        "log_path": str(log_path),
        "engine_version": ENGINE_VERSION,
        "usage_statistics_enabled": _truthy_env("MEDVIEW_AI_TOTALSEG_USAGE_STATS"),
    }
    save_mask(mask_path, mask, metadata=metadata)
    meta_path = out_dir / f"{model_id}_mask_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    stats = engine._mask_stats(mask)
    stats.update({
        "task_id": task_name,
        "device": total_device,
        "runtime_seconds": round(elapsed, 3),
        "resampled_to_input_grid": resampled,
    })
    warnings = []
    if resampled:
        warnings.append("Output was restored to the input physical grid with nearest-neighbor interpolation. Verify alignment visually.")
    if fast_fallback_reason:
        warnings.append(fast_fallback_reason + " Verify small structures carefully; the original full-resolution attempt did not complete.")
    if warnings:
        stats["warning"] = " ".join(warnings)

    return InferenceOutput(
        mask_path=str(mask_path),
        mask_meta_path=str(meta_path),
        labels=labels,
        stats=stats,
    )
