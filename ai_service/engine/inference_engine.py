"""Inference engine.

Responsible for running model inference on an input volume.
This module keeps MONAI/PyTorch imports lazy so the service can start even when
those packages are not installed (it will report a clear error on inference).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..imaging.volume_io import load_volume, save_mask
from ..models.adapters import SpleenCTAdapter


def _normalise_physical_geometry(meta: dict[str, Any] | None) -> dict[str, list[float]]:
    """Extract comparable ITK-order geometry from a volume or AI manifest."""
    if not isinstance(meta, dict):
        return {}
    if isinstance(meta.get("geometry"), dict):
        nested = _normalise_physical_geometry(meta["geometry"])
    else:
        nested = {}
    out = dict(nested)

    spacing_xyz = meta.get("spacing_xyz_mm")
    if spacing_xyz is None:
        spacing_zyx = meta.get("spacing_zyx_mm")
        if isinstance(spacing_zyx, (list, tuple)) and len(spacing_zyx) == 3:
            spacing_xyz = list(reversed(spacing_zyx))
    if isinstance(spacing_xyz, (list, tuple)) and len(spacing_xyz) == 3:
        out["spacing_xyz_mm"] = [float(v) for v in spacing_xyz]

    origin = meta.get("origin_xyz_mm")
    if isinstance(origin, (list, tuple)) and len(origin) == 3:
        out["origin_xyz_mm"] = [float(v) for v in origin]

    direction = meta.get("direction")
    if isinstance(direction, (list, tuple)) and len(direction) == 9:
        out["direction"] = [float(v) for v in direction]
    else:
        row = meta.get("row_dir_xyz")
        col = meta.get("col_dir_xyz")
        slc = meta.get("slice_dir_xyz")
        if all(isinstance(v, (list, tuple)) and len(v) == 3 for v in (row, col, slc)):
            out["direction"] = [
                float(row[0]), float(col[0]), float(slc[0]),
                float(row[1]), float(col[1]), float(slc[1]),
                float(row[2]), float(col[2]), float(slc[2]),
            ]
        else:
            row_layout = meta.get("direction_cosines")
            if isinstance(row_layout, (list, tuple)) and len(row_layout) == 9:
                matrix = np.asarray(row_layout, dtype=float).reshape(3, 3)
                out["direction"] = matrix.T.reshape(-1).tolist()
    return out


def _merged_physical_geometry(primary: dict[str, Any] | None, fallback: dict[str, Any] | None) -> dict[str, list[float]]:
    """Use stored image metadata first, filling absent fields from the manifest."""
    first = _normalise_physical_geometry(primary)
    second = _normalise_physical_geometry(fallback)
    return {key: first.get(key, second.get(key)) for key in ("spacing_xyz_mm", "origin_xyz_mm", "direction")
            if first.get(key, second.get(key)) is not None}


def _geometry_matches(
    ref_shape: tuple[int, ...], ref_meta: dict[str, Any],
    mask_shape: tuple[int, ...], mask_meta: dict[str, Any],
) -> bool:
    """Return whether two arrays are known to share the same physical grid."""
    if tuple(ref_shape) != tuple(mask_shape):
        return False
    left = _normalise_physical_geometry(ref_meta)
    right = _normalise_physical_geometry(mask_meta)
    for key in ("spacing_xyz_mm", "origin_xyz_mm", "direction"):
        a, b = left.get(key), right.get(key)
        # Missing metadata means alignment is unknown, not evidence of mismatch.
        if a is None or b is None:
            continue
        if len(a) != len(b) or not np.allclose(a, b, rtol=0.0, atol=1e-4):
            return False
    return True


def _resample_mask_to_input_grid(
    mask_path: str | Path,
    input_path: str | Path,
    volume_shape: tuple[int, ...],
    geometry: dict[str, Any],
    *,
    mask: np.ndarray | None = None,
    mask_meta: dict[str, Any] | None = None,
    input_meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Nearest-neighbour resample a mask onto the input's actual physical grid."""
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as e:
        raise RuntimeError("SimpleITK is required to restore a MONAI mask to the input physical grid") from e

    try:
        source = sitk.ReadImage(str(mask_path))
    except Exception:
        if mask is None:
            raise
        source = sitk.GetImageFromArray(np.asarray(mask, dtype=np.uint8))
        source_geometry = _normalise_physical_geometry(mask_meta)
        if not source_geometry:
            raise RuntimeError("MONAI mask has no physical geometry and cannot be resampled")
        source.SetSpacing(source_geometry.get("spacing_xyz_mm", [1.0, 1.0, 1.0]))
        source.SetOrigin(source_geometry.get("origin_xyz_mm", [0.0, 0.0, 0.0]))
        source.SetDirection(source_geometry.get("direction", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))

    try:
        reference = sitk.ReadImage(str(input_path))
    except Exception:
        reference = None
    if reference is not None:
        if len(reference.GetSize()) != 3 or tuple(reversed(reference.GetSize())) != tuple(volume_shape):
            raise ValueError("Input image geometry does not match the loaded 3D volume")
    else:
        ref_geometry = _merged_physical_geometry(input_meta, geometry)
        shape = tuple(int(v) for v in volume_shape)
        reference = sitk.Image([shape[2], shape[1], shape[0]], sitk.sitkUInt8)
        reference.SetSpacing(ref_geometry.get("spacing_xyz_mm", [1.0, 1.0, 1.0]))
        reference.SetOrigin(ref_geometry.get("origin_xyz_mm", [0.0, 0.0, 0.0]))
        reference.SetDirection(ref_geometry.get("direction", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))

    aligned = sitk.Resample(
        source,
        reference,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return np.asarray(sitk.GetArrayFromImage(aligned))


def _torch_cuda_available_in_subprocess() -> bool:
    """Probe CUDA without retaining a second Torch runtime beside inference.

    The spleen adapter runs MONAI in a child process. Importing PyTorch in the
    service process as well can double the baseline RSS and cause avoidable OOM
    kills on CPU-only, memory-constrained hosts.
    """
    command = [
        sys.executable,
        "-c",
        "import torch; print('MEDVIEW_TORCH_CUDA_AVAILABLE=' + str(bool(torch.cuda.is_available())).lower())",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out while checking whether the AI runtime can use CUDA") from exc
    except OSError as exc:
        raise RuntimeError(f"Unable to start the AI runtime device probe: {exc}") from exc

    marker = "MEDVIEW_TORCH_CUDA_AVAILABLE="
    value = next((line.strip()[len(marker):] for line in result.stdout.splitlines() if line.strip().startswith(marker)), None)
    if result.returncode != 0 or value not in {"true", "false"}:
        detail = (result.stderr or result.stdout).strip()[-800:] or "no diagnostic output"
        raise RuntimeError(
            "PyTorch is not available or CUDA detection failed in the AI-service environment: "
            f"{detail}"
        )
    return value == "true"


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a CLI and its descendants when a MONAI job is cancelled."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            try:
                proc.terminate()
            except OSError:
                pass
    else:
        try:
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
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass


def _log_tail(path: Path, max_lines: int = 40, max_chars: int = 1200) -> list[str]:
    tail: deque[str] = deque(maxlen=max_lines)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                tail.append(line.rstrip())
    except OSError:
        return []
    lines = [line for line in tail if line]
    joined = " | ".join(lines)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
        return [joined]
    return lines


def _run_cancellable_subprocess(
    command: list[str],
    *,
    log_path: Path,
    timeout_s: float,
    is_cancelled: Callable[[], bool] | None = None,
    progress: Callable[[float, str], None] | None = None,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    """Run a long CLI without blocking cancellation checks or filling a pipe."""
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    last_progress = started
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write("Command: " + " ".join(str(part) for part in command) + "\n")
        log_file.flush()
        proc = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            **kwargs,
        )
        try:
            while proc.poll() is None:
                if is_cancelled and is_cancelled():
                    _terminate_process_tree(proc)
                    raise RuntimeError("Job cancelled by user")
                elapsed = time.monotonic() - started
                if elapsed > timeout_s:
                    _terminate_process_tree(proc)
                    raise RuntimeError(f"MONAI bundle command timed out after {int(timeout_s)} seconds")
                if progress and elapsed - (last_progress - started) >= 8:
                    progress(0.45, f"MONAI bundle CLI is still running ({int(elapsed)}s elapsed)")
                    last_progress = time.monotonic()
                time.sleep(0.25)
            return_code = int(proc.returncode or 0)
        finally:
            if proc.poll() is None:
                _terminate_process_tree(proc)
    return return_code, _log_tail(log_path)


_ADAPTERS = {
    'spleen_ct_segmentation': SpleenCTAdapter(),
}

def get_adapter(model_id: str):
    return _ADAPTERS.get(model_id)


@dataclass
class InferenceOutput:
    mask_path: str
    mask_meta_path: str
    labels: dict[str, str]
    stats: dict[str, Any]


# Single source of truth: the viewer compares this against the version the
# running service reports, so a stale service cannot masquerade as current.
from shared.ai_protocol.version import ENGINE_VERSION  # noqa: E402

class InferenceEngine:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)

    def _run_spleen_bundle_cli(
        self,
        *,
        bundle_dir: Path,
        config_file: Path,
        input_path: Path,
        output_dir: Path,
        device: str,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        """Run the spleen bundle's official initialize/run workflow.

        The bundle's ``initialize`` section loads its pretrained checkpoint.
        Calling ``evaluator.run()`` directly bypasses that step and can produce
        predictions from a randomly initialized network. This adapter therefore
        uses MONAI's bundle runner and accepts only the output file named by the
        bundle's configured postfix inside a fresh, per-run output directory.
        """
        try:
            config = json.loads(config_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Unable to read spleen inference config {config_file}: {exc}") from exc

        if config.get("load_pretrain") is not True:
            raise ValueError("Spleen bundle inference config must enable load_pretrain")
        if not config.get("initialize") or not config.get("run") or not config.get("checkpointloader"):
            raise ValueError(
                "Spleen bundle config is missing its pretrained-checkpoint initialization or run workflow"
            )
        checkpoint_path = bundle_dir / "models" / "model.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Spleen bundle pretrained checkpoint is missing: {checkpoint_path}")

        postfix = config.get("output_postfix")
        output_ext = config.get("output_ext")
        if not isinstance(postfix, str) or not postfix.strip():
            raise ValueError("Spleen bundle config has no simple output_postfix")
        if output_ext not in {".nii.gz", ".nii"}:
            raise ValueError(f"Unsupported spleen bundle output_ext: {output_ext!r}")

        output_dir.mkdir(parents=True, exist_ok=True)
        raw_output_dir = Path(tempfile.mkdtemp(prefix="monai_spleen_", dir=str(output_dir)))
        log_path = output_dir / "monai_spleen_bundle.log"
        meta_file = bundle_dir / "configs" / "metadata.json"
        logging_file = bundle_dir / "configs" / "logging.conf"

        command = [
            sys.executable,
            "-m", "monai.bundle", "run",
            "--config_file", str(config_file),
            "--bundle_root", str(bundle_dir),
        ]
        if meta_file.is_file():
            command.extend(["--meta_file", str(meta_file)])
        if logging_file.is_file():
            command.extend(["--logging_file", str(logging_file)])
        command.extend([
            "--device", str(device),
            # This bundle constructs data as [{'image': path} for path in datalist].
            # Pass paths, not dictionaries, and override before MONAI parses the config.
            "--datalist", json.dumps([str(input_path)]),
            "--output_dir", str(raw_output_dir),
            # The pretrained checkpoint is stored with its original device tag.
            # Explicit mapping is required when the selected runtime is CPU-only.
            "--checkpointloader#map_location", str(device),
            "--dataloader#num_workers", "0",
        ])
        if str(device).lower().startswith("cpu"):
            # Avoid CUDA autocast and reduce the sliding-window batch on CPU.
            command.extend([
                "--evaluator#amp", "false",
                "--inferer#sw_batch_size", "1",
            ])

        if progress:
            progress(0.45, f"Running official MONAI spleen workflow on {device}")
        return_code, tail = _run_cancellable_subprocess(
            command,
            log_path=log_path,
            timeout_s=60 * 30,
            is_cancelled=is_cancelled,
            progress=progress,
        )
        if return_code != 0:
            detail = " | ".join(tail[-12:])[-2400:] or "(no CLI output)"
            raise RuntimeError(
                f"Official MONAI spleen workflow exited with code {return_code}. "
                f"Log: {log_path}. Output: {detail}"
            )

        input_name = input_path.name
        for suffix in (".nii.gz", ".nii", ".npz"):
            if input_name.lower().endswith(suffix):
                input_name = input_name[:-len(suffix)]
                break
        expected_name = f"{input_name}_{postfix}{output_ext}"
        matches = sorted(path for path in raw_output_dir.rglob(expected_name) if path.is_file())
        if len(matches) != 1:
            produced = [
                str(path.relative_to(raw_output_dir))
                for path in sorted(raw_output_dir.rglob("*"))
                if path.is_file()
            ]
            listing = ", ".join(produced[:30]) if produced else "(no files)"
            raise RuntimeError(
                "Official MONAI spleen workflow did not create exactly one expected output. "
                f"Expected {expected_name!r} under fresh directory {raw_output_dir}; "
                f"found {len(matches)} match(es). Files: {listing}. Log: {log_path}"
            )
        return matches[0]

    def run_test_threshold(
        self,
        *,
        model_id: str,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        """Development-only pipeline test (NOT AI)."""
        parameters = parameters or {}
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        def report(p: float, msg: str) -> None:
            if progress:
                progress(p, msg)
        def cancelled() -> bool:
            return bool(is_cancelled and is_cancelled())

        report(0.05, "Loading input volume")
        volume, in_meta = load_volume(input_path)
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume (z,y,x), got shape {volume.shape}")
        expected_shape = geometry.get("shape_zyx")
        if expected_shape and list(expected_shape) != list(volume.shape):
            raise ValueError(f"Input shape {list(volume.shape)} does not match geometry manifest {expected_shape}")
        if cancelled():
            raise RuntimeError("Job cancelled by user")

        report(0.3, "Applying threshold (test pipeline)")
        # Accept either lower/upper window or a single threshold (>= threshold).
        try:
            if "threshold" in parameters and "lower" not in parameters:
                lo = float(parameters.get("threshold", 0.0))
                hi = float(parameters.get("upper", float(np.max(volume))))
            else:
                lo = float(parameters.get("lower", 40))
                hi = float(parameters.get("upper", 400))
        except (TypeError, ValueError) as e:
            raise ValueError("Threshold parameters must be finite numbers") from e
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("Threshold parameters must be finite numbers")
        if lo > hi:
            raise ValueError("Threshold lower bound must not exceed the upper bound")
        mask = ((volume >= lo) & (volume <= hi)).astype(np.uint8)

        # Keep largest connected component if scipy available
        report(0.7, "Postprocessing")
        try:
            from scipy import ndimage as ndi  # type: ignore
            labeled, n = ndi.label(mask)
            if n > 0:
                sizes = ndi.sum(mask, labeled, index=range(1, n + 1))
                largest = int(np.argmax(sizes)) + 1
                mask = (labeled == largest).astype(np.uint8)
        except Exception:
            pass

        if cancelled():
            raise RuntimeError("Job cancelled by user")

        report(0.9, "Saving mask")
        final_mask_path = out_dir / f"{model_id}_mask.npz"
        meta = {
            "model_id": model_id,
            "bundle_id": None,
            "input_path": str(input_path),
            "shape_zyx": list(mask.shape),
            "geometry": geometry,
            "parameters": {"lower": lo, "upper": hi},
            "note": "Pipeline test only - not AI inference",
        }
        save_mask(final_mask_path, mask.astype(np.uint8), metadata=meta)
        meta_path = out_dir / f"{model_id}_mask_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return InferenceOutput(
            mask_path=str(final_mask_path),
            mask_meta_path=str(meta_path),
            labels={"1": "thresholded region (test)"},
            stats=self._mask_stats(mask),
        )

    def _run_supported_ct_bundle_cli(
        self,
        *,
        model_id: str,
        bundle_dir: Path,
        config_file: Path,
        input_path: Path,
        output_dir: Path,
        device: str,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        """Run a catalog CT bundle through its official initialized CLI workflow.

        Every invocation gets an empty output directory; only a NIfTI produced
        by this invocation is accepted. Bundle config transforms (including
        inverse spatial transforms) remain authoritative.
        """
        from ..models.supported_ct_bundles import SUPPORTED_CT_BUNDLES

        if model_id not in SUPPORTED_CT_BUNDLES:
            raise ValueError(f"No supported CT bundle adapter for {model_id}")
        config_text = config_file.read_text(encoding="utf-8")
        if "run:" not in config_text and '"run"' not in config_text:
            raise ValueError(f"Bundle config {config_file.name} has no official run workflow")
        if "initialize:" not in config_text and '"initialize"' not in config_text:
            raise ValueError(f"Bundle config {config_file.name} has no checkpoint initialization workflow")
        model_dir = bundle_dir / "models"
        checkpoint = "dynunet_FT.pt" if model_id == "pediatric_abdominal_ct_segmentation" else "model.pt"
        required = [checkpoint]
        if model_id in {"multi_organ_segmentation", "pancreas_ct_dints_segmentation"}:
            required.append("search_code_18590.pt")
        missing = [name for name in required if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Bundle {model_id} is missing checkpoint file(s): {missing}")

        output_dir.mkdir(parents=True, exist_ok=True)
        raw_output = Path(tempfile.mkdtemp(prefix=f"monai_{model_id}_", dir=str(output_dir)))
        meta_file = bundle_dir / "configs" / "metadata.json"
        logging_file = bundle_dir / "configs" / "logging.conf"
        command = [
            sys.executable, "-m", "monai.bundle", "run",
            "--config_file", str(config_file),
            "--bundle_root", str(bundle_dir),
        ]
        if meta_file.is_file():
            command.extend(["--meta_file", str(meta_file)])
        if logging_file.is_file():
            command.extend(["--logging_file", str(logging_file)])

        # These bundle datasets use either a path list or Decathlon-style
        # dictionaries; preserve each config's expected shape.
        decathlon_style = model_id in {
            "multi_organ_segmentation", "pancreas_ct_dints_segmentation",
            "pediatric_abdominal_ct_segmentation",
        }
        data = [{"image": str(input_path)}] if decathlon_style else [str(input_path)]
        command.extend([
            "--device", device,
            "--datalist", json.dumps(data),
            "--output_dir", str(raw_output),
            "--dataloader#num_workers", "0",
        ])
        if device.startswith("cuda"):
            command.extend(["--evaluator#amp", "true"])
        else:
            command.extend(["--evaluator#amp", "false", "--inferer#sw_batch_size", "1"])

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        if model_id == "pediatric_abdominal_ct_segmentation":
            # This bundle imports its bundled utility module from `scripts`.
            old_path = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(bundle_dir) + (os.pathsep + old_path if old_path else "")

        log_path = output_dir / f"{model_id}_monai_cli.log"
        if progress:
            progress(0.4, f"Running {model_id} official bundle workflow on {device}")
        code, tail = _run_cancellable_subprocess(
            command,
            log_path=log_path,
            timeout_s=60 * 60,
            is_cancelled=is_cancelled,
            progress=progress,
            cwd=bundle_dir if model_id == "pediatric_abdominal_ct_segmentation" else None,
            env=env,
        )
        if code != 0:
            detail = " | ".join(tail[-12:])[-2400:] or "(no CLI output)"
            raise RuntimeError(
                f"MONAI {model_id} workflow failed (exit {code}); see {log_path}: {detail}"
            )
        candidates = [
            p for p in raw_output.rglob("*")
            if p.is_file() and (p.name.lower().endswith(".nii.gz") or p.name.lower().endswith(".nii"))
        ]
        if len(candidates) != 1:
            listing = [str(p.relative_to(raw_output)) for p in candidates[:12]]
            raise RuntimeError(
                f"{model_id} workflow must produce exactly one NIfTI mask in its fresh output folder; "
                f"found {len(candidates)}: {listing}. See {log_path}"
            )
        return candidates[0]

    def run_bundle(
        self,
        *,
        model_id: str,
        bundle_id: str,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "cpu",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        parameters = parameters or {}
        from ..models.supported_ct_bundles import SUPPORTED_CT_BUNDLES
        supported_ct_bundle = model_id in SUPPORTED_CT_BUNDLES
        adapter = get_adapter(model_id)
        if adapter:
            parameters = adapter.prepare_parameters(parameters)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def report(p: float, msg: str) -> None:
            if progress:
                progress(p, msg)

        def cancelled() -> bool:
            return bool(is_cancelled and is_cancelled())

        report(0.05, "Validating input")
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input volume not found: {in_path}")

        volume, in_meta = load_volume(in_path)
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume (z,y,x), got shape {volume.shape}")
        input_shape = tuple(int(value) for value in volume.shape)

        expected_shape = geometry.get("shape_zyx")
        if expected_shape and list(expected_shape) != list(input_shape):
            raise ValueError(f"Input shape {list(input_shape)} does not match geometry manifest {expected_shape}")

        spleen_bundle = model_id == "spleen_ct_segmentation" and bundle_id == "spleen_ct_segmentation"
        if spleen_bundle or supported_ct_bundle:
            modality = str(geometry.get("modality") or in_meta.get("modality") or "").strip().upper()
            if modality != "CT":
                raise ValueError(f"The MONAI {model_id} bundle is CT-specific; received modality={modality or 'unknown'}.")
            # The CLI reloads the image from disk, so the in-memory array is only
            # needed until an NPY/NPZ input has been staged as NIfTI; it is
            # released below, before the child process starts.

        if cancelled():
            raise RuntimeError("Job cancelled by user")

        bundle_dir = self.models_dir / bundle_id
        if not bundle_dir.exists():
            raise FileNotFoundError(
                f"Model bundle '{bundle_id}' is not installed at {bundle_dir}. "
                f"Install the MONAI bundle into the models directory before inference."
            )

        # The spleen path executes through a MONAI child process. Do not import
        # PyTorch/MONAI into the long-lived service worker as well; on CPU this
        # can waste hundreds of MiB and starve the actual inference process.
        device = str(device or "auto").strip().lower()
        if spleen_bundle or supported_ct_bundle:
            cuda_available = _torch_cuda_available_in_subprocess()
            if device == "auto":
                device = "cuda:0" if cuda_available else "cpu"
            elif device.startswith("cuda") and not cuda_available:
                raise RuntimeError("CUDA was requested but the AI-service Python environment cannot access a CUDA GPU")
            if supported_ct_bundle and SUPPORTED_CT_BUNDLES[model_id]["requires_cuda"] and not device.startswith("cuda"):
                raise RuntimeError(f"{model_id} uses CUDA-bound DiNTS checkpoint/config code and currently requires a CUDA device")
            report(0.1, f"Using isolated MONAI CLI runtime on {device}")
        else:
            # Lazy imports retained for generic in-process bundle support.
            report(0.1, "Loading AI runtime")
            try:
                import torch  # type: ignore
            except Exception as e:
                raise RuntimeError(f"PyTorch is not installed in the AI service environment: {e}") from e

            try:
                import monai  # type: ignore  # noqa: F401
            except Exception as e:
                raise RuntimeError(f"MONAI is not installed in the AI service environment: {e}") from e

            if device == "auto":
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"

        report(0.2, f"Preparing bundle '{bundle_id}' on {device}")

        # Try MONAI bundle ConfigParser inference.
        config_candidates = [
            bundle_dir / "configs" / "inference.json",
            bundle_dir / "configs" / "inference.yaml",
            bundle_dir / "configs" / "inference.yml",
        ]
        config_file = next((p for p in config_candidates if p.exists()), None)
        if config_file is None:
            raise FileNotFoundError(
                f"No inference config found for bundle '{bundle_id}'. "
                f"Expected one of: " + ", ".join(str(p) for p in config_candidates)
            )

        if cancelled():
            raise RuntimeError("Job cancelled by user")

        bundle_input_path = in_path
        if spleen_bundle or supported_ct_bundle:
            # Both bundle paths hand the file to `monai.bundle`, whose
            # LoadImaged reads NIfTI/DICOM through ITK and cannot open the .npz
            # that MedView exports, so it must be staged as a real image first.
            if in_path.suffix.lower() in {".npz", ".npy"}:
                from ..imaging.volume_io import save_volume_nifti
                staged_dir = out_dir / "bundle_input"
                staged_dir.mkdir(parents=True, exist_ok=True)
                staged_path = staged_dir / "input_volume.nii.gz"
                input_grid = _merged_physical_geometry(in_meta, geometry)
                spacing_xyz = input_grid.get("spacing_xyz_mm", [1.0, 1.0, 1.0])
                spacing_zyx = list(reversed(spacing_xyz))
                result_path = save_volume_nifti(
                    staged_path,
                    np.asarray(volume, dtype=np.float32),
                    spacing_zyx_mm=spacing_zyx,
                    origin_xyz_mm=input_grid.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
                    direction=input_grid.get("direction"),
                )
                if Path(result_path).suffix.lower() != ".gz" or not str(result_path).lower().endswith(".nii.gz"):
                    raise RuntimeError(
                        f"The MONAI {model_id} bundle requires NIfTI input, but this volume could not be "
                        "converted from NPZ. Install SimpleITK in the AI-service environment."
                    )
                bundle_input_path = Path(result_path)
            del volume

        spleen_output_path = None
        supported_ct_output_path = None
        ran = False
        errors: list[str] = []
        if supported_ct_bundle:
            report(0.35, f"Running initialized MONAI {model_id} inference")
            supported_ct_output_path = self._run_supported_ct_bundle_cli(
                model_id=model_id,
                bundle_dir=bundle_dir,
                config_file=config_file,
                input_path=bundle_input_path,
                output_dir=out_dir,
                device=device,
                progress=progress,
                is_cancelled=is_cancelled,
            )
            ran = True
        elif spleen_bundle:
            report(0.35, "Running initialized MONAI spleen inference")
            spleen_output_path = self._run_spleen_bundle_cli(
                bundle_dir=bundle_dir,
                config_file=config_file,
                input_path=bundle_input_path,
                output_dir=out_dir,
                device=device,
                progress=progress,
                is_cancelled=is_cancelled,
            )
            ran = True
        else:
            try:
                from monai.bundle import ConfigParser  # type: ignore
            except Exception as e:
                raise RuntimeError(f"MONAI bundle API unavailable (ConfigParser import failed): {e}") from e

            parser = ConfigParser()
            parser.read_config(str(config_file))
            # Allow bundle-root-relative paths
            try:
                parser["bundle_root"] = str(bundle_dir)
            except Exception:
                pass

            # Common overrides (best-effort; bundle configs vary)
            overrides = {
                "device": device,
                "bundle_root": str(bundle_dir),
            }
            # Some bundles expect 'dataset_dir'/'datalist'/'output_dir' etc.
            for k in ["output_dir", "output_dirname", "save_dir"]:
                try:
                    parser[k] = str(out_dir)
                except Exception:
                    pass

            # Set image input in common locations.
            # (Complex expressions like "dataset#data" are handled by the direct
            # keys below rather than parsed overrides.)
            common_image_keys = ["image", "input", "input_path", "img"]
            for k in common_image_keys:
                try:
                    parser[k] = str(in_path)
                except Exception:
                    continue

            # If parser supports evaluating with overrides, do parse.
            report(0.35, "Running MONAI bundle inference")
            try:
                parser.parse()
            except Exception:
                # parse may fail before overrides are meaningful; continue with get/run attempts
                pass
            if cancelled():
                raise RuntimeError("Job cancelled by user")

            # Try to set evaluator/inferer inputs.
            # Many bundles expose 'evaluator' or 'inferer'. We attempt common patterns.
            ran = False
            errors: list[str] = []

            # Pattern A: evaluator with datalist
            try:
                if "datalist" in parser:
                    parser["datalist"] = [str(in_path)]
            except Exception:
                pass
            try:
                if "dataset_dir" in parser:
                    parser["dataset_dir"] = str(in_path.parent)
            except Exception:
                pass
            try:
                if "output_dir" in parser:
                    parser["output_dir"] = str(out_dir)
            except Exception:
                pass

            # Set datalist in common formats (bundle-specific)
            for dl in ([{"image": str(in_path)}], [str(in_path)]):
                try:
                    if "datalist" in parser:
                        parser["datalist"] = dl
                except Exception:
                    pass
            # Some bundles use 'image' / 'dataset_dir'
            try:
                if "dataset_dir" in parser:
                    parser["dataset_dir"] = str(in_path.parent)
            except Exception:
                pass

            for key in ["evaluator", "inferer", "trainer"]:
                if cancelled():
                    raise RuntimeError("Job cancelled by user")
                try:
                    if key not in parser:
                        continue
                    obj = parser.get_parsed_content(key, instantiate=True)
                    # evaluator/inferer may be runnable. These in-process MONAI
                    # calls are cooperative only at their entry/return boundaries.
                    if hasattr(obj, "run"):
                        report(0.45, f"Running bundle {key}")
                        obj.run()
                        if cancelled():
                            raise RuntimeError("Job cancelled by user")
                        # Accept only if output mask exists.
                        if self._find_output_mask(out_dir, in_path) or self._find_output_mask_anywhere(out_dir, in_path, bundle_dir):
                            ran = True
                            break
                        errors.append(f"{key}: ran but no output mask found")
                        continue
                    # Some configs expose a callable
                    if callable(obj):
                        report(0.45, f"Running bundle {key}")
                        obj()
                        if cancelled():
                            raise RuntimeError("Job cancelled by user")
                        if self._find_output_mask(out_dir, in_path) or self._find_output_mask_anywhere(out_dir, in_path, bundle_dir):
                            ran = True
                            break
                        errors.append(f"{key}: ran but no output mask found")
                        continue
                except Exception as e:
                    if cancelled() or "cancelled" in str(e).lower():
                        raise RuntimeError("Job cancelled by user") from e
                    errors.append(f"{key}: {e}")

        # Fallback: official MONAI bundle CLI (more robust for standard bundles)
        if not ran:
            report(0.45, f"Trying MONAI bundle CLI fallback for '{bundle_id}'")
            try:
                meta_file = bundle_dir / "configs" / "metadata.json"
                logging_file = bundle_dir / "configs" / "logging.conf"

                base = [sys.executable, "-m", "monai.bundle", "run"]
                # Try common workflow names used by MONAI bundles.
                workflow_names = ["evaluating", "evaluator", ""]
                common_args = ["--config_file", str(config_file), "--bundle_root", str(bundle_dir)]
                if meta_file.exists():
                    common_args += ["--meta_file", str(meta_file)]
                if logging_file.exists():
                    common_args += ["--logging_file", str(logging_file)]

                # Candidate override sets (bundle configs vary).
                # Also try "image" (common for single-image inference) and "dataset#data".
                override_sets = [
                    ["--device", str(device), "--datalist", json.dumps([{"image": str(in_path)}]), "--output_dir", str(out_dir)],
                    ["--device", str(device), "--dataset_dir", str(in_path.parent), "--output_dir", str(out_dir)],
                    ["--device", str(device), "--datalist", json.dumps([str(in_path)]), "--output_dir", str(out_dir)],
                    ["--device", str(device), "--image", str(in_path), "--output_dir", str(out_dir)],
                ]

                attempt = 0
                for wf in workflow_names:
                    for overrides in override_sets:
                        if cancelled():
                            raise RuntimeError("Job cancelled by user")
                        if ran:
                            break
                        attempt += 1
                        cmd = base + ([wf] if wf else []) + common_args + overrides
                        log_path = out_dir / f"monai_bundle_attempt_{attempt:02d}.log"
                        return_code, tail = _run_cancellable_subprocess(
                            cmd,
                            log_path=log_path,
                            timeout_s=60 * 30,
                            is_cancelled=is_cancelled,
                            progress=progress,
                        )
                        if return_code == 0:
                            # Only accept as success if an output mask actually exists.
                            found = self._find_output_mask(out_dir, in_path)
                            if found is not None:
                                ran = True
                                break
                            # Some bundles write output next to input or in bundle dir; check broadly.
                            found = self._find_output_mask_anywhere(out_dir, in_path, bundle_dir)
                            if found is not None:
                                ran = True
                                break
                            errors.append(f"monai.bundle.run{' '+wf if wf else ''}: rc=0 but no output mask found in {out_dir}")
                        else:
                            detail = " | ".join(tail)[-800:]
                            errors.append(f"monai.bundle.run{' '+wf if wf else ''}: rc={return_code} {detail}")
                    if ran:
                        break
            except Exception as e:
                if cancelled() or "cancelled" in str(e).lower():
                    raise RuntimeError("Job cancelled by user") from e
                errors.append(f"monai.bundle CLI fallback: {e}")

        if not ran:
            # Pattern B: try "handlers"/"postprocessing" workflows are bundle-specific.
            # Give a helpful error with collected info.
            detail = "; ".join(errors[-3:]) if errors else "no runnable evaluator/inferer found in bundle config"
            hint = ""
            if any("No module named 'fire'" in e for e in errors):
                hint = " Fix: pip install fire (required by MONAI bundle CLI). Also recommended: pip install nibabel scikit-image pytorch-ignite."
            raise RuntimeError(
                "MONAI bundle inference could not be executed automatically for this bundle/config. "
                f"Bundle: {bundle_id}, config: {config_file.name}. {detail}. "
                "You may need a bundle-specific adapter or to run the bundle with the official MONAI bundle command."
                + hint
            )

        if cancelled():
            raise RuntimeError("Job cancelled by user")

        report(0.85, "Collecting output mask")
        if spleen_bundle or supported_ct_bundle:
            # These official adapters accept only output from a fresh run folder.
            exact_path = spleen_output_path if spleen_bundle else supported_ct_output_path
            candidates = [exact_path] if exact_path is not None else []
        else:
            candidates = []
            candidates.extend(self._find_output_mask_candidates(out_dir, in_path))
            # Generic bundles may write to alternate locations; keep this only
            # for non-spleen adapters with no authoritative output naming rule.
            for alt in self._find_output_mask_candidates_anywhere(out_dir, in_path, bundle_dir):
                if str(alt) not in {str(c) for c in candidates}:
                    candidates.append(alt)
        if not candidates:
            # Diagnostic: list what was produced
            found_files = []
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    try:
                        found_files.append(str(p.relative_to(out_dir)))
                    except Exception:
                        found_files.append(str(p))
            listing = ", ".join(found_files[:20]) if found_files else "(no files)"
            raise RuntimeError(
                f"Inference completed but no output mask was found. "
                f"Searched in: {out_dir}. Files present: {listing}. "
                f"Check the bundle config/output naming; you may need a bundle-specific adapter."
            )

        mask = None
        mask_meta = None
        mask_path = None
        tried_errors = []
        for cand in candidates:
            try:
                cand_mask, cand_meta = load_volume(cand)
                cand_mask = self._normalize_mask(cand_mask)
                if spleen_bundle:
                    observed_labels = {int(value) for value in np.unique(cand_mask)}
                    if not observed_labels.issubset({0, 1}):
                        raise ValueError(
                            f"Official spleen output contains labels {sorted(observed_labels)}; "
                            "expected only 0=background and 1=spleen"
                        )
                if supported_ct_bundle:
                    observed_labels = {int(value) for value in np.unique(cand_mask)}
                    max_label = int(SUPPORTED_CT_BUNDLES[model_id]["max_label"])
                    if any(value < 0 or value > max_label for value in observed_labels):
                        raise ValueError(
                            f"{model_id} output label IDs {sorted(observed_labels)[:20]} exceed expected 0..{max_label}"
                        )
                mask = cand_mask
                mask_meta = cand_meta
                mask_path = cand
                break
            except Exception as e:
                tried_errors.append(f"{cand.name}: {e}")
                continue
        if mask is None or mask_path is None:
            detail = " | ".join(tried_errors[:5]) if tried_errors else "no usable mask candidate"
            raise RuntimeError(
                f"Inference produced files, but no valid segmentation mask could be selected. "
                f"Tried {len(candidates)} candidate(s): {detail}. "
                f"Check the bundle output naming/adapter. (engine={ENGINE_VERSION})"
            )

        original_mask_shape = list(mask.shape)
        source_mask_stats = self._mask_stats(mask)
        input_grid = _merged_physical_geometry(in_meta, geometry)
        if spleen_bundle:
            required_geometry = {"spacing_xyz_mm", "origin_xyz_mm", "direction"}
            output_grid = _normalise_physical_geometry(mask_meta)
            missing_output_geometry = sorted(required_geometry - set(output_grid))
            missing_input_geometry = sorted(required_geometry - set(input_grid))
            if missing_output_geometry or missing_input_geometry:
                raise ValueError(
                    "Cannot safely restore the MONAI spleen output without complete physical geometry. "
                    f"Missing output fields: {missing_output_geometry}; input fields: {missing_input_geometry}."
                )
        same_grid = _geometry_matches(input_shape, input_grid, tuple(mask.shape), mask_meta)
        resampled = False
        # Equal voxel dimensions do not imply equal physical grids. Resample
        # whenever known spacing/origin/direction differs, not only on shape mismatch.
        if not same_grid:
            shape_mismatch = tuple(mask.shape) != input_shape
            try:
                mask = _resample_mask_to_input_grid(
                    mask_path,
                    in_path,
                    input_shape,
                    geometry,
                    mask=mask,
                    mask_meta=mask_meta,
                    input_meta=in_meta,
                ).astype(np.int16, copy=False)
                resampled = True
            except Exception as resample_error:
                # A same-shaped but physically different result cannot be
                # corrected by an index-space resize. Fail closed rather than
                # silently returning a misregistered mask.
                if not shape_mismatch or spleen_bundle:
                    raise ValueError(
                        "MONAI output has a different physical grid from the input and could not be "
                        f"resampled safely: {resample_error}"
                    ) from resample_error
                # For size-only mismatches, retain the legacy nearest-neighbour
                # fallback (same-extent assumption) when physical resampling is
                # unavailable. The returned stats carry an explicit warning.
                try:
                    from scipy import ndimage as ndi  # type: ignore
                    zoom_factors = tuple(float(t) / float(s) for t, s in zip(input_shape, mask.shape, strict=False))
                    mask = ndi.zoom(mask, zoom_factors, order=0).astype(np.int16)
                    resampled = True
                except Exception:
                    try:
                        zz = np.linspace(0, original_mask_shape[0] - 1, input_shape[0]).round().astype(int)
                        yy = np.linspace(0, original_mask_shape[1] - 1, input_shape[1]).round().astype(int)
                        xx = np.linspace(0, original_mask_shape[2] - 1, input_shape[2]).round().astype(int)
                        mask = mask[np.ix_(zz, yy, xx)].astype(np.int16)
                        resampled = True
                    except Exception as fallback_error:
                        raise ValueError(
                            f"Output mask shape {original_mask_shape} does not match input shape {list(input_shape)} "
                            f"and resampling failed (physical={resample_error}, fallback={fallback_error}). "
                            "Geometry restoration/validation failed."
                        ) from fallback_error
            if list(mask.shape) != list(input_shape):
                raise ValueError(
                    f"Output mask shape {original_mask_shape} could not be resampled to input shape {list(input_shape)} "
                    f"(got {list(mask.shape)}). Geometry restoration/validation failed."
                )

        report(0.95, "Saving mask")
        final_mask_path = out_dir / f"{model_id}_mask.npz"
        meta = {
            "model_id": model_id,
            "bundle_id": bundle_id,
            "input_path": str(in_path),
            "source_mask_path": str(mask_path),
            "shape_zyx": list(mask.shape),
            "geometry": geometry,
            "input_meta": in_meta,
            "mask_meta": mask_meta,
            "source_mask_stats": source_mask_stats,
            "resampled_to_input_grid": resampled,
            "resampled_to_input_shape": list(input_shape),
            "original_mask_shape_zyx": original_mask_shape,
            "engine_version": ENGINE_VERSION,
            "validation_status": "adapter_available_unvalidated" if supported_ct_bundle else "supported",
            "human_review_required": bool(supported_ct_bundle),
        }
        save_mask(final_mask_path, mask.astype(np.uint8), metadata=meta)
        meta_path = out_dir / f"{model_id}_mask_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        labels = self._extract_labels(bundle_dir)
        if not labels and adapter is not None:
            labels = dict(adapter.label_map)
        stats = self._mask_stats(mask)
        warnings = []
        if supported_ct_bundle:
            warnings.append(
                "This MONAI bundle has a working MedView inference adapter but has not completed independent "
                "model/runtime validation; research use only and verify labels and alignment."
            )
        if spleen_bundle:
            stats["source_mask_path"] = str(mask_path)
            stats["source_mask_stats"] = source_mask_stats
        if resampled:
            stats["resampled_from_zyx"] = original_mask_shape
            stats["resampled_to_zyx"] = list(mask.shape)
            warnings.append("Output mask was resampled to the input grid; verify alignment visually.")
        if warnings:
            stats["warning"] = " ".join(warnings)

        return InferenceOutput(
            mask_path=str(final_mask_path),
            mask_meta_path=str(meta_path),
            labels=labels,
            stats=stats,
        )

    def run_totalsegmentator(
        self,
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
    ) -> InferenceOutput:
        """Run the optional TotalSegmentator CLI backend in a cancellable child process."""
        from .totalsegmentator_runner import run_totalsegmentator

        return run_totalsegmentator(
            self,
            model_id=model_id,
            task_name=task_name,
            modality=modality,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def run_nnunet_v2(
        self,
        *,
        model: Any,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "auto",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        """Run an installed nnU-Net v2 checkpoint in a cancellable child process."""
        from .nnunet_runner import run_nnunet_v2

        return run_nnunet_v2(
            self,
            model=model,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def run_swinunetr_v4(
        self,
        *,
        model: Any,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "auto",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        """Run the pinned SwinUNETR V4 liver/tumor checkpoint."""
        from .swinunetr_v4_runner import run_swinunetr_v4

        return run_swinunetr_v4(
            self,
            model=model,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def run_rsuper(
        self,
        *,
        model: Any,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "auto",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        from .rsuper_runner import run_rsuper

        return run_rsuper(
            self,
            model=model,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def run_vesselfm(
        self,
        *,
        model_id: str,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "auto",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        """Run original VesselFM as a one-class binary vessel segmentation."""
        from .vesselfm_runner import run_vesselfm

        return run_vesselfm(
            self,
            model_id=model_id,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def run_kipa22(
        self,
        *,
        model_id: str,
        input_path: str,
        output_dir: str,
        geometry: dict[str, Any],
        device: str = "auto",
        parameters: dict[str, Any] | None = None,
        progress: Callable[[float, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> InferenceOutput:
        """Run the pinned KiPA22 baseline as a multi-class renal segmentation."""
        from .kipa22_runner import run_kipa22

        return run_kipa22(
            self,
            model_id=model_id,
            input_path=input_path,
            output_dir=output_dir,
            geometry=geometry,
            device=device,
            parameters=parameters,
            progress=progress,
            is_cancelled=is_cancelled,
        )

    def _find_output_mask_candidates(self, out_dir: Path, input_path: Path) -> list[Path]:
        # Common MONAI output patterns
        candidates = []
        for ext in ("*.nii.gz", "*.nii", "*.npz", "*.nrrd"):
            candidates.extend(out_dir.rglob(ext))
        # Exclude the input file itself if it happens to be in out_dir.
        in_resolved = str(input_path.resolve()) if input_path.exists() else str(input_path)
        stem = input_path.name.replace(".nii.gz", "").replace(".nii", "").replace(".npz", "").lower()
        filtered = []
        for p in candidates:
            try:
                if str(p.resolve()) == in_resolved:
                    continue
            except Exception:
                pass
            name = p.name.lower()
            # Skip obvious non-mask files
            if name.endswith("_meta.json"):
                continue
            # Skip files that are clearly the exported input/copy.
            if name == input_path.name.lower():
                continue
            filtered.append(p)
        if not filtered:
            return []

        def score(p: Path) -> tuple[int, int, int]:
            name = p.name.lower()
            full = str(p).lower()
            s = 0
            # Strong mask/segmentation signals.
            if "seg" in name:
                s += 12
            if "mask" in name:
                s += 10
            if "pred" in name or "prob" in name:
                s += 8
            if "label" in name:
                s += 8
            # Bundle-specific/common names.
            if name.endswith("_seg.nii.gz") or name.endswith("_seg.nii"):
                s += 10
            # Input-stem match is useful, but only as a weak signal (bundles often name outputs after input).
            if stem and stem in name:
                s += 2
            # Penalize likely input/intermediate images.
            if "transforms" in full:
                s -= 6
            if "original" in name:
                s -= 4
            if name.startswith("input") or "_input" in name or name == "image.nii.gz" or name == "image.nii":
                s -= 10
            # Common non-mask output names.
            if "log" in name or "metric" in name:
                s -= 10
            # Prefer files under output/eval folders over random locations.
            if any(x in full for x in ("\\eval\\", "/eval/", "\\output\\", "/output/", "\\outputs\\", "/outputs/")):
                s += 2
            # Prefer smaller "mask-like" names over giant generic dumps by slight tiebreaker.
            return (s, -len(str(p)), -len(name))

        filtered.sort(key=score, reverse=True)
        return filtered

    def _find_output_mask(self, out_dir: Path, input_path: Path) -> Optional[Path]:
        candidates = self._find_output_mask_candidates(out_dir, input_path)
        return candidates[0] if candidates else None

    def _find_output_mask_candidates_anywhere(self, out_dir: Path, input_path: Path, bundle_dir: Path | None = None) -> list[Path]:
        # Some bundles write outputs to locations other than the requested out_dir.
        search_dirs = [out_dir]
        try:
            search_dirs.append(out_dir.parent)
        except Exception:
            pass
        try:
            search_dirs.append(input_path.parent)
        except Exception:
            pass
        if bundle_dir is not None:
            # last resort: eval output inside bundle dir (but avoid scanning huge trees aggressively)
            for name in ("eval", "evaluation", "output", "outputs"):
                p = Path(bundle_dir) / name
                if p.exists():
                    search_dirs.append(p)
        seen = set()
        results: list[Path] = []
        for raw_dir in search_dirs:
            try:
                d = Path(raw_dir)
                if not d.exists():
                    continue
                key = str(d.resolve())
                if key in seen:
                    continue
                seen.add(key)
                for cand in self._find_output_mask_candidates(d, input_path):
                    rp = str(cand.resolve()) if cand.exists() else str(cand)
                    if rp not in {str(x.resolve()) if x.exists() else str(x) for x in results}:
                        results.append(cand)
            except Exception:
                continue
        return results

    def _find_output_mask_anywhere(self, out_dir: Path, input_path: Path, bundle_dir: Path | None = None) -> Optional[Path]:
        cands = self._find_output_mask_candidates_anywhere(out_dir, input_path, bundle_dir)
        return cands[0] if cands else None

    def _normalize_mask(self, mask: np.ndarray) -> np.ndarray:
        arr = np.asarray(mask)
        # Accept a single batch. Multiple batches cannot be mapped to the one
        # volume this API submits.
        if arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected a single-volume MONAI output batch, got shape {arr.shape}")
            arr = arr[0]

        # Collapse singleton output channels before argmax. In particular,
        # argmax over a one-channel binary probability map is all zeros.
        if arr.ndim == 4:
            if arr.shape[0] == 1 and arr.shape[-1] == 1:
                arr = arr[..., 0]
            elif arr.shape[0] == 1:
                arr = arr[0]
            elif arr.shape[-1] == 1:
                arr = arr[..., 0]
            elif arr.shape[0] <= 8 and arr.shape[-1] > 8:
                arr = np.argmax(arr, axis=0)
            elif arr.shape[-1] <= 8 and arr.shape[0] > 8:
                arr = np.argmax(arr, axis=-1)
            else:
                raise ValueError(
                    f"Cannot identify the channel axis in 4D MONAI output {arr.shape}; "
                    "expected a singleton channel or a clearly separated class axis"
                )
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D mask after normalization, got {arr.shape}")
        if arr.size == 0 or arr.dtype.kind not in "biuf":
            raise ValueError(f"Output mask must be a non-empty real numeric array, got dtype={arr.dtype}")

        # Convert to a label mask without silently wrapping negative or
        # out-of-range labels when the final service format becomes uint8.
        if arr.dtype.kind == "f":
            if not np.isfinite(arr).all():
                raise ValueError("Output mask contains non-finite values")
            rounded = np.rint(arr)
            uniq = np.unique(arr)
            if np.allclose(arr, rounded, rtol=0.0, atol=1e-4):
                lo, hi = float(np.min(rounded)), float(np.max(rounded))
                if lo < 0 or hi > 255:
                    raise ValueError("Output label IDs are outside MedView's supported 0–255 range")
                if len(np.unique(rounded)) > 256:
                    raise ValueError("Output contains too many distinct values to be a label mask")
                arr = rounded.astype(np.int16)
            elif float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0:
                # Probability map -> binary mask (0.5 threshold).
                arr = (arr > 0.5).astype(np.uint8)
            else:
                raise ValueError(
                    f"Output looks like an intensity/probability image (not a segmentation label mask): "
                    f"dtype={arr.dtype}, range=[{float(arr.min()):.3f},{float(arr.max()):.3f}], unique_values={len(uniq)}. "
                    f"The wrong output file may have been selected."
                )
        else:
            lo, hi = int(np.min(arr)), int(np.max(arr))
            if lo < 0 or hi > 255:
                raise ValueError("Output label IDs are outside MedView's supported 0–255 range")
            arr = arr.astype(np.int16, copy=False)
            uniq = np.unique(arr)
            if len(uniq) > 256:
                raise ValueError(
                    f"Output looks like an intensity image (not a segmentation label mask): "
                    f"dtype={arr.dtype}, range=[{int(arr.min())},{int(arr.max())}], unique_values={len(uniq)}. "
                    f"The wrong output file may have been selected."
                )

        # Final sanity check: a segmentation mask should not cover "everything".
        total = arr.size
        nonzero = int(np.count_nonzero(arr))
        coverage = (nonzero / total) if total > 0 else 0.0
        if total > 0 and nonzero == total:
            raise ValueError(
                "Output mask covers 100% of voxels (no background). "
                "This usually means the wrong output file was selected or the mask is inverted."
            )
        if total > 0 and coverage > 0.60:
            raise ValueError(
                f"Output mask covers {coverage*100:.1f}% of voxels, which is implausible for organ segmentation. "
                "This usually means the wrong output file was selected (e.g. the input image instead of the segmentation), "
                "or the model produced an invalid/inverted mask."
            )
        return arr.astype(np.int16, copy=False)

    def _extract_labels(self, bundle_dir: Path) -> dict[str, str]:
        # Best-effort: read metadata.json
        for name in ["metadata.json", "configs/metadata.json"]:
            p = bundle_dir / name
            if p.exists():
                try:
                    meta = json.loads(p.read_text(encoding="utf-8"))
                    # common locations vary
                    labels = meta.get("network_data_format", {}).get("outputs", {}).get("pred", {}).get("channel_def")
                    if isinstance(labels, dict):
                        return {str(k): str(v) for k, v in labels.items()}
                except Exception:
                    pass
        return {}

    def _mask_stats(self, mask: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(mask)
        labels, counts = np.unique(arr, return_counts=True)
        total_labeled = int(sum(int(c) for l, c in zip(labels, counts, strict=False) if int(l) != 0))
        result: dict[str, Any] = {
            "shape_zyx": list(arr.shape),
            "labels": {str(int(l)): int(c) for l, c in zip(labels, counts, strict=False) if int(l) != 0},
            "total_labeled_voxels": total_labeled,
            "foreground_fraction": float(total_labeled / arr.size) if arr.size else 0.0,
        }
        if total_labeled:
            z = np.flatnonzero(np.any(arr != 0, axis=(1, 2)))
            y = np.flatnonzero(np.any(arr != 0, axis=(0, 2)))
            x = np.flatnonzero(np.any(arr != 0, axis=(0, 1)))
            result["bbox_min_zyx"] = [int(z[0]), int(y[0]), int(x[0])]
            result["bbox_max_zyx"] = [int(z[-1]), int(y[-1]), int(x[-1])]
        else:
            result["bbox_min_zyx"] = None
            result["bbox_max_zyx"] = None
        return result
