"""Inference engine.

Responsible for running model inference on an input volume.
This module keeps MONAI/PyTorch imports lazy so the service can start even when
those packages are not installed (it will report a clear error on inference).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
import json
import numpy as np

from ..imaging.volume_io import load_volume, save_mask
from ..models.adapters import SpleenCTAdapter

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


ENGINE_VERSION = "2026-12-14-mask-select-fix-v2"

class InferenceEngine:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)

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
        if "threshold" in parameters and "lower" not in parameters:
            lo = float(parameters.get("threshold", 0.0))
            hi = float(parameters.get("upper", float(np.max(volume))))
        else:
            lo = float(parameters.get("lower", 40))
            hi = float(parameters.get("upper", 400))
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

        expected_shape = geometry.get("shape_zyx")
        if expected_shape and list(expected_shape) != list(volume.shape):
            raise ValueError(f"Input shape {list(volume.shape)} does not match geometry manifest {expected_shape}")

        if cancelled():
            raise RuntimeError("Job cancelled by user")

        bundle_dir = self.models_dir / bundle_id
        if not bundle_dir.exists():
            raise FileNotFoundError(
                f"Model bundle '{bundle_id}' is not installed at {bundle_dir}. "
                f"Install the MONAI bundle into the models directory before inference."
            )

        # Lazy imports
        report(0.1, "Loading AI runtime")
        try:
            import torch  # type: ignore
        except Exception as e:
            raise RuntimeError(f"PyTorch is not installed in the AI service environment: {e}") from e

        try:
            import monai  # type: ignore  # noqa: F401
        except Exception as e:
            raise RuntimeError(f"MONAI is not installed in the AI service environment: {e}") from e

        # Resolve device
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
            try:
                if key not in parser:
                    continue
                obj = parser.get_parsed_content(key, instantiate=True)
                # evaluator/inferer may be runnable
                if hasattr(obj, "run"):
                    report(0.45, f"Running bundle {key}")
                    obj.run()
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
                    if self._find_output_mask(out_dir, in_path) or self._find_output_mask_anywhere(out_dir, in_path, bundle_dir):
                        ran = True
                        break
                    errors.append(f"{key}: ran but no output mask found")
                    continue
            except Exception as e:
                errors.append(f"{key}: {e}")

        # Fallback: official MONAI bundle CLI (more robust for standard bundles)
        if not ran:
            report(0.45, f"Trying MONAI bundle CLI fallback for '{bundle_id}'")
            try:
                import subprocess, sys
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

                for wf in workflow_names:
                    for overrides in override_sets:
                        if ran:
                            break
                        cmd = base + ([wf] if wf else []) + common_args + overrides
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60*30, check=False)
                        if proc.returncode == 0:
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
                            stderr = (proc.stderr or proc.stdout or "")[-800:]
                            errors.append(f"monai.bundle.run{' '+wf if wf else ''}: rc={proc.returncode} {stderr}")
                    if ran:
                        break
            except Exception as e:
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
        candidates = []
        candidates.extend(self._find_output_mask_candidates(out_dir, in_path))
        # Also look in common alternate locations.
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
        resampled = False
        # Ensure mask matches input geometry (shape). If not, resample back to input grid.
        if list(mask.shape) != list(volume.shape):
            resample_error = None
            # Prefer SimpleITK physical-space resampling when possible.
            try:
                import SimpleITK as sitk  # type: ignore
                # Read original output mask (has its own spacing/origin/direction if NIfTI)
                src = sitk.ReadImage(str(mask_path))
                # Build reference image matching the INPUT volume geometry.
                ref = sitk.Image(
                    [int(volume.shape[2]), int(volume.shape[1]), int(volume.shape[0])],
                    sitk.sitkUInt16,
                )
                # geometry manifest: spacing_zyx_mm, origin_xyz_mm, direction cosines
                sp_zyx = geometry.get("spacing_zyx_mm") or [1.0, 1.0, 1.0]
                org_xyz = geometry.get("origin_xyz_mm") or [0.0, 0.0, 0.0]
                ref.SetSpacing([float(sp_zyx[2]), float(sp_zyx[1]), float(sp_zyx[0])])
                ref.SetOrigin([float(org_xyz[0]), float(org_xyz[1]), float(org_xyz[2])])
                rd = geometry.get("row_dir_xyz") or [1.0, 0.0, 0.0]
                cd = geometry.get("col_dir_xyz") or [0.0, 1.0, 0.0]
                sd = geometry.get("slice_dir_xyz") or [0.0, 0.0, 1.0]
                # ITK direction matrix: columns = image-axis physical directions,
                # i.e. the transpose of the (row_dir, col_dir, slice_dir) triple.
                ref.SetDirection([
                    float(rd[0]), float(cd[0]), float(sd[0]),
                    float(rd[1]), float(cd[1]), float(sd[1]),
                    float(rd[2]), float(cd[2]), float(sd[2]),
                ])
                res = sitk.Resample(src, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
                mask = sitk.GetArrayFromImage(res).astype(np.int16)
                resampled = True
            except Exception as e:
                resample_error = e
                # Fallback: nearest-neighbor zoom (assumes same physical extent).
                try:
                    from scipy import ndimage as ndi  # type: ignore
                    zoom_factors = tuple(float(t) / float(s) for t, s in zip(volume.shape, mask.shape, strict=False))
                    mask = ndi.zoom(mask, zoom_factors, order=0).astype(np.int16)
                    resampled = True
                except Exception:
                    # Fallback: simple numpy index mapping
                    try:
                        zz = np.linspace(0, original_mask_shape[0] - 1, volume.shape[0]).round().astype(int)
                        yy = np.linspace(0, original_mask_shape[1] - 1, volume.shape[1]).round().astype(int)
                        xx = np.linspace(0, original_mask_shape[2] - 1, volume.shape[2]).round().astype(int)
                        mask = mask[np.ix_(zz, yy, xx)].astype(np.int16)
                        resampled = True
                    except Exception as e2:
                        raise ValueError(
                            f"Output mask shape {original_mask_shape} does not match input shape {list(volume.shape)} "
                            f"and resampling failed (sitk={resample_error}, fallback={e2}). Geometry restoration/validation failed."
                        ) from e2
            if list(mask.shape) != list(volume.shape):
                raise ValueError(
                    f"Output mask shape {original_mask_shape} could not be resampled to input shape {list(volume.shape)} "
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
            "resampled_to_input_shape": resampled,
            "original_mask_shape_zyx": original_mask_shape,
            "engine_version": ENGINE_VERSION,
        }
        save_mask(final_mask_path, mask.astype(np.uint8), metadata=meta)
        meta_path = out_dir / f"{model_id}_mask_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        labels = self._extract_labels(bundle_dir)
        stats = self._mask_stats(mask)
        if resampled:
            stats["resampled_from_zyx"] = original_mask_shape
            stats["resampled_to_zyx"] = list(mask.shape)
            stats["warning"] = "Output mask was resampled to match input shape; verify alignment visually."

        return InferenceOutput(
            mask_path=str(final_mask_path),
            mask_meta_path=str(meta_path),
            labels=labels,
            stats=stats,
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
        # squeeze channel dims
        if arr.ndim == 5:
            # N,C,Z,Y,X or N,Z,Y,X,C
            if arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 4:
                # C,Z,Y,X
                if arr.shape[0] <= 8 and arr.shape[-1] > 8:
                    arr = np.argmax(arr, axis=0)
                else:
                    arr = arr[0]
        if arr.ndim == 4:
            # C,Z,Y,X or Z,Y,X,C
            if arr.shape[0] <= 8 and arr.shape[-1] > 8:
                arr = np.argmax(arr, axis=0)
            elif arr.shape[-1] <= 8 and arr.shape[0] > 8:
                arr = np.argmax(arr, axis=-1)
            else:
                arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D mask after normalization, got {arr.shape}")

        # Convert to a label mask.
        if arr.dtype.kind == "f":
            uniq = np.unique(arr)
            if len(uniq) <= 64 and np.allclose(uniq, np.round(uniq)):
                # integer-like label map
                arr = np.round(arr).astype(np.int16)
            elif float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0:
                # probability map -> binary mask (caller/model should define threshold; 0.5 is common)
                arr = (arr > 0.5).astype(np.uint8)
            else:
                # Looks like an intensity image, not a mask.
                raise ValueError(
                    f"Output looks like an intensity/probability image (not a segmentation label mask): "
                    f"dtype={arr.dtype}, range=[{float(arr.min()):.3f},{float(arr.max()):.3f}], unique_values={len(uniq)}. "
                    f"The wrong output file may have been selected."
                )
        else:
            arr = arr.astype(np.int16)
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
        return arr.astype(np.int16)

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
        return {
            "shape_zyx": list(arr.shape),
            "labels": {str(int(l)): int(c) for l, c in zip(labels, counts, strict=False) if int(l) != 0},
            "total_labeled_voxels": int(sum(int(c) for l, c in zip(labels, counts, strict=False) if int(l) != 0)),
        }
