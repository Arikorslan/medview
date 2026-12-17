from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ai_service.engine.inference_engine import InferenceEngine
from ai_service.models.model_registry import ModelRegistry
from medview.ai.volume_export import itk_direction_cosines


def _geometry(modality: str = "CT") -> dict:
    return {
        "space": "LPS",
        "shape_zyx": [4, 8, 10],
        "spacing_zyx_mm": [2.0, 1.0, 1.0],
        "origin_xyz_mm": [10.0, 20.0, 30.0],
        "row_dir_xyz": [1.0, 0.0, 0.0],
        "col_dir_xyz": [0.0, 1.0, 0.0],
        "slice_dir_xyz": [0.0, 0.0, 1.0],
        "modality": modality,
    }


def _write_input_nifti(path: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    from ai_service.imaging.volume_io import save_volume_nifti

    volume = np.zeros((4, 8, 10), dtype=np.float32)
    volume[1:3, 2:6, 3:7] = 100.0
    geometry = _geometry()
    save_volume_nifti(
        path,
        volume,
        spacing_zyx_mm=geometry["spacing_zyx_mm"],
        origin_xyz_mm=geometry["origin_xyz_mm"],
        direction=itk_direction_cosines(
            geometry["row_dir_xyz"], geometry["col_dir_xyz"], geometry["slice_dir_xyz"]
        ),
    )
    assert tuple(sitk.ReadImage(str(path)).GetSize()) == (10, 8, 4)


def _write_fake_cli(path: Path, *, sleep_seconds: float = 0.0) -> None:
    script = f"""import argparse
import time
import numpy as np
import SimpleITK as sitk
p = argparse.ArgumentParser()
p.add_argument('-i', required=True)
p.add_argument('-o', required=True)
p.add_argument('--task', required=True)
p.add_argument('--device', required=True)
p.add_argument('--ml', action='store_true')
p.add_argument('--nr_thr_saving', type=int, default=1)
p.add_argument('--fast', action='store_true')
p.add_argument('--roi_subset', nargs='*')
a = p.parse_args()
assert a.ml, 'MedView requires one multilabel output file'
assert a.o.endswith('segmentations.nii.gz'), 'TotalSegmentator --ml output must be the requested NIfTI file'
time.sleep({sleep_seconds!r})
img = sitk.ReadImage(a.i)
arr = sitk.GetArrayFromImage(img)
mask = np.zeros(arr.shape, dtype=np.uint8)
mask[1:3, 2:5, 3:6] = 1
out = sitk.GetImageFromArray(mask)
out.CopyInformation(img)
sitk.WriteImage(out, a.o)
print('fake TotalSegmentator task=' + a.task + ' device=' + a.device)
"""
    path.write_text(script, encoding="utf-8")


def test_registry_exposes_ct_and_mr_tasks_with_separate_backend(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("ai_service.models.model_registry._totalsegmentator_installed", lambda: False)
    registry = ModelRegistry(tmp_path / "models")
    registry.load()

    ct = registry.get("totalsegmentator_total")
    mr = registry.get("totalsegmentator_total_mr")
    assert ct is not None and mr is not None
    assert ct.backend == mr.backend == "totalsegmentator"
    assert (ct.task_id, ct.modality, ct.installed) == ("total", "CT", False)
    assert (mr.task_id, mr.modality, mr.installed) == ("total_mr", "MR", False)
    assert registry.get("pipeline_test_threshold").backend == "threshold"
    assert registry.get("spleen_ct_segmentation").backend == "monai_bundle"


def test_totalsegmentator_runner_fake_cli_roundtrip_and_privacy(tmp_path: Path, monkeypatch):
    pytest.importorskip("SimpleITK")
    import ai_service.engine.totalsegmentator_runner as runner

    input_path = tmp_path / "input.nii.gz"
    _write_input_nifti(input_path)
    fake_cli = tmp_path / "fake_totalsegmentator.py"
    _write_fake_cli(fake_cli)
    monkeypatch.setattr(runner, "_command_prefix", lambda: [sys.executable, str(fake_cli)])
    monkeypatch.setattr(runner, "task_labels", lambda _task: {"1": "spleen"})

    models_dir = tmp_path / "models"
    engine = InferenceEngine(models_dir)
    progress_updates = []
    result = engine.run_totalsegmentator(
        model_id="totalsegmentator_total",
        task_name="total",
        modality="CT",
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry=_geometry(),
        device="cpu",
        parameters={"fast": True},
        progress=lambda value, message: progress_updates.append((value, message)),
        is_cancelled=lambda: False,
    )

    assert Path(result.mask_path).exists()
    with np.load(result.mask_path, allow_pickle=False) as data:
        mask = np.asarray(data["volume"])
    assert mask.shape == (4, 8, 10)
    assert set(np.unique(mask)) == {0, 1}
    assert result.labels == {"1": "spleen"}
    assert result.stats["task_id"] == "total"
    assert any("TotalSegmentator" in message for _, message in progress_updates)

    meta = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert meta["backend"] == "totalsegmentator"
    assert meta["task_id"] == "total"
    assert meta["parameters"]["fast"] is True
    assert meta["resampled_to_input_grid"] is False
    runtime_config = models_dir / "_totalsegmentator" / "config.json"
    config = json.loads(runtime_config.read_text(encoding="utf-8"))
    assert config["send_usage_stats"] is False
    assert meta["usage_statistics_enabled"] is False


def test_totalsegmentator_thread_count_must_be_integral():
    from ai_service.engine.totalsegmentator_runner import _validate_parameters

    labels = {"1": "spleen"}
    for invalid in (1.5, float("nan"), float("inf"), True, "2.5"):
        with pytest.raises(ValueError, match="nr_thr_saving"):
            _validate_parameters({"nr_thr_saving": invalid}, labels)
    assert _validate_parameters({"nr_thr_saving": 4}, labels)[2] == 4


def test_totalsegmentator_rejects_wrong_modality_and_unknown_parameters(tmp_path: Path, monkeypatch):
    pytest.importorskip("SimpleITK")
    import ai_service.engine.totalsegmentator_runner as runner

    input_path = tmp_path / "input.nii.gz"
    _write_input_nifti(input_path)
    fake_cli = tmp_path / "fake_totalsegmentator.py"
    _write_fake_cli(fake_cli)
    monkeypatch.setattr(runner, "_command_prefix", lambda: [sys.executable, str(fake_cli)])
    monkeypatch.setattr(runner, "task_labels", lambda _task: {"1": "spleen"})
    engine = InferenceEngine(tmp_path / "models")

    with pytest.raises(ValueError, match="input modality"):
        engine.run_totalsegmentator(
            model_id="totalsegmentator_total",
            task_name="total",
            modality="CT",
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry=_geometry(modality="MR"),
            device="cpu",
            parameters={},
        )

    with pytest.raises(ValueError, match="Unsupported TotalSegmentator parameter"):
        engine.run_totalsegmentator(
            model_id="totalsegmentator_total",
            task_name="total",
            modality="CT",
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry=_geometry(),
            device="cpu",
            parameters={"shell": True},
        )


def test_totalsegmentator_job_cancellation_terminates_fake_cli(tmp_path: Path, monkeypatch):
    pytest.importorskip("SimpleITK")
    import ai_service.engine.totalsegmentator_runner as runner

    input_path = tmp_path / "input.nii.gz"
    _write_input_nifti(input_path)
    fake_cli = tmp_path / "fake_slow_totalsegmentator.py"
    _write_fake_cli(fake_cli, sleep_seconds=30)
    monkeypatch.setattr(runner, "_command_prefix", lambda: [sys.executable, str(fake_cli)])
    monkeypatch.setattr(runner, "task_labels", lambda _task: {"1": "spleen"})
    engine = InferenceEngine(tmp_path / "models")
    started = time.monotonic()

    with pytest.raises(RuntimeError, match="cancelled"):
        engine.run_totalsegmentator(
            model_id="totalsegmentator_total",
            task_name="total",
            modality="CT",
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry=_geometry(),
            device="cpu",
            parameters={},
            is_cancelled=lambda: time.monotonic() - started > 0.8,
        )
    assert time.monotonic() - started < 8
