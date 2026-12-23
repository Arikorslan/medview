from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ai_service.engine.inference_engine import InferenceEngine
from ai_service.tests.test_totalsegmentator import _geometry, _write_input_nifti


def test_known_windows_missing_part_error_retries_with_fast_and_records_resolution(tmp_path, monkeypatch):
    pytest.importorskip("SimpleITK")
    import ai_service.engine.totalsegmentator_runner as runner

    input_path = tmp_path / "input.nii.gz"
    _write_input_nifti(input_path)
    fake_cli = tmp_path / "fallback_cli.py"
    fake_cli.write_text('''import argparse, sys\nimport numpy as np\nimport SimpleITK as sitk\np=argparse.ArgumentParser()\np.add_argument("-i", required=True)\np.add_argument("-o", required=True)\np.add_argument("--task", required=True)\np.add_argument("--device", required=True)\np.add_argument("--ml", action="store_true")\np.add_argument("--nr_thr_saving", default="1")\np.add_argument("--fast", action="store_true")\na=p.parse_args()\nif not a.fast:\n print("FileNotFoundError: nnunet_tmp_test\\\\s01.nii.gz -> nnunet_tmp_test\\\\parts\\\\s01_291.nii.gz")\n sys.exit(1)\nimg=sitk.ReadImage(a.i); arr=sitk.GetArrayFromImage(img)\nmask=np.zeros(arr.shape,dtype=np.uint8); mask[1:3,2:5,3:6]=1\nout=sitk.GetImageFromArray(mask); out.CopyInformation(img); sitk.WriteImage(out,a.o)\nprint("fast retry succeeded")\n''', encoding="utf-8")
    monkeypatch.setattr(runner, "_command_prefix", lambda: [sys.executable, str(fake_cli)])
    monkeypatch.setattr(runner, "task_labels", lambda _task: {"1": "spleen"})
    monkeypatch.setattr(
        runner, "_is_windows_missing_part_error",
        lambda return_code, lines: return_code != 0 and any("FileNotFoundError" in str(line) for line in lines),
    )
    updates = []
    engine = InferenceEngine(tmp_path / "models")

    result = engine.run_totalsegmentator(
        model_id="totalsegmentator_total", task_name="total", modality="CT",
        input_path=str(input_path), output_dir=str(tmp_path / "results"),
        geometry=_geometry(), device="cpu", parameters={"fast": False},
        progress=lambda value, message: updates.append((value, message)),
        is_cancelled=lambda: False,
    )

    meta = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert meta["parameters"]["fast"] is True
    assert "Windows nnU-Net temporary-part" in meta["windows_fast_fallback_reason"]
    assert "--fast 3 mm model" in result.stats["warning"]
    assert any("Fast-mode retry succeeded" in message for _, message in updates)
    assert Path(result.mask_path).exists()
