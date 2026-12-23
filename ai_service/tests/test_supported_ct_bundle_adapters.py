"""Contract tests for supported, but independently unvalidated, MONAI CT adapters."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_service.engine import inference_engine as engine_module
from ai_service.engine.inference_engine import InferenceEngine
from ai_service.models.supported_ct_bundles import (
    SUPPORTED_CT_BUNDLES,
)


@pytest.mark.parametrize("model_id", list(SUPPORTED_CT_BUNDLES))
def test_supported_ct_bundle_uses_official_run_and_fresh_output(tmp_path, monkeypatch, model_id):
    bundle = tmp_path / "models" / model_id
    configs = bundle / "configs"
    configs.mkdir(parents=True)
    cfg_name = "inference.json" if model_id in {
        "swin_unetr_btcv_segmentation", "wholeBody_ct_segmentation"
    } else "inference.yaml"
    config = configs / cfg_name
    config.write_text('{"initialize": [], "run": []}' if cfg_name.endswith("json") else "initialize: []\nrun: []\n")
    weights = bundle / "models"
    weights.mkdir()
    checkpoint_name = "dynunet_FT.pt" if model_id == "pediatric_abdominal_ct_segmentation" else "model.pt"
    (weights / checkpoint_name).write_bytes(b"test-checkpoint")
    if model_id in {"multi_organ_segmentation", "pancreas_ct_dints_segmentation"}:
        (weights / "search_code_18590.pt").write_bytes(b"test-arch")
    inp = tmp_path / "ct volume.nii.gz"
    inp.write_bytes(b"placeholder")
    captured = {}

    def fake_run(command, *, log_path, timeout_s, is_cancelled=None, progress=None, cwd=None, env=None):
        captured.update(command=command, cwd=cwd, env=env, timeout_s=timeout_s)
        raw = Path(command[command.index("--output_dir") + 1])
        (raw / "prediction.nii.gz").write_bytes(b"fresh output")
        return 0, ["ok"]

    monkeypatch.setattr(engine_module, "_run_cancellable_subprocess", fake_run)
    result = InferenceEngine(tmp_path / "models")._run_supported_ct_bundle_cli(
        model_id=model_id, bundle_dir=bundle, config_file=config, input_path=inp,
        output_dir=tmp_path / "results", device="cuda:0",
    )
    cmd = captured["command"]
    assert cmd[:4] == [engine_module.sys.executable, "-m", "monai.bundle", "run"]
    assert cmd[cmd.index("--device") + 1] == "cuda:0"
    data = json.loads(cmd[cmd.index("--datalist") + 1])
    if model_id in {"multi_organ_segmentation", "pancreas_ct_dints_segmentation", "pediatric_abdominal_ct_segmentation"}:
        assert data == [{"image": str(inp)}]
    else:
        assert data == [str(inp)]
    assert cmd[cmd.index("--dataloader#num_workers") + 1] == "0"
    assert result.is_file() and result.parent.name.startswith(f"monai_{model_id}_")


