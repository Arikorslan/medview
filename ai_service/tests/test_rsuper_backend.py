"""Focused tests for R-Super installation, consent, and inference wiring."""
from __future__ import annotations

import io
import json
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.engine import rsuper_runner
from ai_service.models import rsuper
from ai_service.models.model_registry import ModelRegistry


class _FakeHub(types.ModuleType):
    def __init__(self):
        super().__init__("huggingface_hub")
        self.calls = []

    def snapshot_download(self, *, repo_id, revision, allow_patterns, local_dir):
        self.calls.append({
            "repo_id": repo_id,
            "revision": revision,
            "allow_patterns": allow_patterns,
        })
        checkpoint = Path(local_dir) / rsuper.CHECKPOINT_RELATIVE_PATH
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        labels = Path(local_dir) / rsuper.LABELS_RELATIVE_PATH
        labels.write_text("".join(f"- {name}\n" for name in rsuper.LABEL_NAMES), encoding="utf-8")


def _source_archive() -> bytes:
    buffer = io.BytesIO()
    prefix = f"R-Super-{rsuper.SOURCE_REVISION}/"
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(prefix + "LICENSE", "CC BY-NC-ND 4.0")
        archive.writestr(prefix + "rsuper_train/predict_abdomenatlas.py", "upstream source")
        archive.writestr(prefix + "rsuper_train/config/abdomenatlas/medformer_3d.yaml", "config")
    return buffer.getvalue()


def test_install_downloads_pinned_checkpoint_source_and_license(tmp_path, monkeypatch):
    fake_hub = _FakeHub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(rsuper.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(_source_archive()))

    models_dir = tmp_path / "models"
    installed = rsuper.install(models_dir)

    assert installed == rsuper.model_root(models_dir)
    assert rsuper.is_installed(models_dir)
    assert rsuper.read_labels(models_dir) == rsuper.LABELS
    assert fake_hub.calls == [{
        "repo_id": rsuper.HUB_REPO_ID,
        "revision": rsuper.MODEL_REVISION,
        "allow_patterns": ["checkpoint/fold_0_latest.pth", "checkpoint/label_names.yaml"],
    }]
    assert (installed / rsuper.LICENSE_FILENAME).read_text(encoding="utf-8") == "CC BY-NC-ND 4.0"
    assert json.loads((installed / rsuper.INSTALL_MANIFEST).read_text())["source_revision"] == rsuper.SOURCE_REVISION
    assert sorted(path.name for path in models_dir.iterdir()) == [rsuper.MODEL_ID]


def test_registry_exposes_rsuper_as_cuda_only_noncommercial_model(tmp_path):
    registry = ModelRegistry(tmp_path)
    registry.load()
    model = registry.get(rsuper.MODEL_ID)

    assert model is not None
    assert model.backend == "rsuper"
    assert model.supports_cpu is False
    assert model.input_requirements["medview_pipeline"] == "r_super_multiorgan_tumor"
    assert model.labels == rsuper.LABELS
    assert model.license_accepted is False


def test_rsuper_license_must_be_accepted_before_install_or_load(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(tmp_path / "models"))
    client = TestClient(create_app())

    assert client.post(f"/api/v1/models/{rsuper.MODEL_ID}/install").status_code == 403
    assert client.post(f"/api/v1/models/{rsuper.MODEL_ID}/load").status_code == 403


def test_runner_requires_cuda_and_combines_tumors_over_anatomy(tmp_path, monkeypatch):
    from ai_service.engine.inference_engine import InferenceEngine

    model = types.SimpleNamespace(id=rsuper.MODEL_ID)
    models_dir = tmp_path / "models"
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.zeros((3, 4, 5), dtype=np.float32))
    monkeypatch.setattr(rsuper, "is_installed", lambda _path: True)
    monkeypatch.setattr(rsuper, "license_is_accepted", lambda _model: True)
    monkeypatch.setattr(rsuper, "_parse_label_names", lambda _path: rsuper.LABEL_NAMES)
    monkeypatch.setattr(rsuper, "read_labels", lambda _path: dict(rsuper.LABELS))
    monkeypatch.setattr(
        "ai_service.engine.inference_engine._torch_cuda_available_in_subprocess",
        lambda: False,
    )
    with pytest.raises(RuntimeError, match="requires CUDA"):
        InferenceEngine(models_dir).run_rsuper(
            model=model,
            input_path=str(input_path),
            output_dir=str(tmp_path / "cpu-job"),
            geometry={"shape_zyx": [3, 4, 5], "modality": "CT"},
            device="cpu",
        )

    import ai_service.engine.inference_engine as inference_engine

    monkeypatch.setattr(inference_engine, "_torch_cuda_available_in_subprocess", lambda: True)
    monkeypatch.setattr(inference_engine, "_geometry_matches", lambda *_args: True)
    monkeypatch.setattr(
        inference_engine,
        "_merged_physical_geometry",
        lambda *_args: {
            "spacing_xyz_mm": [1.0, 1.0, 1.0],
            "origin_xyz_mm": [0.0, 0.0, 0.0],
            "direction": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
    )
    volume = np.zeros((3, 4, 5), dtype=np.float32)
    source_masks: dict[str, np.ndarray] = {}
    for label_name in rsuper.LABEL_NAMES:
        source_masks[label_name] = np.zeros(volume.shape, dtype=np.uint8)
    source_masks["bladder"][0, 0, 0] = 1
    source_masks["bladder_lesion"][0, 0, 0] = 1
    source_masks["esophagus_lesion"][0, 0, 0] = 1

    def load_fake(path):
        name = Path(path).name
        if name == input_path.name:
            return volume, {"spacing_zyx_mm": [1.0, 1.0, 1.0]}
        label_name = name.removesuffix(".nii.gz")
        return source_masks[label_name], {"spacing_zyx_mm": [1.0, 1.0, 1.0]}

    monkeypatch.setattr(rsuper_runner, "load_volume", load_fake)

    def save_fake_nifti(path, *_args, **_kwargs):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"nifti")
        return str(path)

    monkeypatch.setattr(rsuper_runner, "save_volume_nifti", save_fake_nifti)
    saved = {}

    def save_fake(path, mask, metadata=None):
        saved["mask"] = mask.copy()
        Path(path).write_bytes(b"mask")

    monkeypatch.setattr(rsuper_runner, "save_mask", save_fake)

    def run_fake(command, **kwargs):
        image_dir = Path(command[command.index("--img_path") + 1])
        assert [path.name for path in image_dir.iterdir()] == ["case.nii.gz"]
        output_root = Path(command[command.index("--save_path") + 1])
        predictions = output_root / "abdomenatlas" / "checkpoint" / "case" / "predictions"
        predictions.mkdir(parents=True)
        for label_name in rsuper.LABEL_NAMES:
            (predictions / f"{label_name}.nii.gz").write_bytes(b"mask")
        return 0, []

    monkeypatch.setattr(inference_engine, "_run_cancellable_subprocess", run_fake)
    result = InferenceEngine(models_dir).run_rsuper(
        model=model,
        input_path=str(input_path),
        output_dir=str(tmp_path / "gpu-job"),
        geometry={"shape_zyx": [3, 4, 5], "modality": "CT"},
        device="cuda:0",
    )
    assert result.labels == rsuper.LABELS
    assert saved["mask"][0, 0, 0] == 6
    assert result.stats["overlapping_class_voxels"] >= 2
