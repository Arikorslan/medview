"""Tests for the pinned SwinUNETR V4 model installer and backend wiring."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.imaging.volume_io import load_volume
from ai_service.models import swinunetr_v4
from ai_service.models.model_registry import ModelRegistry


class _FakeHub(types.ModuleType):
    def __init__(self, checkpoint: bytes):
        super().__init__("huggingface_hub")
        self.checkpoint = checkpoint
        self.calls: list[dict] = []

    def snapshot_download(self, *, repo_id, revision, allow_patterns, local_dir):
        self.calls.append({
            "repo_id": repo_id,
            "revision": revision,
            "allow_patterns": allow_patterns,
        })
        root = Path(local_dir)
        (root / swinunetr_v4.CHECKPOINT_FILENAME).write_bytes(self.checkpoint)
        (root / "README.md").write_text("pinned model card", encoding="utf-8")


def _use_small_test_checkpoint(monkeypatch, checkpoint: bytes) -> None:
    monkeypatch.setattr(swinunetr_v4, "CHECKPOINT_SIZE", len(checkpoint))
    monkeypatch.setattr(
        swinunetr_v4,
        "CHECKPOINT_SHA256",
        hashlib.sha256(checkpoint).hexdigest(),
    )
    monkeypatch.setattr(
        swinunetr_v4,
        "_download_license",
        lambda path: path.write_text(
            "MIT License\n\nMEDICAL DISCLAIMER:\nResearch only.",
            encoding="utf-8",
        ),
    )


def test_install_downloads_pinned_weights_card_and_license(tmp_path, monkeypatch):
    checkpoint = b"synthetic checkpoint"
    _use_small_test_checkpoint(monkeypatch, checkpoint)
    fake_hub = _FakeHub(checkpoint)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    models_dir = tmp_path / "models"
    installed = swinunetr_v4.install(models_dir)

    assert installed == swinunetr_v4.model_root(models_dir)
    assert swinunetr_v4.is_installed(models_dir)
    assert (installed / swinunetr_v4.CHECKPOINT_FILENAME).read_bytes() == checkpoint
    assert (installed / swinunetr_v4.MODEL_CARD_FILENAME).read_text(encoding="utf-8") == "pinned model card"
    assert "MEDICAL DISCLAIMER:" in (installed / swinunetr_v4.LICENSE_FILENAME).read_text(encoding="utf-8")
    assert fake_hub.calls == [{
        "repo_id": swinunetr_v4.HUB_REPO_ID,
        "revision": swinunetr_v4.MODEL_REVISION,
        "allow_patterns": [swinunetr_v4.CHECKPOINT_FILENAME, "README.md"],
    }]
    manifest = json.loads((installed / swinunetr_v4.INSTALL_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["checkpoint_sha256"] == hashlib.sha256(checkpoint).hexdigest()
    assert sorted(path.name for path in models_dir.iterdir()) == [swinunetr_v4.MODEL_ID]
    assert swinunetr_v4.install(models_dir) == installed
    assert len(fake_hub.calls) == 1


def test_install_rejects_checkpoint_with_wrong_sha256_and_cleans_stage(tmp_path, monkeypatch):
    _use_small_test_checkpoint(monkeypatch, b"expected")
    fake_hub = _FakeHub(b"tampered")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    models_dir = tmp_path / "models"
    with pytest.raises(RuntimeError, match="SHA-256"):
        swinunetr_v4.install(models_dir)
    assert list(models_dir.iterdir()) == []


def test_registry_exposes_swinunetr_v4_as_separate_liver_tumor_model(tmp_path):
    registry = ModelRegistry(tmp_path)
    registry.load()
    model = registry.get(swinunetr_v4.MODEL_ID)

    assert model is not None
    assert model.backend == "swinunetr_v4"
    assert model.labels == {"1": "Liver", "2": "Liver tumor"}
    assert model.input_requirements["medview_pipeline"] == "swinunetr_v4_liver_tumor"
    assert model.input_requirements["medview_inference_ready"] is True
    assert not model.installed
    assert model.license_accepted is False
    assert registry.get("lits_liver_tumor_nnunet_v2") is not None


def test_api_requires_and_persists_swinunetr_research_acknowledgment(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "service-data"))
    monkeypatch.delenv("MEDVIEW_AI_MODELS_DIR", raising=False)
    install_calls = []

    def fake_install(models_dir):
        install_calls.append(models_dir)
        return Path(models_dir) / swinunetr_v4.MODEL_ID

    monkeypatch.setattr(swinunetr_v4, "install", fake_install)
    monkeypatch.setattr(swinunetr_v4, "is_installed", lambda _models_dir: True)
    client = TestClient(create_app())

    assert client.post(f"/api/v1/models/{swinunetr_v4.MODEL_ID}/install").status_code == 403
    assert client.post(f"/api/v1/models/{swinunetr_v4.MODEL_ID}/load").status_code == 403
    denied_job = client.post(
        "/api/v1/jobs",
        json={
            "model_id": swinunetr_v4.MODEL_ID,
            "input_path": "unused.nii.gz",
            "geometry": {
                "shape_zyx": [2, 3, 4],
                "spacing_zyx_mm": [1.0, 1.0, 1.0],
                "origin_xyz_mm": [0.0, 0.0, 0.0],
                "row_dir_xyz": [1.0, 0.0, 0.0],
                "col_dir_xyz": [0.0, 1.0, 0.0],
                "slice_dir_xyz": [0.0, 0.0, 1.0],
                "modality": "CT",
            },
        },
    )
    assert denied_job.status_code == 403
    assert install_calls == []

    installed = client.post(
        f"/api/v1/models/{swinunetr_v4.MODEL_ID}/install?license_accepted=true",
        json={},
    )
    assert installed.status_code == 200, installed.text
    assert installed.json()["installed"] is True
    assert installed.json()["license_accepted"] is True
    assert installed.json()["license_accepted_revision"] == swinunetr_v4.MODEL_REVISION
    assert len(install_calls) == 1
    assert client.post(f"/api/v1/models/{swinunetr_v4.MODEL_ID}/load").status_code == 200

    persisted = TestClient(create_app()).get(f"/api/v1/models/{swinunetr_v4.MODEL_ID}").json()
    assert persisted["license_accepted"] is True
    assert persisted["installed"] is True


def test_cpu_inference_restores_3d_labels_to_original_grid(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")

    from ai_service.engine.inference_engine import InferenceEngine
    from ai_service.engine import swinunetr_v4_runner

    source = np.full((4, 8, 10), 50, dtype=np.int16)
    image = sitk.GetImageFromArray(source)
    image.SetSpacing((1.0, 1.0, 1.5))
    image.SetOrigin((10.0, 20.0, 30.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    input_path = tmp_path / "input.nii.gz"
    sitk.WriteImage(image, str(input_path))

    class TumorOnlyModel(torch.nn.Module):
        def forward(self, tensor):
            logits = torch.zeros(
                (tensor.shape[0], 3, *tensor.shape[2:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            logits[:, 2] = 1
            return logits

    monkeypatch.setattr(swinunetr_v4, "is_installed", lambda _models: True)
    monkeypatch.setattr(swinunetr_v4, "license_is_accepted", lambda _model: True)
    monkeypatch.setattr(
        swinunetr_v4_runner,
        "_load_model",
        lambda *_args: TumorOnlyModel(),
    )

    record = SimpleNamespace(id=swinunetr_v4.MODEL_ID)
    result = InferenceEngine(tmp_path / "models").run_swinunetr_v4(
        model=record,
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry={"shape_zyx": [4, 8, 10], "modality": "CT"},
        device="cpu",
    )
    mask, metadata = load_volume(result.mask_path)

    assert mask.shape == source.shape
    assert set(np.unique(mask)) == {2}
    assert metadata["labels"] == {"1": "Liver", "2": "Liver tumor"}
    assert metadata["preprocessing"]["resize_or_pad"] is False
    assert result.labels == {"1": "Liver", "2": "Liver tumor"}
