"""VesselFM download, license-gating and binary-mask pipeline tests."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.engine.inference_engine import InferenceEngine
from ai_service.models import vesselfm
from ai_service.models.model_registry import ModelRegistry
from ai_service.main import create_app


def _write_model_files(root: Path, *, missing: tuple[str, ...] = ()) -> None:
    root.mkdir(parents=True, exist_ok=True)
    contents = {
        vesselfm.CHECKPOINT_FILENAME: b"test weights",
        vesselfm.LICENSE_FILENAME: b"research-only terms",
        "README.md": b"VesselFM model card",
        "meta.yaml": b"# download tracking",
    }
    for name, content in contents.items():
        if name not in missing:
            (root / name).write_bytes(content)


def _write_install(root: Path) -> None:
    _write_model_files(root)
    (root / vesselfm.INSTALL_MANIFEST).write_text(
        json.dumps({"repo_id": vesselfm.HUB_REPO_ID, "revision": vesselfm.MODEL_REVISION}),
        encoding="utf-8",
    )


class _FakeHub(types.ModuleType):
    def __init__(self, writer=None):
        super().__init__("huggingface_hub")
        self.calls: list[dict] = []
        self.writer = writer

    def snapshot_download(self, *, repo_id, revision, allow_patterns, local_dir):
        self.calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": allow_patterns,
                "local_dir": local_dir,
            }
        )
        if self.writer:
            self.writer(Path(local_dir))
        return local_dir


def test_registry_exposes_original_vesselfm_as_a_binary_ct_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    registry.load()
    record = registry.get(vesselfm.MODEL_ID)

    assert record is not None
    assert record.backend == "vesselfm"
    assert record.modality == "CT"
    assert record.labels == {"1": "Vessel network"}
    assert record.input_requirements["medview_pipeline"] == "vesselfm_binary_vessels"
    assert "not VesselFM-CT" in record.description
    assert record.installed is False
    assert record.license_accepted is False


def test_install_downloads_pinned_checkpoint_and_license_atomically(tmp_path, monkeypatch):
    fake = _FakeHub(_write_model_files)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    models_dir = tmp_path / "models"

    installed = vesselfm.install(models_dir)

    assert installed == vesselfm.model_root(models_dir)
    assert vesselfm.is_installed(models_dir)
    assert fake.calls[0]["repo_id"] == vesselfm.HUB_REPO_ID
    assert fake.calls[0]["revision"] == vesselfm.MODEL_REVISION
    assert set(fake.calls[0]["allow_patterns"]) == set(vesselfm.REQUIRED_FILES)
    assert (installed / vesselfm.LICENSE_FILENAME).is_file()
    assert json.loads((installed / vesselfm.INSTALL_MANIFEST).read_text())["revision"] == vesselfm.MODEL_REVISION
    vesselfm.install(models_dir)
    assert len(fake.calls) == 1


def test_incomplete_download_is_cleaned_up(tmp_path, monkeypatch):
    fake = _FakeHub(lambda root: _write_model_files(root, missing=(vesselfm.LICENSE_FILENAME,)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    models_dir = tmp_path / "models"

    with pytest.raises(RuntimeError, match="incomplete"):
        vesselfm.install(models_dir)

    assert list(models_dir.iterdir()) == []
    assert not vesselfm.is_installed(models_dir)


def test_api_requires_vesselfm_license_acceptance_and_persists_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "service-data"))
    monkeypatch.delenv("MEDVIEW_AI_MODELS_DIR", raising=False)
    fake = _FakeHub(_write_model_files)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    client = TestClient(create_app())

    denied_install = client.post(f"/api/v1/models/{vesselfm.MODEL_ID}/install")
    denied_load = client.post(f"/api/v1/models/{vesselfm.MODEL_ID}/load", json={})
    denied_job = client.post(
        "/api/v1/jobs",
        json={
            "model_id": vesselfm.MODEL_ID,
            "input_path": "not-used.nii.gz",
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
    assert denied_install.status_code == 403
    assert denied_load.status_code == 403
    assert denied_job.status_code == 403
    assert fake.calls == []

    installed = client.post(
        f"/api/v1/models/{vesselfm.MODEL_ID}/install?license_accepted=true",
        json={},
    )
    assert installed.status_code == 200, installed.text
    assert installed.json()["installed"] is True
    assert installed.json()["license_accepted"] is True
    assert installed.json()["license_accepted_revision"] == vesselfm.MODEL_REVISION
    assert client.post(f"/api/v1/models/{vesselfm.MODEL_ID}/load", json={}).status_code == 200

    restarted_client = TestClient(create_app())
    persisted = restarted_client.get(f"/api/v1/models/{vesselfm.MODEL_ID}").json()
    assert persisted["installed"] is True
    assert persisted["license_accepted"] is True


def test_client_sends_license_acceptance_to_the_service(monkeypatch):
    from medview.ai.client import AIServiceClient

    client = AIServiceClient()
    requests = []

    def fake_request(method, path, payload=None, timeout=None):
        requests.append((method, path, payload, timeout))
        return {}

    monkeypatch.setattr(client, "_request", fake_request)
    client.install_model(vesselfm.MODEL_ID, license_accepted=True)

    assert requests == [
        ("POST", f"/models/{vesselfm.MODEL_ID}/install?license_accepted=true", {}, 600.0)
    ]


def test_inference_returns_binary_mask_with_original_physical_geometry(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from monai import inferers
    from ai_service.engine import vesselfm_runner

    models_dir = tmp_path / "models"
    _write_install(vesselfm.model_root(models_dir))
    source_array = np.arange(4 * 8 * 10, dtype=np.int16).reshape((4, 8, 10))
    source_image = sitk.GetImageFromArray(source_array)
    source_image.SetSpacing((1.0, 1.0, 2.0))
    source_image.SetOrigin((10.0, 20.0, 30.0))
    source_image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    input_path = tmp_path / "input.nii.gz"
    sitk.WriteImage(source_image, str(input_path))

    class PositiveModel(torch.nn.Module):
        def forward(self, image):
            return torch.ones_like(image)

    inferer_options = []

    class FakeInferer:
        def __init__(self, **kwargs):
            inferer_options.append(kwargs)

        def __call__(self, image, model):
            return model(image)

    monkeypatch.setattr(vesselfm_runner, "_load_model", lambda *_args: PositiveModel())
    monkeypatch.setattr(inferers, "SlidingWindowInfererAdapt", FakeInferer)

    result = InferenceEngine(models_dir).run_vesselfm(
        model_id=vesselfm.MODEL_ID,
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry={"shape_zyx": [4, 8, 10], "modality": "CT"},
        device="cpu",
        parameters={},
    )

    output_image = sitk.ReadImage(result.mask_path)
    output_mask = np.asarray(sitk.GetArrayFromImage(output_image))
    assert output_mask.shape == source_array.shape
    assert set(np.unique(output_mask)) == {1}
    assert output_image.GetSpacing() == source_image.GetSpacing()
    assert output_image.GetOrigin() == source_image.GetOrigin()
    assert output_image.GetDirection() == source_image.GetDirection()
    assert result.labels == {"1": "Vessel network"}
    assert inferer_options[0]["roi_size"] == (128, 128, 128)
    assert inferer_options[0]["sw_batch_size"] == 1
    assert inferer_options[0]["sw_device"] == torch.device("cpu")
    assert inferer_options[0]["device"] == torch.device("cpu")

    metadata = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert metadata["resampled_to_isotropic"] is True
    assert metadata["target_isotropic_spacing_xyz_mm"] == [1.0, 1.0, 1.0]
    assert metadata["resampled_to_input_grid"] is True
    assert metadata["parameters"]["threshold"] == 0.5


def test_inference_retries_on_cpu_after_cuda_out_of_memory(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from monai import inferers
    from ai_service.engine import vesselfm_runner

    models_dir = tmp_path / "models"
    _write_install(vesselfm.model_root(models_dir))
    source_image = sitk.GetImageFromArray(np.arange(2 * 4 * 6, dtype=np.int16).reshape((2, 4, 6)))
    input_path = tmp_path / "input.nii.gz"
    sitk.WriteImage(source_image, str(input_path))

    class PositiveModel(torch.nn.Module):
        def forward(self, image):
            return torch.ones_like(image)

    inferer_options = []

    class OOMOnceInferer:
        def __init__(self, **kwargs):
            inferer_options.append(kwargs)

        def __call__(self, image, model):
            if len(inferer_options) == 1:
                raise torch.cuda.OutOfMemoryError("synthetic CUDA OOM")
            return model(image)

    monkeypatch.setattr(vesselfm_runner, "_resolve_device", lambda *_args: torch.device("cuda:0"))
    monkeypatch.setattr(vesselfm_runner, "_load_model", lambda *_args: PositiveModel())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(inferers, "SlidingWindowInfererAdapt", OOMOnceInferer)
    progress = []

    result = InferenceEngine(models_dir).run_vesselfm(
        model_id=vesselfm.MODEL_ID,
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry={"shape_zyx": [2, 4, 6], "modality": "CT"},
        device="auto",
        parameters={},
        progress=lambda value, message: progress.append((value, message)),
    )

    assert len(inferer_options) == 2
    assert inferer_options[0]["sw_device"] == torch.device("cuda:0")
    assert inferer_options[1]["sw_device"] == torch.device("cpu")
    assert all(options["sw_batch_size"] == 1 for options in inferer_options)
    assert all(options["device"] == torch.device("cpu") for options in inferer_options)
    assert any("retrying VesselFM on CPU" in message for _, message in progress)
    metadata = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert metadata["parameters"]["device"] == "cpu"


def test_runner_rejects_unknown_parameters_and_non_ct_inputs(tmp_path):
    pytest.importorskip("SimpleITK")
    from ai_service.engine import vesselfm_runner

    models_dir = tmp_path / "models"
    _write_install(vesselfm.model_root(models_dir))
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.zeros((2, 3, 4), dtype=np.float32))
    engine = InferenceEngine(models_dir)

    with pytest.raises(ValueError, match="does not support inference parameters"):
        engine.run_vesselfm(
            model_id=vesselfm.MODEL_ID,
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry={"shape_zyx": [2, 3, 4], "modality": "CT"},
            parameters={"postprocess": True},
        )

    with pytest.raises(ValueError, match="CT model"):
        engine.run_vesselfm(
            model_id=vesselfm.MODEL_ID,
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry={"shape_zyx": [2, 3, 4], "modality": "MR"},
            parameters={},
        )
