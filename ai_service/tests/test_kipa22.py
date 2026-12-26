"""KiPA22 installation, license gating and multi-class pipeline tests."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.engine.inference_engine import InferenceEngine
from ai_service.imaging.volume_io import load_volume, save_volume_npz
from ai_service.models import kipa22
from ai_service.models.model_registry import ModelRegistry
from ai_service.main import create_app


def _write_install(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for filename in kipa22.ARTIFACTS:
        (root / filename).write_bytes(b"fixture")
    (root / kipa22.NOTICE_FILENAME).write_text("fixture notice", encoding="utf-8")
    (root / kipa22.INSTALL_MANIFEST).write_text(
        json.dumps(
            {
                "repo_id": kipa22.HUB_REPO_ID,
                "revision": kipa22.MODEL_REVISION,
                "artifact_shas": {name: values[2] for name, values in kipa22.ARTIFACTS.items()},
            }
        ),
        encoding="utf-8",
    )


class _FakeResponse:
    def __init__(self, content: bytes):
        self.content = content
        self.read_count = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _size: int) -> bytes:
        if self.read_count:
            return b""
        self.read_count += 1
        return self.content


def test_registry_exposes_kipa22_multiclass_renal_structures(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    registry.load()
    record = registry.get(kipa22.MODEL_ID)

    assert record is not None
    assert record.backend == "kipa22"
    assert record.modality == "CT"
    assert record.labels == kipa22.LABELS
    assert record.input_requirements["medview_pipeline"] == "kipa22_multiclass_renal_structures"
    assert record.input_requirements["medview_inference_status"] == "adapter_available_unvalidated"
    assert record.installed is False
    assert record.license_accepted is False


def test_install_downloads_pinned_artifacts_and_cleans_failed_staging(tmp_path, monkeypatch):
    fake_files = {
        kipa22.MODEL_CODE_FILENAME: b"code",
        kipa22.CHECKPOINT_FILENAME: b"model",
    }

    def git_blob_sha(content: bytes) -> str:
        return hashlib.sha1(f"blob {len(content)}\0".encode("ascii") + content).hexdigest()

    test_artifacts = {
        kipa22.MODEL_CODE_FILENAME: (
            "BASELINES/models/model.py",
            len(fake_files[kipa22.MODEL_CODE_FILENAME]),
            git_blob_sha(fake_files[kipa22.MODEL_CODE_FILENAME]),
        ),
        kipa22.CHECKPOINT_FILENAME: (
            "BASELINES/weights/weights.pth",
            len(fake_files[kipa22.CHECKPOINT_FILENAME]),
            git_blob_sha(fake_files[kipa22.CHECKPOINT_FILENAME]),
        ),
    }
    monkeypatch.setattr(kipa22, "ARTIFACTS", test_artifacts)
    calls = []

    def fake_urlopen(url, timeout):
        assert timeout == 120
        filename = kipa22.MODEL_CODE_FILENAME if url.endswith("/model.py") else kipa22.CHECKPOINT_FILENAME
        calls.append(url)
        return _FakeResponse(fake_files[filename])

    monkeypatch.setattr(kipa22, "urlopen", fake_urlopen)
    models_dir = tmp_path / "models"

    installed = kipa22.install(models_dir)
    assert installed == kipa22.model_root(models_dir)
    assert kipa22.is_installed(models_dir)
    assert len(calls) == 2
    assert kipa22.verify_artifact(installed / kipa22.MODEL_CODE_FILENAME, kipa22.MODEL_CODE_FILENAME)

    monkeypatch.setattr(kipa22, "urlopen", lambda *_args, **_kwargs: _FakeResponse(b"bad"))
    with pytest.raises(RuntimeError, match="integrity verification"):
        kipa22.install(tmp_path / "failed-models")
    assert list((tmp_path / "failed-models").iterdir()) == []
    assert not kipa22.is_installed(tmp_path / "failed-models")


def test_api_requires_and_persists_kipa22_use_acknowledgment(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "service-data"))
    monkeypatch.delenv("MEDVIEW_AI_MODELS_DIR", raising=False)
    calls = []

    def fake_install(models_dir):
        calls.append(models_dir)
        root = kipa22.model_root(models_dir)
        _write_install(root)
        return root

    monkeypatch.setattr(kipa22, "install", fake_install)
    client = TestClient(create_app())

    denied_install = client.post(f"/api/v1/models/{kipa22.MODEL_ID}/install")
    denied_load = client.post(f"/api/v1/models/{kipa22.MODEL_ID}/load", json={})
    denied_job = client.post(
        "/api/v1/jobs",
        json={
            "model_id": kipa22.MODEL_ID,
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
    assert denied_install.status_code == 403
    assert denied_load.status_code == 403
    assert denied_job.status_code == 403
    assert calls == []

    installed = client.post(
        f"/api/v1/models/{kipa22.MODEL_ID}/install?license_accepted=true",
        json={},
    )
    assert installed.status_code == 200, installed.text
    assert installed.json()["installed"] is True
    assert installed.json()["license_accepted"] is True
    assert installed.json()["license_accepted_revision"] == kipa22.MODEL_REVISION
    assert client.post(f"/api/v1/models/{kipa22.MODEL_ID}/load", json={}).status_code == 200

    restarted_client = TestClient(create_app())
    persisted = restarted_client.get(f"/api/v1/models/{kipa22.MODEL_ID}").json()
    assert persisted["installed"] is True
    assert persisted["license_accepted"] is True


@pytest.mark.parametrize(
    ("device", "expected_precision", "simulate_oom"),
    [
        ("cpu", "float32", False),
        ("cuda:0", "cuda_mixed_float16", False),
        ("cuda:0", "float32", True),
    ],
)
def test_pipeline_runs_full_volume_and_returns_labels_on_input_grid(
    tmp_path, monkeypatch, device, expected_precision, simulate_oom
):
    from ai_service.engine import kipa22_runner

    models_dir = tmp_path / "models"
    _write_install(kipa22.model_root(models_dir))
    monkeypatch.setattr(kipa22, "verify_artifact", lambda *_args: True)
    source_array = np.full((2, 4, 6), 1024, dtype=np.int16)
    input_path = tmp_path / "input.npz"
    save_volume_npz(
        input_path,
        source_array,
        {
            "spacing_xyz_mm": [0.8, 0.9, 1.2],
            "origin_xyz_mm": [10.0, 20.0, 30.0],
            "direction": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
    )

    class FakeTensor:
        def __init__(self, data):
            self.data = np.asarray(data)

        @property
        def shape(self):
            return self.data.shape

        @property
        def ndim(self):
            return self.data.ndim

        def unsqueeze(self, axis):
            return FakeTensor(np.expand_dims(self.data, axis))

        def to(self, device=None, dtype=None):
            if dtype is None and isinstance(device, type):
                dtype = device
            return self if dtype is None else FakeTensor(self.data.astype(dtype))

        def cpu(self):
            return self

        def numpy(self):
            return self.data

        def all(self):
            return self.data.all()

        def __getitem__(self, index):
            return FakeTensor(self.data[index])

    class FakeDevice:
        def __init__(self, value):
            self.type, _, index = value.partition(":")
            self.index = int(index) if index else None

        def __str__(self):
            return "cpu" if self.index is None else f"{self.type}:{self.index}"

        def __eq__(self, other):
            return isinstance(other, FakeDevice) and (self.type, self.index) == (other.type, other.index)

    autocast_calls = []

    def fake_autocast(device_type, dtype):
        autocast_calls.append((device_type, dtype))
        return nullcontext()

    torch_module = types.ModuleType("torch")
    setattr(torch_module, "Tensor", FakeTensor)
    setattr(torch_module, "float32", np.float32)
    setattr(torch_module, "float16", np.float16)
    setattr(torch_module, "uint8", np.uint8)
    setattr(torch_module, "device", FakeDevice)
    setattr(torch_module, "cuda", types.SimpleNamespace(
        is_available=lambda: device != "cpu",
        device_count=lambda: 1 if device != "cpu" else 0,
        empty_cache=lambda: None,
        OutOfMemoryError=RuntimeError,
    ))
    setattr(torch_module, "autocast", fake_autocast)
    setattr(torch_module, "inference_mode", nullcontext)
    setattr(torch_module, "as_tensor", lambda data, dtype: FakeTensor(np.asarray(data, dtype=dtype)))
    setattr(torch_module, "argmax", lambda data, dim: FakeTensor(np.argmax(data.data, axis=dim)))
    setattr(torch_module, "isfinite", lambda data: FakeTensor(np.isfinite(data.data)))
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    observed_devices = []

    class ArteryModel:
        def __init__(self, model_device):
            self.device = model_device

        def __call__(self, image):
            observed_devices.append(self.device.type)
            if simulate_oom and self.device.type == "cuda":
                raise RuntimeError("synthetic CUDA OOM")
            return self.forward(image)

        def forward(self, image):
            observed_inputs.append(image)
            output = np.zeros((image.shape[0], 5, *image.shape[2:]), dtype=np.float32)
            output[:, 3] = 1.0
            return FakeTensor(output)

    observed_inputs = []
    monkeypatch.setattr(
        kipa22_runner,
        "_load_model",
        lambda _models_dir, model_device, _torch: ArteryModel(model_device),
    )
    progress = []

    result = InferenceEngine(models_dir).run_kipa22(
        model_id=kipa22.MODEL_ID,
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry={"shape_zyx": [2, 4, 6], "modality": "CT"},
        device=device,
        parameters={},
        progress=lambda value, message: progress.append((value, message)),
    )

    output_mask, output_metadata = load_volume(result.mask_path)
    assert output_mask.shape == source_array.shape
    assert set(np.unique(output_mask)) == {3}
    assert output_metadata["spacing_zyx_mm"] == [1.2, 0.9, 0.8]
    assert output_metadata["origin_xyz_mm"] == [10.0, 20.0, 30.0]
    assert result.labels == kipa22.LABELS
    assert len(observed_inputs) == 1
    assert observed_devices == (["cuda", "cpu"] if simulate_oom else [FakeDevice(device).type])
    assert observed_inputs[0].shape == (1, 1, *source_array.shape)
    assert np.all(observed_inputs[0].data == 0.5)
    assert autocast_calls == ([("cuda", np.float16)] if device != "cpu" else [])
    assert any("retrying KiPA22 on CPU" in message for _, message in progress) == simulate_oom

    metadata = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert metadata["model_revision"] == kipa22.MODEL_REVISION
    assert metadata["parameters"]["intensity_clip_hu"] == [0.0, 2048.0]
    assert metadata["parameters"]["inference_mode"].startswith("full_volume")
    assert metadata["parameters"]["precision"] == expected_precision
    assert metadata["parameters"]["device"] == ("cpu" if simulate_oom else device)
    assert metadata["resampled_to_input_grid"] is False
    assert metadata["labels"]["3"] == "Renal artery"


def test_runner_rejects_non_ct_and_unexpected_parameters(tmp_path):
    from ai_service.engine import kipa22_runner

    models_dir = tmp_path / "models"
    _write_install(kipa22.model_root(models_dir))
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.zeros((2, 3, 4), dtype=np.float32))
    engine = InferenceEngine(models_dir)

    with pytest.raises(ValueError, match="does not support inference parameters"):
        kipa22_runner.run_kipa22(
            engine,
            model_id=kipa22.MODEL_ID,
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry={"shape_zyx": [2, 3, 4], "modality": "CT"},
            parameters={"postprocess": True},
        )

    with pytest.raises(ValueError, match="CT model"):
        kipa22_runner.run_kipa22(
            engine,
            model_id=kipa22.MODEL_ID,
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry={"shape_zyx": [2, 3, 4], "modality": "MR"},
            parameters={},
        )
