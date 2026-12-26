"""Tests for the nnU-Net v2 renal-mass backend (registry, install, inference).

The real checkpoint is 2.9 GB and the real CLI needs PyTorch, neither of which
belongs in a unit test. Both edges are faked instead:

* ``huggingface_hub.snapshot_download`` is replaced by a stub that writes the
  file tree the published repository has, including the failure modes (missing
  checkpoint, download interrupted).
* ``nnUNetv2_predict`` is replaced by a real executable Python script, so the
  production code path - subprocess, env, argv, log capture, output discovery -
  is exercised end to end.

SimpleITK-backed staging is covered separately and skipped where it is absent;
the rest of the pipeline is tested against ``.npy`` volumes.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_service.models import nnunet_v2
from ai_service.engine import nnunet_runner
from ai_service.models.model_registry import ModelRegistry

MODEL_ID = "renal_masses_ct_nnunet_v2"
DATASET = "Dataset135_KiTS2021"
VARIANT = "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"


@pytest.fixture(autouse=True)
def _skip_environment_probe(request, monkeypatch):
    """Do not import torch/nnunetv2 for every job test.

    The real preflight is exercised by the tests that are about it; everything
    else only cares about the command and the label mapping.
    """
    if request.node.get_closest_marker("real_env_check"):
        return
    from ai_service.engine import nnunet_runner as runner

    monkeypatch.setattr(runner, "check_environment", lambda *a, **k: None)


def _record():
    registry = ModelRegistry(Path("/tmp/never-used"), registry_path=Path("/tmp/never-used/registry.json"))
    registry.load()
    record = registry.get(MODEL_ID)
    assert record is not None, "the renal-mass model must be registered"
    return record


def _write_fake_tree(root: Path, *, checkpoint_bytes: int = 2048) -> Path:
    """Create the subset of the published repo that install() requires."""
    base = root / DATASET / VARIANT
    (base / "fold_all").mkdir(parents=True, exist_ok=True)
    (base / "dataset.json").write_text(
        json.dumps({
            "channel_names": {"0": "CT"},
            "labels": {"background": 0, "kidney": 1, "tumor": 2, "cyst": 3},
            "file_ending": ".nii.gz",
        }),
        encoding="utf-8",
    )
    (base / "plans.json").write_text(json.dumps({"configurations": {"3d_fullres": {}}}), encoding="utf-8")
    if checkpoint_bytes:
        (base / "fold_all" / "checkpoint_final.pth").write_bytes(b"\0" * checkpoint_bytes)
    (root / DATASET / "splits_final.json").write_text("[]", encoding="utf-8")
    return root


# ---------------------------------------------------------------- registry --


def test_renal_mass_model_is_registered_as_an_installable_nnunet_model():
    record = _record()
    assert record.backend == "nnunet_v2"
    assert record.modality == "CT"
    assert record.nnunet_dataset == DATASET
    assert record.nnunet_variant == VARIANT
    assert record.nnunet_fold == "all"
    assert record.input_requirements["medview_inference_ready"] is True
    assert record.input_requirements["medview_pipeline"] == "renal_mass_tumor"
    assert record.labels == {"1": "Kidney", "2": "Kidney tumor", "3": "Kidney cyst"}
    assert not record.installed


def test_lits_model_is_registered_with_separate_dataset_and_tumor_labels():
    registry = ModelRegistry(Path("/tmp/never-used"), registry_path=Path("/tmp/never-used/registry.json"))
    registry.load()
    record = registry.get("lits_liver_tumor_nnunet_v2")
    assert record is not None
    assert record.backend == "nnunet_v2"
    assert record.nnunet_hub_repo == "MIC-DKFZ/nnUNet_msd-liver"
    assert record.nnunet_dataset == "Dataset003_Liver"
    assert record.nnunet_dataset_id == "3"
    assert record.input_requirements["medview_pipeline"] == "lits_liver_tumor"
    assert record.labels == {"1": "Liver", "2": "Liver tumor"}
    assert not record.installed


def test_registry_reports_installed_only_when_the_full_tree_exists(tmp_path):
    registry = ModelRegistry(tmp_path)
    registry.load()
    assert registry.get(MODEL_ID).installed is False

    record = registry.get(MODEL_ID)
    _write_fake_tree(tmp_path / MODEL_ID)
    registry.refresh_install_status()
    assert registry.get(MODEL_ID).installed is True
    assert registry.get(MODEL_ID).labels == {"1": "Kidney", "2": "Kidney tumor", "3": "Kidney cyst"}

    # Removing the weights must flip it back: a plans.json alone is not a model.
    nnunet_v2.checkpoint_path(tmp_path, record).unlink()
    registry.refresh_install_status()
    assert registry.get(MODEL_ID).installed is False


def test_labels_come_from_dataset_json_and_fall_back_when_absent(tmp_path):
    record = _record()
    _write_fake_tree(tmp_path / MODEL_ID)
    assert nnunet_v2.read_labels(tmp_path, record) == {
        "1": "Kidney", "2": "Kidney tumor", "3": "Kidney cyst",
    }

    # A checkpoint trained elsewhere with different class names must be honoured.
    base = tmp_path / MODEL_ID / DATASET / VARIANT
    (base / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "left kidney": 1, "renal mass": 2}}),
        encoding="utf-8",
    )
    assert nnunet_v2.read_labels(tmp_path, record) == {"1": "left kidney", "2": "renal mass"}

    (base / "dataset.json").unlink()
    assert nnunet_v2.read_labels(tmp_path, record) == nnunet_v2.FALLBACK_LABELS

    registry = ModelRegistry(tmp_path / "registry")
    registry.load()
    lits = registry.get("lits_liver_tumor_nnunet_v2")
    assert lits is not None
    assert nnunet_v2.read_labels(tmp_path, lits) == {"1": "Liver", "2": "Liver tumor"}


# ----------------------------------------------------------------- install --


class _FakeHub(types.ModuleType):
    def __init__(self, tree_writer=None):
        super().__init__("huggingface_hub")
        self.calls: list[dict] = []
        self._tree_writer = tree_writer

    def snapshot_download(self, repo_id, allow_patterns=None, local_dir=None, revision=None):
        self.calls.append({
            "repo_id": repo_id,
            "allow_patterns": allow_patterns,
            "local_dir": local_dir,
            "revision": revision,
        })
        if self._tree_writer is not None:
            self._tree_writer(Path(local_dir))
        return local_dir


def test_install_stages_downloads_verifies_and_moves_into_place(tmp_path, monkeypatch):
    record = _record()
    fake = _FakeHub(lambda root: _write_fake_tree(root))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    models_dir = tmp_path / "models"
    root = nnunet_v2.install(models_dir, record)

    assert root == models_dir / MODEL_ID
    assert nnunet_v2.is_installed(models_dir, record)
    assert fake.calls[0]["repo_id"] == "MIC-DKFZ/nnUNet_kits2021"
    # Only one fold's files are requested, not the whole 2.9 GB repository.
    patterns = fake.calls[0]["allow_patterns"]
    assert any(p.endswith("fold_all/*") for p in patterns)
    assert not any("fold_0" in p for p in patterns)
    assert not any("crossval" in p for p in patterns)
    # No staging directory survives a successful install.
    assert sorted(p.name for p in models_dir.iterdir()) == [MODEL_ID]


def test_incomplete_download_is_rejected_and_leaves_nothing_behind(tmp_path, monkeypatch):
    record = _record()
    fake = _FakeHub(lambda root: _write_fake_tree(root, checkpoint_bytes=0))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    models_dir = tmp_path / "models"
    with pytest.raises(RuntimeError) as excinfo:
        nnunet_v2.install(models_dir, record)
    assert "incomplete" in str(excinfo.value).lower()
    assert not nnunet_v2.is_installed(models_dir, record)
    # The staging dir is removed and no half-tree is exposed as the model.
    leftovers = [p for p in models_dir.iterdir()] if models_dir.exists() else []
    assert leftovers == []


def test_interrupted_download_cleans_up(tmp_path, monkeypatch):
    record = _record()

    def boom(root: Path):
        _write_fake_tree(root)
        raise RuntimeError("connection reset")

    monkeypatch.setitem(sys.modules, "huggingface_hub", _FakeHub(boom))
    models_dir = tmp_path / "models"
    with pytest.raises(RuntimeError, match="connection reset"):
        nnunet_v2.install(models_dir, record)
    assert [p for p in models_dir.iterdir()] == []


def test_install_without_huggingface_hub_explains_the_fix(tmp_path, monkeypatch):
    record = _record()
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RuntimeError) as excinfo:
        nnunet_v2.install(tmp_path / "models", record)
    assert "huggingface_hub" in str(excinfo.value)


def test_install_is_idempotent(tmp_path, monkeypatch):
    record = _record()
    fake = _FakeHub(lambda root: _write_fake_tree(root))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    models_dir = tmp_path / "models"
    nnunet_v2.install(models_dir, record)
    nnunet_v2.install(models_dir, record)
    assert len(fake.calls) == 1  # second call short-circuits


def test_lits_install_is_pinned_and_uses_its_own_dataset_id(tmp_path, monkeypatch):
    registry = ModelRegistry(tmp_path / "registry")
    registry.load()
    record = registry.get("lits_liver_tumor_nnunet_v2")
    assert record is not None

    def write_lits_tree(root: Path):
        base = root / record.nnunet_dataset / record.nnunet_variant
        fold = base / f"fold_{record.nnunet_fold}"
        fold.mkdir(parents=True)
        (base / "dataset.json").write_text(
            json.dumps({"labels": {"background": 0, "liver": 1, "cancer": 2}}),
            encoding="utf-8",
        )
        (base / "plans.json").write_text(json.dumps({"configurations": {"3d_fullres": {}}}), encoding="utf-8")
        (fold / "checkpoint_final.safetensors").write_bytes(b"lits checkpoint")

    fake = _FakeHub(write_lits_tree)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    models_dir = tmp_path / "models"
    nnunet_v2.install(models_dir, record)

    assert fake.calls[0]["repo_id"] == "MIC-DKFZ/nnUNet_msd-liver"
    assert fake.calls[0]["revision"] == "56132f80eedd3023d58fd2310e26e27c9b775f5f"
    assert nnunet_v2.read_labels(models_dir, record) == {"1": "Liver", "2": "Liver tumor"}
    command = nnunet_runner.build_command(
        Path("nnUNetv2_predict"),
        record=record,
        models_dir=models_dir,
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "output",
        device="cuda",
    )
    assert command[command.index("-d") + 1] == "3"
    assert command[command.index("-p") + 1] == "nnUNetResEncUNetLPlans"
    assert command[command.index("-f") + 1] == "all"
    assert command[command.index("-chk") + 1] == "checkpoint_final.safetensors"


# --------------------------------------------------------------- inference --


FAKE_PREDICT = '''\
import argparse, json, sys
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("-i", required=True)
p.add_argument("-o", required=True)
p.add_argument("-d", required=True)
p.add_argument("-c", required=True)
p.add_argument("-tr", required=True)
p.add_argument("-p", required=True)
p.add_argument("-f", required=True)
p.add_argument("-chk", required=True)
p.add_argument("-device", default="cpu")
p.add_argument("--disable_progress_bar", action="store_true")
a = p.parse_args()

inputs = sorted(Path(a.i).glob("*"))
assert len(inputs) == 1, f"expected one input case, got {inputs}"
assert inputs[0].name.endswith("_0000.nii.gz"), f"bad case name {inputs[0].name}"

out = Path(a.o)
out.mkdir(parents=True, exist_ok=True)
mask = np.zeros((4, 5, 6), dtype=np.uint8)
mask[1, 1:3, 1:4] = 1
mask[2, 2:4, 2:5] = 2
np.save(out / "case.npy", mask)

# Record what the CLI was given so the test can assert the contract. It sits in
# the predictions folder on purpose: a stray non-labelmap file there must not
# confuse output discovery.
Path(a.o).joinpath("nv.json").write_text(json.dumps({
    "argv": sys.argv[1:],
    "results": __import__("os").environ.get("nnUNet_results"),
    "raw": __import__("os").environ.get("nnUNet_raw"),
    "device": a.device,
}))
print("fake nnUNetv2_predict finished")
'''


def _has_simpleitk() -> bool:
    try:
        import SimpleITK  # noqa: F401

        return True
    except Exception:
        return False


def _stub_staging(monkeypatch):
    """Fake only the NIfTI writer when SimpleITK is absent.

    ``stage_input`` is the thin SimpleITK wrapper; everything else (argv, env,
    subprocess, output discovery, label validation, mask persistence) still runs
    for real. The wrapper itself is tested separately and skipped where
    SimpleITK is unavailable.
    """
    if _has_simpleitk():
        return
    import ai_service.engine.nnunet_runner as runner

    def fake_stage(volume, in_meta, geometry, staging_dir):
        staging_dir.mkdir(parents=True, exist_ok=True)
        target = staging_dir / "case_0000.nii.gz"
        target.write_bytes(b"stub-nifti")
        return target

    monkeypatch.setattr(runner, "stage_input", fake_stage)


def _install_fake_cli(tmp_path: Path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nnUNetv2_predict"
    script.write_text(f"#!{sys.executable}\n" + FAKE_PREDICT, encoding="utf-8")
    script.chmod(0o755)
    import ai_service.engine.nnunet_runner as runner

    monkeypatch.setattr(runner.shutil, "which", lambda name: str(script) if name == "nnUNetv2_predict" else None)
    return script


def _write_volume(path: Path) -> Path:
    np.save(path, np.zeros((4, 5, 6), dtype=np.float32))
    return path


def _engine(models_dir: Path):
    from ai_service.engine.inference_engine import InferenceEngine

    return InferenceEngine(models_dir)


def test_inference_runs_the_official_cli_and_maps_labels(tmp_path, monkeypatch):
    record = _record()
    models_dir = tmp_path / "models"
    _write_fake_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)

    in_path = _write_volume(tmp_path / "volume.npy")
    out_dir = tmp_path / "job"
    result = _engine(models_dir).run_nnunet_v2(
        model=record,
        input_path=str(in_path),
        output_dir=str(out_dir),
        geometry={"shape_zyx": [4, 5, 6], "modality": "CT"},
        device="cpu",
    )

    assert Path(result.mask_path).is_file()
    assert Path(result.mask_meta_path).is_file()
    assert result.labels == {"1": "Kidney", "2": "Kidney tumor", "3": "Kidney cyst"}
    from ai_service.imaging.volume_io import load_volume

    mask, mask_meta = load_volume(result.mask_path)
    assert set(np.unique(mask)) == {0, 1, 2}
    assert tuple(int(v) for v in mask.shape) == (4, 5, 6)
    assert mask_meta["model_id"] == MODEL_ID

    nv = json.loads((out_dir / "nnunet" / "predictions" / "nv.json").read_text())
    assert nv["results"] == str(models_dir / MODEL_ID)
    assert nv["raw"].startswith(str(out_dir))
    argv = nv["argv"]
    assert argv[argv.index("-d") + 1] == nnunet_v2.DATASET_ID
    assert argv[argv.index("-tr") + 1] == "nnUNetTrainer"
    assert argv[argv.index("-p") + 1] == "nnUNetResEncUNetLPlans"
    assert argv[argv.index("-f") + 1] == "all"
    # nnU-Net never appends an extension to -chk; a bare "checkpoint_final"
    # fails with "Checkpoint not found" on 2.8 and 2.9 alike.
    assert argv[argv.index("-chk") + 1] == "checkpoint_final.pth"
    assert argv[argv.index("-device") + 1] == "cpu"

    meta = json.loads(Path(result.mask_meta_path).read_text())
    assert meta["backend"] == "nnunet_v2"
    assert meta["nnunet"]["dataset"] == DATASET
    assert meta["labels"] == result.labels
    assert "not clinically validated" in meta["usage_note"]


def test_inference_requires_an_installed_model(tmp_path, monkeypatch):
    record = _record()
    _install_fake_cli(tmp_path, monkeypatch)
    in_path = _write_volume(tmp_path / "volume.npy")
    with pytest.raises(FileNotFoundError, match="not installed"):
        _engine(tmp_path / "models").run_nnunet_v2(
            model=record,
            input_path=str(in_path),
            output_dir=str(tmp_path / "job"),
            geometry={"shape_zyx": [4, 5, 6]},
            device="cpu",
        )


def test_inference_rejects_non_ct_input(tmp_path, monkeypatch):
    record = _record()
    models_dir = tmp_path / "models"
    _write_fake_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)
    in_path = _write_volume(tmp_path / "volume.npy")
    with pytest.raises(ValueError, match="CT model"):
        _engine(models_dir).run_nnunet_v2(
            model=record,
            input_path=str(in_path),
            output_dir=str(tmp_path / "job"),
            geometry={"shape_zyx": [4, 5, 6], "modality": "MR"},
            device="cpu",
        )


def test_inference_rejects_a_shape_mismatch_before_running_anything(tmp_path, monkeypatch):
    record = _record()
    models_dir = tmp_path / "models"
    _write_fake_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)
    in_path = _write_volume(tmp_path / "volume.npy")
    with pytest.raises(ValueError, match="does not match geometry manifest"):
        _engine(models_dir).run_nnunet_v2(
            model=record,
            input_path=str(in_path),
            output_dir=str(tmp_path / "job"),
            geometry={"shape_zyx": [9, 9, 9], "modality": "CT"},
            device="cpu",
        )


def test_missing_cli_names_the_setup_flag(tmp_path, monkeypatch):
    import ai_service.engine.nnunet_runner as runner

    # Hermetic: assert the message, not the state of the machine running the
    # tests. A developer venv (or CI that installs nnunetv2) does have the CLI.
    monkeypatch.setattr(runner, "_executable_candidates", lambda: [])

    with pytest.raises(RuntimeError) as excinfo:
        runner.predict_executable()
    message = str(excinfo.value)
    assert "nnUNetv2_predict" in message
    assert "--with-nnunet" in message


def test_unmapped_label_ids_are_refused():
    import ai_service.engine.nnunet_runner as runner

    labels = {"1": "kidney", "2": "tumor"}
    ok = runner.normalise_labelmap(np.array([[[0, 1], [2, 1]]], dtype=np.uint8), labels)
    assert ok.tolist() == [[[0, 1], [2, 1]]]

    with pytest.raises(ValueError, match="does not define"):
        runner.normalise_labelmap(np.array([[[0, 7]]], dtype=np.uint8), labels)
    with pytest.raises(ValueError, match="non-integer"):
        runner.normalise_labelmap(np.array([[[0.5]]], dtype=np.float32), labels)
    with pytest.raises(ValueError, match="0–255"):
        runner.normalise_labelmap(np.array([[[300]]], dtype=np.int16), labels)


def test_cancellation_before_start_does_not_run_the_cli(tmp_path, monkeypatch):
    record = _record()
    models_dir = tmp_path / "models"
    _write_fake_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)
    in_path = _write_volume(tmp_path / "volume.npy")
    with pytest.raises(RuntimeError, match="cancelled"):
        _engine(models_dir).run_nnunet_v2(
            model=record,
            input_path=str(in_path),
            output_dir=str(tmp_path / "job"),
            geometry={"shape_zyx": [4, 5, 6], "modality": "CT"},
            device="cpu",
            is_cancelled=lambda: True,
        )
    assert not (tmp_path / "job" / "nnunet" / "predictions" / "nv.json").exists()


# ------------------------------------------------------------- API surface --


def test_models_endpoint_lists_the_renal_mass_entry(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(tmp_path / "models"))
    client = TestClient(create_app())

    payload = client.get("/api/v1/models").json()["models"]
    entry = next(m for m in payload if m["id"] == MODEL_ID)
    assert entry["backend"] == "nnunet_v2"
    assert entry["installed"] is False
    assert entry["labels"]["2"] == "Kidney tumor"
    assert entry["input_requirements"]["medview_pipeline"] == "renal_mass_tumor"


def test_install_endpoint_reports_download_failure_as_http_error(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    client = TestClient(create_app())

    response = client.post(f"/api/v1/models/{MODEL_ID}/install")
    assert response.status_code == 500
    assert "huggingface_hub" in response.json()["detail"]


def test_install_endpoint_succeeds_and_marks_the_model_installed(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    models_dir = tmp_path / "models"
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(models_dir))
    fake = _FakeHub(lambda root: _write_fake_tree(root))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    client = TestClient(create_app())

    response = client.post(f"/api/v1/models/{MODEL_ID}/install")
    assert response.status_code == 200, response.text
    assert response.json()["installed"] is True
    assert nnunet_v2.is_installed(models_dir, _record())


def test_job_submission_is_refused_until_the_model_is_installed(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ai_service.main import create_app

    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(tmp_path / "models"))
    client = TestClient(create_app())

    volume_path = tmp_path / "volume.npy"
    np.save(volume_path, np.zeros((4, 5, 6), dtype=np.float32))
    response = client.post("/api/v1/jobs", json={
        "model_id": MODEL_ID,
        "input_path": str(volume_path),
        "geometry": {
            "shape_zyx": [4, 5, 6],
            "spacing_zyx_mm": [1.0, 1.0, 1.0],
            "origin_xyz_mm": [0.0, 0.0, 0.0],
            "row_dir_xyz": [1.0, 0.0, 0.0],
            "col_dir_xyz": [0.0, 1.0, 0.0],
            "slice_dir_xyz": [0.0, 0.0, 1.0],
            "modality": "CT",
        },
    })
    assert response.status_code == 400
    assert "not installed" in response.json()["detail"]


@pytest.mark.skipif(not _has_simpleitk(), reason="SimpleITK is not installed in this environment")
def test_staging_writes_the_channel_suffixed_case_file(tmp_path):
    import ai_service.engine.nnunet_runner as runner

    volume = np.zeros((4, 5, 6), dtype=np.float32)
    staged = runner.stage_input(
        volume,
        {"spacing_zyx_mm": [1.0, 1.0, 1.0]},
        {"spacing_zyx_mm": [1.0, 1.0, 1.0], "modality": "CT"},
        tmp_path / "input",
    )
    assert staged.name == "case_0000.nii.gz"
    assert staged.is_file() and staged.stat().st_size > 0
    from ai_service.imaging.volume_io import load_volume

    reloaded, _ = load_volume(staged)
    assert reloaded.shape == (4, 5, 6)


# ------------------------------------------------- checkpoints are safetensors --


def _write_safetensors_tree(root: Path) -> Path:
    """The published layout: safetensors weights, no .pth anywhere."""
    base = root / DATASET / VARIANT
    (base / "fold_all").mkdir(parents=True, exist_ok=True)
    (base / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "kidney": 1, "tumor": 2, "cyst": 3}}), encoding="utf-8"
    )
    (base / "plans.json").write_text("{}", encoding="utf-8")
    (base / "fold_all" / "checkpoint_final.safetensors").write_bytes(b"\0" * 4096)
    return root


def test_safetensors_checkpoint_counts_as_installed(tmp_path, monkeypatch):
    """The real KiTS21 repo ships checkpoint_final.safetensors, not .pth."""
    record = _record()
    models_dir = tmp_path / "models"
    _write_safetensors_tree(models_dir / MODEL_ID)
    assert nnunet_v2.is_installed(models_dir, record) is True
    assert nnunet_v2.checkpoint_path(models_dir, record).name == "checkpoint_final.safetensors"
    assert nnunet_v2.describe(models_dir, record)["checkpoint_file"].endswith(".safetensors")

    registry = ModelRegistry(models_dir)
    registry.load()
    assert registry.get(MODEL_ID).installed is True


def test_install_accepts_a_safetensors_download(tmp_path, monkeypatch):
    record = _record()
    fake = _FakeHub(lambda root: _write_safetensors_tree(root))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    models_dir = tmp_path / "models"
    nnunet_v2.install(models_dir, record)
    assert nnunet_v2.is_installed(models_dir, record)


def test_install_still_rejects_a_tree_with_no_weights_at_all(tmp_path, monkeypatch):
    record = _record()

    def no_weights(root: Path):
        _write_safetensors_tree(root)
        (root / DATASET / VARIANT / "fold_all" / "checkpoint_final.safetensors").unlink()

    monkeypatch.setitem(sys.modules, "huggingface_hub", _FakeHub(no_weights))
    with pytest.raises(RuntimeError) as excinfo:
        nnunet_v2.install(tmp_path / "models", record)
    message = str(excinfo.value)
    assert "safetensors" in message and ".pth" in message


def test_old_nnunet_is_rejected_before_the_cli_tries_to_load_safetensors(tmp_path, monkeypatch):
    """A 2.8 install gives torch/pickle noise; fail with an upgrade instruction."""
    import ai_service.engine.nnunet_runner as runner

    record = _record()
    models_dir = tmp_path / "models"
    _write_safetensors_tree(models_dir / MODEL_ID)

    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: (2, 8))
    with pytest.raises(RuntimeError) as excinfo:
        runner.check_checkpoint_readable(models_dir, record)
    message = str(excinfo.value)
    assert "2.9.0 or newer" in message
    assert "pip install -U nnunetv2" in message

    # 2.9+ and .pth checkpoints are both fine.
    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: (2, 9))
    runner.check_checkpoint_readable(models_dir, record)
    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: (2, 5))
    _write_fake_tree(models_dir / MODEL_ID)  # adds checkpoint_final.pth
    (models_dir / MODEL_ID / DATASET / VARIANT / "fold_all" / "checkpoint_final.safetensors").unlink()
    runner.check_checkpoint_readable(models_dir, record)


def test_unknown_nnunet_version_does_not_block_inference(tmp_path, monkeypatch):
    import ai_service.engine.nnunet_runner as runner

    record = _record()
    models_dir = tmp_path / "models"
    _write_safetensors_tree(models_dir / MODEL_ID)
    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: None)
    runner.check_checkpoint_readable(models_dir, record)  # must not raise


def test_inference_refuses_safetensors_weights_on_an_old_nnunet(tmp_path, monkeypatch):
    """The preflight must run before the CLI, so no partial output is produced."""
    import ai_service.engine.nnunet_runner as runner

    record = _record()
    models_dir = tmp_path / "models"
    _write_safetensors_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)
    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: (2, 8))

    in_path = _write_volume(tmp_path / "volume.npy")
    with pytest.raises(RuntimeError, match="2.9.0 or newer"):
        _engine(models_dir).run_nnunet_v2(
            model=record,
            input_path=str(in_path),
            output_dir=str(tmp_path / "job"),
            geometry={"shape_zyx": [4, 5, 6], "modality": "CT"},
            device="cpu",
        )
    # The CLI never ran.
    assert not (tmp_path / "job" / "nnunet" / "predictions" / "nv.json").exists()


def test_inference_runs_with_safetensors_weights_on_a_current_nnunet(tmp_path, monkeypatch):
    import ai_service.engine.nnunet_runner as runner

    record = _record()
    models_dir = tmp_path / "models"
    _write_safetensors_tree(models_dir / MODEL_ID)
    _install_fake_cli(tmp_path, monkeypatch)
    _stub_staging(monkeypatch)
    monkeypatch.setattr(runner, "_installed_nnunet_version", lambda: (2, 9))

    in_path = _write_volume(tmp_path / "volume.npy")
    result = _engine(models_dir).run_nnunet_v2(
        model=record,
        input_path=str(in_path),
        output_dir=str(tmp_path / "job"),
        geometry={"shape_zyx": [4, 5, 6], "modality": "CT"},
        device="cpu",
    )
    meta = json.loads(Path(result.mask_meta_path).read_text())
    assert meta["nnunet"]["checkpoint_file"] == "checkpoint_final.safetensors"


def test_checkpoint_argument_always_carries_the_extension(tmp_path, monkeypatch):
    """The real KiTS21 checkpoint is .safetensors; -chk must name that file.

    Verified against nnU-Net 2.9.2: `initialize_from_trained_model_folder` ->
    `resolve_checkpoint_file(<folder>/fold_all/checkpoint_final)` raises
    FileNotFoundError because the name is used verbatim, with no extension
    appended (2.8.1 behaves the same: its default is "checkpoint_final.pth").
    """
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(tmp_path))
    record = _record()
    base = tmp_path / MODEL_ID / DATASET / VARIANT / "fold_all"
    base.mkdir(parents=True)

    # nothing installed yet -> the legacy extension is named explicitly
    assert nnunet_v2.checkpoint_filename(tmp_path, record) == "checkpoint_final.pth"

    # the published KiTS21 file decides the value
    (base / "checkpoint_final.safetensors").write_bytes(b"\0" * 64)
    assert nnunet_v2.checkpoint_filename(tmp_path, record) == "checkpoint_final.safetensors"

    argv = nnunet_runner.build_command(
        Path("/x/nnUNetv2_predict"),
        record=record,
        models_dir=tmp_path,
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        device="cuda",
    )
    assert argv[argv.index("-chk") + 1] == "checkpoint_final.safetensors"
    assert argv[argv.index("-f") + 1] == "all"

    # a legacy .pth install keeps its own name
    (base / "checkpoint_final.safetensors").unlink()
    (base / "checkpoint_final.pth").write_bytes(b"\0" * 64)
    assert nnunet_v2.checkpoint_filename(tmp_path, record) == "checkpoint_final.pth"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console-script launchers embed a venv path")
def test_windows_console_launcher_uses_the_active_python(tmp_path):
    record = _record()
    command = nnunet_runner.build_command(
        Path(r"C:\old-venv\Scripts\nnUNetv2_predict.exe"),
        record=record,
        models_dir=tmp_path,
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        device="cuda",
    )

    assert command[0] == sys.executable
    assert command[1] == "-c"
    assert "predict_entry_point()" in command[2]
    assert command[3] == "-i"


@pytest.mark.real_env_check
def test_broken_ai_environment_is_named_instead_of_exiting_1_silently(monkeypatch):
    """A child that dies during import writes nothing to the log.

    Reported as "exited with code 1 ... Output: Command: <cmd>" with no
    nnU-Net output at all, which is unactionable. The preflight imports
    torch + nnunetv2 with the AI interpreter and reports the real error.
    """
    import subprocess as sp

    import ai_service.engine.nnunet_runner as runner

    runner._ENVIRONMENT_CHECK.clear()

    class Broken:
        returncode = 1
        stdout = ""
        stderr = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            "ImportError: DLL load failed while importing _C: The specified module could not be found."
        )

    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: Broken())

    with pytest.raises(RuntimeError) as excinfo:
        runner.check_environment("/ai/env/python.exe")
    message = str(excinfo.value)
    assert "cannot import nnU-Net or PyTorch" in message
    assert "DLL load failed" in message
    assert "/ai/env/python.exe" in message
    assert "--with-nnunet" in message

    # Cached: a failing environment is not re-probed for every job.
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: calls.append(a) or Broken())
    with pytest.raises(RuntimeError):
        runner.check_environment("/ai/env/python.exe")
    assert calls == []

    # A healthy environment passes and is cached as healthy.
    runner._ENVIRONMENT_CHECK.clear()
    healthy_calls = []

    def healthy_probe(args, **kwargs):
        healthy_calls.append((args, kwargs))
        return sp.CompletedProcess(args, 0, "2.5.1+cu121 2.9.0\n", "")

    monkeypatch.setattr(runner.subprocess, "run", healthy_probe)
    runner.check_environment("/ai/env/python.exe")
    assert runner._ENVIRONMENT_CHECK["/ai/env/python.exe"] == ""
    probe = healthy_calls[0][0][2]
    assert "importlib.metadata.version('nnunetv2')" in probe
    assert "nnunetv2.__version__" not in probe


@pytest.mark.real_env_check
def test_missing_interpreter_is_reported_by_name(monkeypatch):
    import ai_service.engine.nnunet_runner as runner

    runner._ENVIRONMENT_CHECK.clear()

    def boom(*args, **kwargs):
        raise FileNotFoundError("no such file")

    monkeypatch.setattr(runner.subprocess, "run", boom)
    with pytest.raises(RuntimeError, match="interpreter was not found"):
        runner.check_environment("/nope/python.exe")
