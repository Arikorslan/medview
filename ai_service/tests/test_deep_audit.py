from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ai_service.engine.inference_engine import (
    InferenceEngine,
    _geometry_matches,
    _resample_mask_to_input_grid,
    _run_cancellable_subprocess,
)
from ai_service.imaging.volume_io import load_volume
from shared.ai_protocol.schemas import GeometryManifest, InferenceRequest


def _geometry(**overrides):
    value = {
        "space": "LPS",
        "shape_zyx": [3, 6, 8],
        "spacing_zyx_mm": [1.0, 1.0, 1.0],
        "origin_xyz_mm": [0.0, 0.0, 0.0],
        "row_dir_xyz": [1.0, 0.0, 0.0],
        "col_dir_xyz": [0.0, 1.0, 0.0],
        "slice_dir_xyz": [0.0, 0.0, 1.0],
        "modality": "CT",
    }
    value.update(overrides)
    return value


def test_geometry_manifest_rejects_wrong_lengths_and_nonphysical_values():
    valid = _geometry()
    GeometryManifest.model_validate(valid)

    for field, invalid in (
        ("shape_zyx", [3, 6]),
        ("shape_zyx", [3, 0, 8]),
        ("spacing_zyx_mm", [1.0, 0.0, 1.0]),
        ("origin_xyz_mm", [0.0, float("nan"), 0.0]),
        ("row_dir_xyz", [1.0, 0.0]),
    ):
        payload = dict(valid)
        payload[field] = invalid
        with pytest.raises(ValueError):
            GeometryManifest.model_validate(payload)


def test_inference_request_normalizes_and_validates_device_names():
    request = InferenceRequest(
        model_id="pipeline_test_threshold",
        input_path="/tmp/volume.npy",
        geometry=GeometryManifest.model_validate(_geometry()),
        device=" CUDA:2 ",
    )
    assert request.device == "cuda:2"
    omitted_device = InferenceRequest(
        model_id="pipeline_test_threshold",
        input_path="/tmp/volume.npy",
        geometry=GeometryManifest.model_validate(_geometry()),
    )
    assert omitted_device.device is None  # jobs route then uses MEDVIEW_AI_DEVICE
    for invalid in ("gpu", "cuda:-1", "cuda:abc", "mps", ""):
        with pytest.raises(ValueError):
            InferenceRequest(
                model_id="pipeline_test_threshold",
                input_path="/tmp/volume.npy",
                geometry=GeometryManifest.model_validate(_geometry()),
                device=invalid,
            )


def test_monai_mask_normalization_handles_singleton_channels_and_rejects_label_overflow(tmp_path):
    engine = InferenceEngine(tmp_path / "models")
    channel_first = np.zeros((1, 3, 6, 8), dtype=np.float32)
    channel_first[0, 1, 2:4, 3:6] = 0.9
    out = engine._normalize_mask(channel_first)
    assert out.shape == (3, 6, 8)
    assert int(np.count_nonzero(out)) == 6

    channel_last = np.zeros((3, 6, 8, 1), dtype=np.float32)
    channel_last[1, 2:4, 3:6, 0] = 0.9
    assert np.array_equal(engine._normalize_mask(channel_last), out)

    labels = np.zeros((3, 6, 8), dtype=np.uint16)
    labels[1, 2, 3] = 256
    with pytest.raises(ValueError, match="0–255"):
        engine._normalize_mask(labels)

    labels[1, 2, 3] = 1
    labels[0, 0, 0] = 255
    labels[0, 0, 1] = 65535
    with pytest.raises(ValueError, match="0–255"):
        engine._normalize_mask(labels)


def test_same_shape_but_different_physical_grid_is_not_treated_as_aligned():
    shape = (3, 6, 8)
    ref = {
        "spacing_zyx_mm": [1.0, 1.0, 1.0],
        "origin_xyz_mm": [0.0, 0.0, 0.0],
        "row_dir_xyz": [1.0, 0.0, 0.0],
        "col_dir_xyz": [0.0, 1.0, 0.0],
        "slice_dir_xyz": [0.0, 0.0, 1.0],
    }
    out = dict(ref, origin_xyz_mm=[1.0, 0.0, 0.0])
    assert _geometry_matches(shape, ref, shape, ref)
    assert not _geometry_matches(shape, ref, shape, out)


def test_bundle_runner_resamples_same_shape_output_on_physical_grid_mismatch(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    import sys
    import types

    from ai_service.imaging.volume_io import save_volume_nifti

    geometry = _geometry(origin_xyz_mm=[10.0, 20.0, 30.0])
    volume = np.zeros((3, 6, 8), dtype=np.float32)
    input_path = tmp_path / "input.nii.gz"
    save_volume_nifti(
        input_path,
        volume,
        spacing_zyx_mm=geometry["spacing_zyx_mm"],
        origin_xyz_mm=geometry["origin_xyz_mm"],
        direction=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )

    models_dir = tmp_path / "models"
    bundle_dir = models_dir / "audit_bundle"
    configs_dir = bundle_dir / "configs"
    configs_dir.mkdir(parents=True)
    (configs_dir / "inference.json").write_text("{}", encoding="utf-8")

    class FakeEvaluator:
        def __init__(self, parser):
            self.parser = parser

        def run(self):
            out_dir = Path(self.parser.values["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            array = np.zeros(volume.shape, dtype=np.uint8)
            array[1, 2, 2] = 1
            image = sitk.GetImageFromArray(array)
            image.SetSpacing((1.0, 1.0, 1.0))
            image.SetOrigin((11.0, 20.0, 30.0))  # one millimetre from the input grid
            image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            sitk.WriteImage(image, str(out_dir / "pred_seg.nii.gz"))

    class FakeConfigParser:
        def __init__(self):
            self.values = {"evaluator": True}

        def read_config(self, _path):
            pass

        def __setitem__(self, key, value):
            self.values[key] = value

        def __contains__(self, key):
            return key in self.values

        def parse(self):
            pass

        def get_parsed_content(self, _key, instantiate=True):
            assert instantiate is True
            return FakeEvaluator(self)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_monai = types.ModuleType("monai")
    fake_bundle = types.ModuleType("monai.bundle")
    fake_bundle.ConfigParser = FakeConfigParser
    fake_monai.bundle = fake_bundle
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "monai", fake_monai)
    monkeypatch.setitem(sys.modules, "monai.bundle", fake_bundle)

    output = InferenceEngine(models_dir).run_bundle(
        model_id="audit_model",
        bundle_id="audit_bundle",
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry=geometry,
        device="cpu",
    )
    with np.load(output.mask_path, allow_pickle=False) as saved:
        restored = saved["volume"]
    assert np.argwhere(restored).tolist() == [[1, 2, 3]]
    assert output.stats["resampled_to_zyx"] == [3, 6, 8]
    assert "input grid" in output.stats["warning"].lower()


def test_spleen_bundle_runs_initialized_cli_and_uses_only_exact_trans_output(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    import json

    from ai_service.engine import inference_engine as engine_module
    from ai_service.imaging.volume_io import save_volume_nifti

    geometry = _geometry(origin_xyz_mm=[10.0, 20.0, 30.0])
    volume = np.zeros((3, 6, 8), dtype=np.float32)
    input_path = tmp_path / "input_volume.nii.gz"
    save_volume_nifti(
        input_path,
        volume,
        spacing_zyx_mm=geometry["spacing_zyx_mm"],
        origin_xyz_mm=geometry["origin_xyz_mm"],
        direction=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )

    models_dir = tmp_path / "models"
    bundle_dir = models_dir / "spleen_ct_segmentation"
    configs_dir = bundle_dir / "configs"
    configs_dir.mkdir(parents=True)
    config = {
        "load_pretrain": True,
        "initialize": ["load checkpoint"],
        "run": ["evaluator.run"],
        "checkpointloader": {"load_path": "models/model.pt"},
        "output_postfix": "trans",
        "output_ext": ".nii.gz",
    }
    (configs_dir / "inference.json").write_text(json.dumps(config), encoding="utf-8")
    checkpoint = bundle_dir / "models" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fake checkpoint; the CLI is mocked")

    # A stale, image-wide bundle/eval result must never win over this job's output.
    stale_dir = bundle_dir / "eval"
    stale_dir.mkdir()
    stale = sitk.GetImageFromArray(np.ones(volume.shape, dtype=np.uint8))
    stale.SetSpacing((1.0, 1.0, 1.0))
    stale.SetOrigin(tuple(geometry["origin_xyz_mm"]))
    stale.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(stale, str(stale_dir / "input_volume_trans.nii.gz"))

    # The service worker must not retain a Torch/MONAI import while the CLI
    # child runs; that duplicates hundreds of MiB on CPU-only hosts.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "monai", None)
    probe_calls = []
    monkeypatch.setattr(
        engine_module,
        "_torch_cuda_available_in_subprocess",
        lambda: (probe_calls.append(True) or False),
    )

    captured = {}

    def fake_bundle_cli(command, *, log_path, timeout_s, is_cancelled=None, progress=None):
        captured["command"] = list(command)
        captured["timeout_s"] = timeout_s
        assert command[:4] == [sys.executable, "-m", "monai.bundle", "run"]

        def value(name):
            return command[command.index(name) + 1]

        assert json.loads(value("--datalist")) == [str(input_path)]
        assert value("--device") == "cpu"
        assert value("--checkpointloader#map_location") == "cpu"
        assert value("--dataloader#num_workers") == "0"
        assert value("--inferer#sw_batch_size") == "1"
        assert value("--evaluator#amp") == "false"

        raw_output_dir = Path(value("--output_dir"))
        prediction = np.zeros(volume.shape, dtype=np.uint8)
        prediction[1, 2, 2] = 1
        image = sitk.GetImageFromArray(prediction)
        image.SetSpacing((1.0, 1.0, 1.0))
        image.SetOrigin((11.0, 20.0, 30.0))  # one millimetre from the input grid
        image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(raw_output_dir / "input_volume_trans.nii.gz"))
        # A tempting but wrong generic mask candidate in the same output tree.
        decoy = sitk.GetImageFromArray(np.ones(volume.shape, dtype=np.uint8))
        decoy.CopyInformation(image)
        sitk.WriteImage(decoy, str(raw_output_dir / "wrong_pred_seg.nii.gz"))
        return 0, ["fake official bundle run completed"]

    monkeypatch.setattr(engine_module, "_run_cancellable_subprocess", fake_bundle_cli)
    result = InferenceEngine(models_dir).run_bundle(
        model_id="spleen_ct_segmentation",
        bundle_id="spleen_ct_segmentation",
        input_path=str(input_path),
        output_dir=str(tmp_path / "results"),
        geometry=geometry,
        device="auto",
    )
    assert probe_calls == [True]

    with np.load(result.mask_path, allow_pickle=False) as saved:
        restored = np.asarray(saved["volume"])
    assert np.argwhere(restored).tolist() == [[1, 2, 3]]
    assert result.labels == {"1": "spleen"}
    assert result.stats["total_labeled_voxels"] == 1
    assert result.stats["foreground_fraction"] == pytest.approx(1 / volume.size)
    assert result.stats["bbox_min_zyx"] == [1, 2, 3]
    assert result.stats["bbox_max_zyx"] == [1, 2, 3]
    assert "monai_spleen_" in result.stats["source_mask_path"]
    assert captured["timeout_s"] == 60 * 30
    meta = json.loads(Path(result.mask_meta_path).read_text(encoding="utf-8"))
    assert meta["source_mask_stats"]["total_labeled_voxels"] == 1
    from shared.ai_protocol.version import ENGINE_VERSION

    assert meta["engine_version"] == ENGINE_VERSION


def test_spleen_bundle_rejects_non_ct_input_before_runtime_load(tmp_path):
    input_path = tmp_path / "mr.npy"
    np.save(input_path, np.zeros((3, 6, 8), dtype=np.float32), allow_pickle=False)
    with pytest.raises(ValueError, match="CT-specific"):
        InferenceEngine(tmp_path / "models").run_bundle(
            model_id="spleen_ct_segmentation",
            bundle_id="spleen_ct_segmentation",
            input_path=str(input_path),
            output_dir=str(tmp_path / "results"),
            geometry=_geometry(modality="MR"),
            device="cpu",
        )


def test_torch_cuda_probe_parses_short_lived_runtime_output(monkeypatch):
    from types import SimpleNamespace

    from ai_service.engine import inference_engine as engine_module

    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            returncode=0,
            stdout="torch startup warning\nMEDVIEW_TORCH_CUDA_AVAILABLE=false\n",
            stderr="",
        )

    monkeypatch.setattr(engine_module.subprocess, "run", fake_run)
    assert engine_module._torch_cuda_available_in_subprocess() is False
    assert captured["command"][:2] == [sys.executable, "-c"]
    assert "torch.cuda.is_available()" in captured["command"][2]
    assert captured["kwargs"]["timeout"] == 90
    assert captured["kwargs"]["capture_output"] is True


def test_same_shape_mask_is_resampled_when_physical_origin_differs(tmp_path):
    sitk = pytest.importorskip("SimpleITK")

    ref_path = tmp_path / "input.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    volume = np.zeros((3, 6, 8), dtype=np.float32)
    ref = sitk.GetImageFromArray(volume)
    ref.SetSpacing((1.0, 1.0, 1.0))
    ref.SetOrigin((0.0, 0.0, 0.0))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(ref, str(ref_path))

    # The label at x=2 in this image lies at physical x=3 because the mask
    # origin is shifted by +1 mm. On the input grid it belongs at x=3.
    source_array = np.zeros((3, 6, 8), dtype=np.uint8)
    source_array[1, 2, 2] = 1
    source = sitk.GetImageFromArray(source_array)
    source.SetSpacing((1.0, 1.0, 1.0))
    source.SetOrigin((1.0, 0.0, 0.0))
    source.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(source, str(mask_path))

    restored = _resample_mask_to_input_grid(mask_path, ref_path, volume.shape, _geometry())
    assert restored.shape == volume.shape
    assert np.argwhere(restored).tolist() == [[1, 2, 3]]


def test_npy_volume_load_is_pickle_free(tmp_path):
    path = tmp_path / "volume.npy"
    expected = np.arange(3 * 6 * 8, dtype=np.int16).reshape(3, 6, 8)
    np.save(path, expected, allow_pickle=False)
    actual, metadata = load_volume(path)
    assert np.array_equal(actual, expected)
    assert metadata["format"] == "npy"

    object_path = tmp_path / "object.npy"
    np.save(object_path, np.array([{"not": "numeric"}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="safely"):
        load_volume(object_path)


def test_monai_cli_fallback_process_is_cancelled_promptly(tmp_path):
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="cancelled"):
        _run_cancellable_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            log_path=Path(tmp_path) / "monai.log",
            timeout_s=20,
            is_cancelled=lambda: time.monotonic() - started > 0.5,
        )
    assert time.monotonic() - started < 7


def test_threshold_test_backend_rejects_nonfinite_and_reversed_bounds(tmp_path):
    input_path = tmp_path / "volume.npy"
    np.save(input_path, np.zeros((3, 6, 8), dtype=np.float32), allow_pickle=False)
    engine = InferenceEngine(tmp_path / "models")
    for parameters in ({"lower": float("nan"), "upper": 10}, {"lower": 20, "upper": 10}):
        with pytest.raises(ValueError, match="Threshold"):
            engine.run_test_threshold(
                model_id="pipeline_test_threshold",
                input_path=str(input_path),
                output_dir=str(tmp_path / "results"),
                geometry=_geometry(),
                parameters=parameters,
            )


def test_spleen_bundle_stages_npz_input_as_nifti(tmp_path, monkeypatch):
    """MedView exports .npz, which `monai.bundle`'s ITK reader cannot open.

    The spleen adapter used to pass the .npz straight through, so the bundle
    failed to load the image and no segmentation was produced. It must stage a
    NIfTI file (as the catalogue CT bundles already did) and hand *that* path to
    the CLI.
    """
    pytest.importorskip("SimpleITK")
    import json

    from ai_service.engine import inference_engine as engine_module
    from ai_service.imaging.volume_io import save_volume_npz

    # Non-unit, anisotropic spacing: it must survive the NPZ -> NIfTI staging.
    geometry = _geometry(origin_xyz_mm=[10.0, 20.0, 30.0], spacing_zyx_mm=[2.0, 1.5, 0.8])
    volume = np.zeros((3, 6, 8), dtype=np.float32)
    volume[1, 2:4, 3:6] = 120.0
    input_path = tmp_path / "input_volume.npz"
    save_volume_npz(input_path, volume, {
        "spacing_zyx_mm": geometry["spacing_zyx_mm"],
        "origin_xyz_mm": geometry["origin_xyz_mm"],
        "direction": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    })
    assert input_path.suffix == ".npz"

    models_dir = tmp_path / "models"
    bundle_dir = models_dir / "spleen_ct_segmentation"
    configs_dir = bundle_dir / "configs"
    configs_dir.mkdir(parents=True)
    (configs_dir / "inference.json").write_text(json.dumps({
        "load_pretrain": True,
        "initialize": ["load checkpoint"],
        "run": ["evaluator.run"],
        "checkpointloader": {"load_path": "models/model.pt"},
        "output_postfix": "trans",
        "output_ext": ".nii.gz",
    }), encoding="utf-8")
    checkpoint = bundle_dir / "models" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fake checkpoint; the CLI is mocked")

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "monai", None)
    monkeypatch.setattr(engine_module, "_torch_cuda_available_in_subprocess", lambda: False)

    captured = {}

    def fake_bundle_cli(command, *, log_path, timeout_s, is_cancelled=None, progress=None):
        captured["command"] = list(command)

        def value(name):
            return command[command.index(name) + 1]

        datalist = json.loads(value("--datalist"))
        captured["datalist"] = datalist
        assert len(datalist) == 1
        staged = Path(datalist[0])
        # The CLI must never be handed the NPZ the viewer produced.
        assert staged.suffix != ".npz", staged
        assert staged.name.endswith(".nii.gz"), staged
        assert staged.is_file(), "staged NIfTI must exist before the child starts"

        import SimpleITK as sitk
        img = sitk.ReadImage(str(staged))
        assert img.GetSize() == (8, 6, 3)          # x,y,z of a (3,6,8) volume
        assert img.GetSpacing() == pytest.approx((0.8, 1.5, 2.0))   # x,y,z from spacing_zyx
        assert img.GetOrigin() == pytest.approx((10.0, 20.0, 30.0))

        raw_output_dir = Path(value("--output_dir"))
        out = raw_output_dir / f"{staged.name[:-len('.nii.gz')]}_trans.nii.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.zeros(volume.shape, dtype=np.uint8)
        arr[1, 2:4, 3:6] = 1          # a plausible spleen, not all-foreground
        mask = sitk.GetImageFromArray(arr)
        mask.CopyInformation(img)
        sitk.WriteImage(mask, str(out))
        return 0, []

    monkeypatch.setattr(engine_module, "_run_cancellable_subprocess", fake_bundle_cli)

    engine = engine_module.InferenceEngine(models_dir)
    result = engine.run_bundle(
        model_id="spleen_ct_segmentation",
        bundle_id="spleen_ct_segmentation",
        input_path=str(input_path),
        output_dir=str(tmp_path / "job"),
        geometry=geometry,
        device="cpu",
    )

    assert captured["datalist"], "the bundle CLI was not invoked"
    assert Path(result.mask_path).is_file()


def test_spleen_bundle_refuses_to_run_when_nifti_staging_is_impossible(tmp_path, monkeypatch):
    """No SimpleITK means no NIfTI: fail with the fix, not a bundle crash."""
    import json

    from ai_service.engine import inference_engine as engine_module
    from ai_service.imaging.volume_io import save_volume_npz

    geometry = _geometry()
    input_path = tmp_path / "input_volume.npz"
    save_volume_npz(input_path, np.zeros((3, 6, 8), dtype=np.float32), {
        "spacing_zyx_mm": geometry["spacing_zyx_mm"],
        "origin_xyz_mm": geometry["origin_xyz_mm"],
        "direction": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    })

    models_dir = tmp_path / "models"
    configs_dir = models_dir / "spleen_ct_segmentation" / "configs"
    configs_dir.mkdir(parents=True)
    (configs_dir / "inference.json").write_text(json.dumps({
        "load_pretrain": True, "initialize": ["x"], "run": ["y"],
        "checkpointloader": {"load_path": "models/model.pt"},
        "output_postfix": "trans", "output_ext": ".nii.gz",
    }), encoding="utf-8")
    ckpt = models_dir / "spleen_ct_segmentation" / "models" / "model.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x")

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "monai", None)
    monkeypatch.setattr(engine_module, "_torch_cuda_available_in_subprocess", lambda: False)
    # save_volume_nifti falls back to .npz when SimpleITK is missing.
    from ai_service.imaging import volume_io as volume_io_module

    monkeypatch.setattr(
        volume_io_module, "save_volume_nifti",
        lambda path, vol, **kw: save_volume_npz(Path(path).with_suffix(".npz"), vol, {}),
    )
    called = []
    monkeypatch.setattr(engine_module, "_run_cancellable_subprocess",
                        lambda *a, **k: (called.append(True), (0, []))[1])

    engine = engine_module.InferenceEngine(models_dir)
    with pytest.raises(RuntimeError, match="SimpleITK"):
        engine.run_bundle(
            model_id="spleen_ct_segmentation",
            bundle_id="spleen_ct_segmentation",
            input_path=str(input_path),
            output_dir=str(tmp_path / "job"),
            geometry=geometry,
            device="cpu",
        )
    assert not called, "the bundle CLI must not start without a NIfTI input"
