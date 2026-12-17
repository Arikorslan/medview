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
    bundle_dir = models_dir / "spleen_ct_segmentation"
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
        model_id="spleen_ct_segmentation",
        bundle_id="spleen_ct_segmentation",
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
