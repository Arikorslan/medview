import time
import numpy as np
import sys
from pathlib import Path
from fastapi.testclient import TestClient

from ai_service.main import create_app
from ai_service.config import load_config
from medview.ai.volume_export import export_volume_for_ai


class FakeImage:
    modality = "CT"
    patient_id = "P1"
    study_uid = "1.2.3"
    series_uid = "1.2.3.4"
    sop_instance_uid = "1.2.3.4.5"
    slope = 1.0
    intercept = 0.0

    class D:
        FrameOfReferenceUID = "1.2.840.10008"

    dataset = D()


class FakeGeom:
    spacing_slice = 2.0
    spacing_row = 1.0
    spacing_col = 1.0
    origin = (0.0, 0.0, 0.0)
    row_dir = (1.0, 0.0, 0.0)
    col_dir = (0.0, 1.0, 0.0)
    slice_dir = (0.0, 0.0, 1.0)
    orientation_label = "Axial"


def _export_synthetic(tmp_path: Path):
    vol = np.zeros((8, 16, 16), dtype=np.float32)
    vol[2:6, 4:10, 4:10] = 200.0
    images = []
    for i in range(8):
        im = FakeImage()
        im.sop_instance_uid = f"1.2.3.4.{i}"
        images.append(im)
    export = export_volume_for_ai(vol, images, FakeGeom(), tmp_path / "export")
    return vol, export


def test_models_directory_defaults_under_data_dir_and_respects_override(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "service-data"
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MEDVIEW_AI_MODELS_DIR", raising=False)
    assert load_config().models_dir == (data_dir / "models").resolve()

    custom_dir = tmp_path / "custom-models"
    monkeypatch.setenv("MEDVIEW_AI_MODELS_DIR", str(custom_dir))
    assert load_config().models_dir == custom_dir.resolve()


def test_health_and_models(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    app = create_app()
    client = TestClient(app)

    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.get("/api/v1/system")
    assert r.status_code == 200
    assert "gpu" in r.json()

    r = client.get("/api/v1/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["models"]]
    assert "pipeline_test_threshold" in ids
    assert "spleen_ct_segmentation" in ids
    assert "totalsegmentator_total" in ids
    assert "totalsegmentator_total_mr" in ids
    records = {m["id"]: m for m in r.json()["models"]}
    assert records["totalsegmentator_total"]["backend"] == "totalsegmentator"
    assert records["totalsegmentator_total"]["task_id"] == "total"


def test_threshold_job_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    vol, export = _export_synthetic(tmp_path)
    app = create_app()
    client = TestClient(app)

    payload = {
        "model_id": "pipeline_test_threshold",
        "input_path": export["input_path"],
        "geometry": export["geometry"],
        "device": "cpu",
        "parameters": {"threshold": 100.0, "label_value": 1},
    }
    r = client.post("/api/v1/jobs", json=payload)
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    for _ in range(50):
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)

    assert job["status"] == "completed", job
    res = client.get(f"/api/v1/jobs/{job_id}/result")
    assert res.status_code == 200
    mask_path = Path(res.json()["mask_path"])
    assert mask_path.exists()
    mask = np.load(mask_path, allow_pickle=False)["volume"]
    assert mask.shape == vol.shape
    assert int((mask > 0).sum()) == 4 * 6 * 6  # 4 slices * 6x6 region


def test_manifest_shape_mismatch_rejected(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    vol, export = _export_synthetic(tmp_path)
    bad_geom = dict(export["geometry"])
    bad_geom["shape_zyx"] = [99, 16, 16]
    app = create_app()
    client = TestClient(app)
    payload = {
        "model_id": "pipeline_test_threshold",
        "input_path": export["input_path"],
        "geometry": bad_geom,
        "device": "cpu",
        "parameters": {"threshold": 100.0},
    }
    r = client.post("/api/v1/jobs", json=payload)
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    for _ in range(50):
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert job["status"] == "failed"
    assert "shape" in (job.get("error") or "").lower()


def test_install_bundle_without_monai_reports_clear_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    # Simulate an AI environment without MONAI. Relying on it being absent makes
    # the test order-dependent and, when MONAI is present, turns it into a real
    # network download of the bundle.
    monkeypatch.setitem(sys.modules, "monai", None)
    monkeypatch.setitem(sys.modules, "monai.bundle", None)
    app = create_app()
    client = TestClient(app)
    r = client.post("/api/v1/models/spleen_ct_segmentation/install")
    assert r.status_code in (400, 500)
    detail = r.json().get("detail", "")
    assert "monai" in detail.lower() or "bundle" in detail.lower()


def test_totalsegmentator_install_route_explains_environment_install(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    app = create_app()
    client = TestClient(app)

    response = client.post("/api/v1/models/totalsegmentator_total/install")
    assert response.status_code == 400
    assert "AI-service environment" in response.json().get("detail", "")


def test_npy_input_is_supported_by_the_api_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    vol, export = _export_synthetic(tmp_path)
    input_path = tmp_path / "input_volume.npy"
    np.save(input_path, vol, allow_pickle=False)

    app = create_app()
    client = TestClient(app)
    payload = {
        "model_id": "pipeline_test_threshold",
        "input_path": str(input_path),
        "geometry": export["geometry"],
        "device": "cpu",
        "parameters": {"lower": 100.0, "upper": 300.0},
    }
    response = client.post("/api/v1/jobs", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    for _ in range(50):
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    result = client.get(f"/api/v1/jobs/{job_id}/result").json()
    with np.load(result["mask_path"], allow_pickle=False) as data:
        assert int(np.count_nonzero(data["volume"])) == 4 * 6 * 6


def test_jobs_api_rejects_malformed_geometry_before_accepting_job(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    _vol, export = _export_synthetic(tmp_path)
    app = create_app()
    client = TestClient(app)
    bad_geometry = dict(export["geometry"])
    bad_geometry["shape_zyx"] = [8, 16]
    response = client.post("/api/v1/jobs", json={
        "model_id": "pipeline_test_threshold",
        "input_path": export["input_path"],
        "geometry": bad_geometry,
        "device": "cpu",
        "parameters": {},
    })
    assert response.status_code == 422, response.text


def test_invalid_input_size_environment_value_keeps_default_guard(monkeypatch):
    from ai_service.api.routes.jobs import _DEFAULT_MAX_INPUT_BYTES, _max_input_bytes

    monkeypatch.setenv("MEDVIEW_AI_MAX_INPUT_BYTES", "not-an-integer")
    assert _max_input_bytes() == _DEFAULT_MAX_INPUT_BYTES
    monkeypatch.setenv("MEDVIEW_AI_MAX_INPUT_BYTES", "0")
    assert _max_input_bytes() == _DEFAULT_MAX_INPUT_BYTES
    monkeypatch.setenv("MEDVIEW_AI_MAX_INPUT_BYTES", "1234")
    assert _max_input_bytes() == 1234


def test_threshold_alias_param(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "data"))
    vol, export = _export_synthetic(tmp_path)
    # Make values that would be excluded by default upper=400 but included by threshold alias.
    vol2 = np.zeros((8, 16, 16), dtype=np.float32)
    vol2[2:6, 4:10, 4:10] = 500.0
    from medview.ai.volume_export import export_volume_for_ai
    export2 = export_volume_for_ai(vol2, [FakeImage() for _ in range(8)], FakeGeom(), tmp_path / "export2")
    app = create_app()
    client = TestClient(app)
    payload = {
        "model_id": "pipeline_test_threshold",
        "input_path": export2["input_path"],
        "geometry": export2["geometry"],
        "device": "cpu",
        "parameters": {"threshold": 100.0},
    }
    r = client.post("/api/v1/jobs", json=payload)
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    for _ in range(50):
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert job["status"] == "completed"
    res = client.get(f"/api/v1/jobs/{job_id}/result").json()
    mask = np.load(res["mask_path"], allow_pickle=False)["volume"]
    assert int((mask > 0).sum()) == 4 * 6 * 6
