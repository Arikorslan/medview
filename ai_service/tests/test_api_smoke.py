import os
import time
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from ai_service.main import create_app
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
    app = create_app()
    client = TestClient(app)
    r = client.post("/api/v1/models/spleen_ct_segmentation/install")
    # In this environment MONAI is not installed; endpoint should return a clear error.
    assert r.status_code in (400, 500)
    detail = r.json().get("detail", "")
    assert "monai" in detail.lower() or "bundle" in detail.lower()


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
