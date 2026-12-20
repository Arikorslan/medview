"""Model catalog/download state without network or unverified inference."""
import sys
import types
from pathlib import Path
from fastapi.testclient import TestClient
from ai_service.main import create_app


def test_catalog_download_is_atomic_and_runnable_status_is_honest(tmp_path, monkeypatch):
    monkeypatch.setenv('MEDVIEW_AI_DATA_DIR', str(tmp_path / 'data'))
    fake_monai=types.ModuleType('monai'); fake_bundle=types.ModuleType('monai.bundle')
    fake_monai.bundle=fake_bundle
    monkeypatch.setitem(sys.modules, 'monai', fake_monai)
    monkeypatch.setitem(sys.modules, 'monai.bundle', fake_bundle)
    app=create_app(); client=TestClient(app)
    model='wholeBody_ct_segmentation'
    records={v['id']:v for v in client.get('/api/v1/models').json()['models']}
    assert records[model]['input_requirements']['medview_inference_ready'] is False
    def fail(*,name,bundle_dir):
        p=Path(bundle_dir)/name; p.mkdir(); (p/'partial').write_text('incomplete')
        raise RuntimeError('network interrupted')
    fake_bundle.download=fail
    assert client.post(f'/api/v1/models/{model}/install').status_code == 500
    assert not (app.state.config.models_dir / model).exists()
    assert not client.get(f'/api/v1/models/{model}').json()['installed']
    def download(*,name,bundle_dir):
        root=Path(bundle_dir)/name
        (root/'configs').mkdir(parents=True); (root/'models').mkdir()
        (root/'configs'/'metadata.json').write_text('{}')
        (root/'models'/'model.pt').write_bytes(b'fake weights')
    fake_bundle.download=download
    result=client.post(f'/api/v1/models/{model}/install')
    assert result.status_code == 200, result.text
    assert result.json()['installed'] is True
    assert client.get(f'/api/v1/models/{model}').json()['installed'] is True
    assert client.post(f'/api/v1/models/{model}/load').status_code == 400
    ids={v['id'] for v in client.get('/api/v1/models').json()['models']}
    assert {'vista3d','brats_mri_segmentation','swin_unetr_btcv_segmentation','multi_organ_segmentation','pancreas_ct_dints_segmentation','pediatric_abdominal_ct_segmentation'} <= ids
