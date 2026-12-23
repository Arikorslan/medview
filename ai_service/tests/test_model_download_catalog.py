"""Model catalog/download state without network or unverified inference."""
import sys
import types
from pathlib import Path
from fastapi.testclient import TestClient
from ai_service.main import create_app
from ai_service.models.model_registry import ModelRegistry


def test_removed_monai_models_are_not_restored_from_old_local_registry(tmp_path):
    registry_path = tmp_path / 'registry.json'
    registry_path.write_text('{"models": ['
        '{"id": "vista3d"}, {"id": "brats_mri_segmentation"}, '
        '{"id": "wholeBody_ct_segmentation", "bundle_id": "wholeBody_ct_segmentation"}]}'
    )
    registry = ModelRegistry(tmp_path / 'models', registry_path)
    registry.load()
    for model_id in ('vista3d', 'brats_mri_segmentation', 'wholeBody_ct_segmentation'):
        assert registry.get(model_id) is None
    assert registry.get('spleen_ct_segmentation') is not None


def test_catalog_download_is_atomic_and_adapter_status_is_honest(tmp_path, monkeypatch):
    monkeypatch.setenv('MEDVIEW_AI_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.delenv('MEDVIEW_AI_ALLOW_UNVERIFIED_BUNDLE_INFERENCE', raising=False)
    fake_monai=types.ModuleType('monai'); fake_bundle=types.ModuleType('monai.bundle')
    fake_monai.bundle=fake_bundle
    monkeypatch.setitem(sys.modules, 'monai', fake_monai)
    monkeypatch.setitem(sys.modules, 'monai.bundle', fake_bundle)
    app=create_app(); client=TestClient(app)
    model='spleen_ct_segmentation'
    records={v['id']:v for v in client.get('/api/v1/models').json()['models']}
    assert model in records
    removed = {
        'multi_organ_segmentation', 'swin_unetr_btcv_segmentation',
        'wholeBody_ct_segmentation', 'pancreas_ct_dints_segmentation',
        'pediatric_abdominal_ct_segmentation', 'vista3d', 'brats_mri_segmentation',
    }
    assert not removed & records.keys()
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
    assert client.post(f'/api/v1/models/{model}/load').status_code == 200
    # Removed MONAI bundles stay unavailable even after a successful install.
    assert client.post('/api/v1/models/wholeBody_ct_segmentation/load').status_code == 404
    ids={v['id'] for v in client.get('/api/v1/models').json()['models']}
    assert 'spleen_ct_segmentation' in ids
    assert not removed & ids
    assert {'totalsegmentator_total', 'totalsegmentator_total_mr'} <= ids
