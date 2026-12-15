# `ai_service` (Local MedView AI Service)

Local FastAPI service for AI segmentation/inference. Runs as a **separate process** from the Qt GUI.

## Structure

- `main.py` — FastAPI app, CORS, route registration.
- `config.py` — service config (host/port/models_dir/data_dir/job limits). Env vars prefixed with `MEDVIEW_AI_`.
- `api/routes/` — REST/WS endpoints (`health`, `system`, `models`, `jobs`, `ws`).
- `engine/` — device detection and inference execution.
- `jobs/` — in-memory job manager (background execution, progress, cancellation).
- `models/` — model registry and bundle adapters.
- `imaging/` — volume/mask IO.
- `tests/` — smoke tests.

## API (default)

Base: `http://127.0.0.1:8009/api/v1`

- `GET /health`
- `GET /system`
- `GET /models`
- `POST /models/{id}/install`
- `POST /jobs`
- `GET /jobs/{id}`
- `GET /jobs/{id}/result`

## Add a new MONAI bundle

1. Install bundle into `data/models/<bundle_name>` (use `scripts/ai/install_ai_model_bundle.py`).
2. Add a `ModelRecord` in `models/model_registry.py`.
3. Add an adapter in `models/adapters/` (recommended).
4. Wire adapter in `engine/inference_engine.py`.
5. Test with a real compatible volume.

See also:
- [AI Service Guide](../docs/AI_SERVICE.md)
- [Developer Guide](../docs/DEVELOPER_GUIDE.md)
