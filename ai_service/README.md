# `ai_service` (Local MedView AI Service)

Local FastAPI service for inference, running separately from the Qt GUI. Heavy runtime imports (PyTorch, MONAI, TotalSegmentator) are optional/lazy so the base service and threshold pipeline can start without them.

## Structure

- `main.py` — FastAPI app, auth/CORS and route registration.
- `config.py` — service config (host/port/models/data/job limits). Environment variables use the `MEDVIEW_AI_` prefix.
- `api/routes/` — health, system, models, jobs and WebSocket endpoints.
- `engine/` — inference engine plus the isolated, cancellable TotalSegmentator child-process runner.
- `jobs/` — in-memory background job manager and cancellation state.
- `models/` — model registry and lazy optional-runtime discovery.
- `imaging/` — volume and mask IO.
- `tests/` — service, IO, bundle-route and mocked TotalSegmentator tests.

## API (default)

Base: `http://127.0.0.1:8765/api/v1`

- `GET /health`
- `GET /system` — device and optional AI-runtime versions
- `GET /models`
- `POST /models/{id}/install` — registered MONAI bundles only
- `POST /jobs`
- `GET /jobs/{id}`
- `POST /jobs/{id}/cancel`
- `GET /jobs/{id}/result`

## Backends

- **MONAI bundles:** `backend="monai_bundle"`; `bundle_id` points to a local bundle directory. `InferenceEngine.run_bundle()` uses bundle config/metadata and supports bundle-specific adapters. Currently the registry includes the spleen CT target; actual weights must be installed and tested in the target environment.
- **TotalSegmentator:** `backend="totalsegmentator"`; registered tasks are `total` (CT) and `total_mr` (MR). The optional package is installed in the service Python environment; upstream downloads weights on first use. MedView runs its CLI in a child process, emits one multilabel NIfTI, validates the task label map and restores physical geometry when necessary. The AI job cancel endpoint terminates the child process.
- **Threshold test:** `backend="threshold"`; development-only utility, not a medical AI model.

The registry's `installed` field means a MONAI bundle directory exists or, for TotalSegmentator, the Python package is importable. It does not assert that upstream model weights are already downloaded.

## Optional TotalSegmentator setup

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
```

Use `--torch cpu` for CPU-only setup. Alternatively, install `TotalSegmentator` with pip inside the same environment that runs `start_ai_service.py`, then restart the service. Do not use the MONAI bundle install endpoint for TotalSegmentator.

MedView stores the upstream config/weights in `<models_dir>/_totalsegmentator` and disables upstream anonymous usage statistics by default. Set `MEDVIEW_AI_TOTALSEG_USAGE_STATS=1` to opt in. See [AI Service Guide](../docs/AI_SERVICE.md) for the GUI workflow, privacy details and safety limitations.

## Add a new MONAI bundle

1. Verify the bundle name, license, input requirements, transforms and output semantics against official bundle metadata/docs.
2. Install it into the service models directory.
3. Add a `ModelRecord` in `models/model_registry.py` and a bundle adapter when needed.
4. Test using a compatible real volume in the target AI environment; synthetic service tests do not establish model validity.

Do not guess clinical labels or assume every bundle accepts the viewer's single-volume input format.
