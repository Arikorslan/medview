# MedView Local AI Service (MONAI)

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

This is the **independent** local AI inference service for MedView. It runs as a separate process from the PySide6 GUI and communicates over localhost HTTP (`/api/v1`).

## Why a separate service

- Keeps MONAI/PyTorch/CUDA dependencies isolated from the GUI environment.
- Prevents AI inference from freezing the viewer UI.
- Allows the GUI to start/stop/monitor the service and show job progress.
- Keeps segmentation ownership in the viewer: AI returns **candidate masks** that the user reviews/edits/approves before use.

## Architecture (current scaffold)

- `medview/` — PySide6 GUI (viewer, MPR, segmentation UI, AI client/manager).
- `ai_service/` — FastAPI service (health/system/models/jobs, threaded job manager, inference engine).
- `shared/ai_protocol/` — Pydantic request/response contracts.
- `scripts/` — start/stop/check helpers.

## API (v1)

- `GET /api/v1/health`
- `GET /api/v1/system` (GPU/torch/MONAI availability)
- `GET /api/v1/models`
- `POST /api/v1/models/{id}/load`
- `POST /api/v1/models/{id}/unload`
- `POST /api/v1/models/{id}/install` (best-effort MONAI bundle download; only for registered bundle IDs)
- `POST /api/v1/jobs` (submit inference job)
- `GET /api/v1/jobs/{id}`
- `POST /api/v1/jobs/{id}/cancel`
- `GET /api/v1/jobs/{id}/result`
- `WS /api/v1/ws/jobs/{id}` (progress stream)

The service binds to `127.0.0.1` by default. If `MEDVIEW_AI_TOKEN` is set, requests must include `X-MedView-AI-Token` (missing/wrong token → HTTP 401). The WebSocket stream accepts the token either as the same header or as a `?token=` query parameter (rejected connections close with code 4401). `GET /api/v1/health` is always reachable without a token.

When started from the GUI, MedView will prefer `.venv-ai` (if present in the project root) or the `MEDVIEW_AI_PYTHON` environment variable; otherwise it uses the current Python interpreter.

## Volume handoff contract

The viewer exports the current 3D volume to a file (NPZ; NIfTI when SimpleITK is available) plus a JSON geometry manifest (`medview/ai/volume_export.py`).

Geometry manifest includes:
- `shape_zyx`, `spacing_zyx_mm`, `origin_xyz_mm`
- direction cosines (`row_dir_xyz`, `col_dir_xyz`, `slice_dir_xyz`)
- `space` (LPS), orientation label
- UIDs (`study/series/frame_of_reference/source SOP UIDs`)
- rescale slope/intercept/modality

The service validates input shape against the manifest before inference and saves a mask + metadata sidecar. The viewer imports the mask only after user confirmation and keeps it editable.

## Running locally (development)

### 1. GUI environment (existing)
```bash
python -m pip install -r requirements.txt
python run.py
```

### 2. AI service environment (separate, recommended)

The easiest way is the setup script, which creates a dedicated `.venv-ai` and installs the AI service dependencies + PyTorch + MONAI + SimpleITK.

**Windows (RTX 4050 / NVIDIA CUDA — recommended default):**
```bat
scripts\ai\setup_ai_env_windows.cmd
```
Or PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\ai\setup_ai_env_windows.ps1 -Torch cuda121
```

**CPU-only (no NVIDIA GPU):**
```bat
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cpu
```

**Linux/macOS:**
```bash
./scripts/ai/setup_ai_env.sh
# or: python3 scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121
```

**Manual install (if you prefer):**
```bash
python -m venv .venv-ai
# activate the venv, then:
python -m pip install -U pip
python -m pip install -r ai_service/requirements.txt
python -m pip install SimpleITK
# Install PyTorch matching your machine (pick ONE):
#   CUDA 12.1 (common for RTX 40-series):
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#   CPU only:
# python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -U monai
```

Check status:
```bash
python scripts/ai/check_gpu.py
```

Start the service:
```bash
python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765
```

Stop:
```bash
python scripts/ai/stop_ai_service.py
```

## Built-in models / current status

- `pipeline_test_threshold` — **dev-only** non-AI threshold pipeline used to validate the full GUI↔service↔mask-import workflow. It is not a clinical model.
- `spleen_ct_segmentation` — MONAI bundle target (bundle id `spleen_ct_segmentation`). **Not installed by default**.

To install the spleen bundle (in the activated AI env, with MONAI installed):
```bash
python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
```
Or from the GUI: Segmentation > AI tab > select `spleen_ct_segmentation` > **Install Selected Bundle**.

Verify the bundle downloaded into the service models directory (default: `%USERPROFILE%\.medview_ai\models\spleen_ct_segmentation\` on Windows, or `~/.medview_ai/models/spleen_ct_segmentation/` on Linux/mac) and that its config/label mapping comes from the official MONAI bundle metadata (do not guess). You can see the active models directory in the app via **AI Service > Check AI Service Status** or the AI tab log.

## GUI usage (AI tab in Segmentation)

1. Open a CT series and open **Segmentation**.
2. Go to the **AI** tab.
3. Click **Start Service** (or start it manually with `scripts/ai/start_ai_service.py`).
4. Click **Refresh Models**, select a model, and (optionally) **Load Selected Model**.
5. Click **Run AI Segmentation**. The job runs in the background (GUI stays responsive).
6. When complete, click **Import Result to Mask**. The mask is imported only after confirmation and remains editable.

## Safety / validation notes

- AI outputs are candidate segmentations and require human review.
- The service validates volume shape against the geometry manifest before producing results.
- Do not use the dev threshold pipeline for clinical decisions.
- Real MONAI model names/configs/labels must come from official bundle metadata/config; this repo does not invent bundle weights.
- GPU/CPU behavior, MONAI bundle compatibility, and real DICOM/NIfTI round-trips must be validated on the target machine.

## Known limitations (this environment)

- MONAI/PyTorch/SimpleITK may not be installed in this sandbox; only the threshold pipeline was smoke-tested here.
- No real spleen CT bundle was downloaded/validated in this environment.
- NIfTI export uses SimpleITK when available; otherwise NPZ is used for the local service handoff.
- WebSocket progress is available, but the GUI currently polls job status.
