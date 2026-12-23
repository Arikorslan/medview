# MedView Local AI Service (MONAI + TotalSegmentator)

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

The independent AI inference service runs as a separate process from the PySide6 GUI and communicates over the local `/api/v1` HTTP API. MONAI bundle support is already scaffolded; TotalSegmentator is an optional, separate backend. AI outputs are candidate masks for review, not diagnoses.

## Architecture

- `medview/` — viewer, segmentation UI, AI client/service manager.
- `ai_service/` — FastAPI service, model registry, job manager and inference backends.
- `shared/ai_protocol/` — request/response contracts.
- `scripts/ai/` — separate AI environment and model-bundle setup helpers.

The GUI hands off a 3D volume (NIfTI where possible, otherwise NPZ) plus a geometry manifest. Jobs run off the GUI thread. Masks return with a JSON provenance sidecar; the user confirms import and can edit the result.

## API (v1)

- `GET /api/v1/health`
- `GET /api/v1/system` — device, PyTorch, MONAI and TotalSegmentator versions/availability
- `GET /api/v1/models`
- `POST /api/v1/models/{id}/load`
- `POST /api/v1/models/{id}/unload`
- `POST /api/v1/models/{id}/install` — registered MONAI bundles only
- `POST /api/v1/jobs` — submit inference
- `GET /api/v1/jobs/{id}`
- `POST /api/v1/jobs/{id}/cancel`
- `GET /api/v1/jobs/{id}/result`
- `WS /api/v1/ws/jobs/{id}` — progress stream (the GUI currently polls status)

The service binds to `127.0.0.1` by default. If `MEDVIEW_AI_TOKEN` is set, HTTP requests require `X-MedView-AI-Token` (otherwise HTTP 401); WebSocket accepts that header or `?token=` (rejected connections close with code 4401). `/health` remains public for readiness checks.

When started from the GUI, MedView prefers `.venv-ai` or `MEDVIEW_AI_PYTHON`; otherwise it uses the current Python interpreter. Install optional model runtimes into the same Python environment that starts the service.

## Models currently registered

| Model ID | Backend | Input | Install state |
|---|---|---|---|
| `pipeline_test_threshold` | built-in test utility | 3D volume | available; **not AI** |
| `spleen_ct_segmentation` | MONAI bundle | single-channel CT | bundle must be downloaded |
| `totalsegmentator_total` | TotalSegmentator | single 3D CT | optional Python package; task weights may download on first run |
| `totalsegmentator_total_mr` | TotalSegmentator | single 3D MR | optional Python package; task weights may download on first run |

The TotalSegmentator entries use upstream task `total` or `total_mr`; CT/MR mismatch is rejected when modality is present. The label map is read from the installed package/task metadata, not copied into MedView. Other TotalSegmentator tasks can be added after their modality, license, output and import behavior are reviewed.

The MONAI registry currently includes the spleen bundle target. Bundle configs and labels remain authoritative; support for a named bundle does not mean its weights are installed or that every bundle's workflow has been validated with MedView.

## Setup

### GUI environment

```bash
python -m pip install -r requirements.txt
python run.py
```

### Separate AI environment (recommended)

The default script installs the service dependencies, SimpleITK, a selected PyTorch build and MONAI. TotalSegmentator is deliberately optional because it adds nnU-Net dependencies and downloads its model weights separately.

**Install both MONAI and TotalSegmentator:**

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
```

- Windows CMD: `scripts\ai\setup_ai_env_windows.cmd --torch cuda121 --with-totalsegmentator`
- Windows PowerShell: `powershell -ExecutionPolicy Bypass -File .\scripts\ai\setup_ai_env_windows.ps1 -Torch cuda121 -WithTotalSegmentator`
- CPU-only: `python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cpu --with-totalsegmentator`

If `.venv-ai` already exists, activate it and install with `python -m pip install TotalSegmentator`, then restart the service. Verify the selected environment with `python scripts/ai/check_gpu.py` and the AI tab's service status. If installation changes the PyTorch build, verify CUDA again and reinstall the matching PyTorch wheel as needed.

Start the service:

```bash
.venv-ai/bin/python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765
# Windows: .venv-ai\Scripts\python.exe scripts\ai\start_ai_service.py --host 127.0.0.1 --port 8765
```

### Install the MONAI spleen bundle

In the AI environment:

```bash
.venv-ai/bin/python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
```

The GUI can also download this registered MONAI bundle. The TotalSegmentator package is installed with pip, not with the MONAI-bundle install button; upstream model weights are fetched on first inference.

## TotalSegmentator runtime, output and privacy

- MedView runs the upstream CLI as a child process using the AI service's own Python interpreter. This allows job cancellation to terminate inference; output and logs are kept under that job's results directory.
- The service uses `--ml` to request a single multilabel NIfTI file. It validates label IDs against the installed task map and restores output to the input physical grid with nearest-neighbor resampling if needed.
- The GUI's **Fast mode** checkbox is available for TotalSegmentator only. It selects the upstream lower-resolution mode; it is off by default. CPU inference can be slow, especially at the default resolution. Optional API parameters are `fast` (boolean), `roi_subset` (list of task class names) and `nr_thr_saving` (1–16).
- For non-NIfTI 3D inputs, the service stages a NIfTI copy using SimpleITK. It never invokes a shell with user-supplied arguments.
- TotalSegmentator's upstream package enables anonymous usage statistics by default. MedView creates a service-owned config under `<models_dir>/_totalsegmentator` and disables that setting by default. To explicitly opt in, set `MEDVIEW_AI_TOTALSEG_USAGE_STATS=1` in the service environment before starting it. MedView does not send the image volume to the statistics endpoint.
- Model weights may be downloaded from upstream on first use; plan for network access and disk space. The download itself is distinct from inference.

## Geometry and volume handoff

The viewer exports the current volume to NIfTI when SimpleITK is available, otherwise NPZ, plus a JSON manifest (`medview/ai/volume_export.py`). The manifest includes `shape_zyx`, spacing/origin, axis directions, modality, rescale values and pseudonymous DICOM UID fingerprints (not patient name/ID). The service checks input shape against the manifest, and TotalSegmentator checks task modality and output geometry before returning a mask.

The viewer imports a mask only after user confirmation. Upstream labels are applied to segment names when available; imported AI masks are marked `AUTOMATIC` in provenance and remain editable.

## Safety and validation notes

- TotalSegmentator's upstream project states that it is not a medical device and is not intended for clinical use. MedView likewise treats all model output as a candidate for human review; this integration is not clinically validated.
- The development threshold pipeline is not AI and must not be used for clinical decisions.
- MONAI bundle preprocessing, output semantics and licenses are bundle-specific. Do not infer them from the model name.
- Tests use synthetic volumes and a fake TotalSegmentator CLI to verify routing, geometry, labels, telemetry defaults and cancellation. MONAI, PyTorch, TotalSegmentator and real weights are not installed in the development sandbox, so real-model inference still needs validation in the target AI environment.
- Full MR multi-sequence bundles (for example, models requiring four aligned MRI channels) are not exposed through the current single-volume UI.

### MONAI catalog download controls

The segmentation AI panel lists additional MONAI Model Zoo bundles and provides
an activity indicator while the service downloads a selected bundle. MONAI's
bundle download API does not report byte progress to this UI, so the bar is
indeterminate, not an estimated percentage. A successful download refreshes the
model list without restarting the service. Failed downloads are staged in a
temporary directory and are not installed as complete bundles. The app code
update itself requires launching the updated app/service once.

Important: the seven newly catalogued bundles are **download only**. The app
intentionally blocks loading and inference until model-specific adapters for
input channels, pretrained checkpoint initialization, output labels and spatial
geometry have been implemented and tested. BraTS in particular needs four
co-registered MRI sequences; VISTA-3D has additional interaction requirements.
The spleen bundle remains the existing supported MONAI inference workflow.
Download availability does not imply that a model is clinically validated.

### Experimental GPU testing for the five download-only CT bundles

The five CT bundles now have explicit launch adapters that execute the bundle's
own MONAI `initialize`/`run` workflow in an isolated child process, pass one
volume through the bundle's configured preprocessing/inverse transforms, route
labels from bundle metadata, and accept output only from that job's fresh output
directory. This code is **experimental**, not a completed model-validation
claim. The catalog's `medview_inference_ready` flags remain false by default.

To test these five bundles, install/start the AI service in an environment with
a CUDA-enabled PyTorch build. In the AI panel, check **Allow experimental MONAI
bundle testing (unvalidated)** and accept the warning. This switches the local
service process into experimental mode without using a terminal. The switch is
in-memory and defaults off whenever the service restarts. An optional advanced
way to set it at service startup is `MEDVIEW_AI_ALLOW_UNVERIFIED_BUNDLE_INFERENCE=1`.

This opt-in bypasses the download-only load/inference block for these five
models only; it does not mark them validated. `multi_organ_segmentation` and
`pancreas_ct_dints_segmentation` currently require CUDA because their supplied
DiNTS config maps architecture weights directly to CUDA. `auto` selects the
service environment's CUDA device when available; an explicit CUDA request fails
closed if PyTorch cannot see it. Always begin with a non-clinical test volume,
inspect the per-job `*_monai_cli.log`, verify output label IDs, compare all
orthogonal slices against the source, and confirm shape/spacing/origin/direction.
The service keeps the generated candidate mask separate; no source mask is
modified.

Uncheck the experimental switch after testing. Do not use the opt-in for
clinical decisions. Bundle licenses, preprocessing assumptions and intended-use
restrictions remain applicable. A successful test on one GPU/runtime does not
certify the other bundles or other runtime versions.
