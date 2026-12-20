# MedView Developer Guide

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [Responsiveness](RESPONSIVENESS.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

This guide explains the MedView codebase structure, runtime architecture, and how to extend it safely (including MONAI bundles and optional TotalSegmentator tasks in the local AI service).

> **Project status:** prototype/research/learning code. **Not for clinical diagnosis.**
> **AI status:** experimental/local inference workflow. AI outputs are candidate masks and must be reviewed by a human.

---

## 1) Quick orientation

MedView is a desktop DICOM viewer (PySide6) with:
- 2D DICOM viewing (W/L, pan/zoom, cine, measurements)
- MPR workstation (axial/coronal/sagittal, oblique support in engine)
- Segmentation workspace (manual/semi-auto tools, mask import/export, 3D preview window)
- PACS networking (pynetdicom; optional)
- Optional **local AI segmentation service** (FastAPI + MONAI/PyTorch and optional TotalSegmentator) that runs as a separate process

### Key principle (AI)
The AI service is **independent** from the GUI:
- separate process
- separate Python environment (`.venv-ai` recommended)
- local HTTP/WebSocket API
- file-based volume/mask handoff (NIfTI/NPZ + JSON geometry manifest)
- GUI never blocks on inference (background worker thread + polling)

---

## 2) Repository layout

```text
medview/                          # project root
  run.py                          # convenience launcher
  requirements.txt                # viewer dependencies
  README.md                       # user-facing overview
  .gitignore                      # ignores venvs/caches/build outputs

  docs/                           # documentation
    SETUP_ENVIRONMENT.md          # setup guide
    BUILD_NUITKA.md               # compile/build guide
    RESPONSIVENESS.md             # GUI worker-thread and stale-result conventions
    AI_SERVICE.md                 # AI service usage/setup
    DEVELOPER_GUIDE.md            # this file
    FEATURE_STATUS.md             # feature/limitation mapping

  scripts/                        # helper scripts
    README.md
    build/                        # Nuitka/Inno Setup build scripts
      build_windows_nuitka.cmd
      build_windows_nuitka.ps1
      build_linux_nuitka.sh
      installer_windows.iss
    ai/                           # AI env/service/bundle scripts
      setup_ai_env.py
      setup_ai_env_windows.cmd
      setup_ai_env_windows.ps1
      setup_ai_env.sh
      start_ai_service.py
      stop_ai_service.py
      check_gpu.py
      install_ai_model_bundle.py

  medview/                        # main Python package (GUI/viewer)
    app.py                        # QApplication startup / app icon
    main_window.py                # main UI, menus, tool wiring, PACS, AI service menu
    dicom_loader.py               # DICOM load/decode + pixel/WL pipeline
    series_model.py               # Patient/Study/Series grouping
    viewport.py                   # 2D viewport (QGraphicsView): render, pan/zoom/WL, measurements
    measurements.py               # measurement/ROI graphics items
    pacs.py                       # PACS C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE helpers
    localization.py               # body localization helpers
    segmentation_model.py         # segmentation data model used by UI
    label_store.py                # SQLite/CSV/XLSX slice-label store
    recent_files.py               # recent files/folders store
    icons.py                      # inline SVG icon generation (theme-aware)

    widgets/                      # dock panels and dialogs/windows
      study_browser.py            # study/series browser
      tools_panel.py              # tools/actions panel
      wl_panel.py                 # window/level panel
      metadata_panel.py           # DICOM tag table
      mpr_dialog.py               # legacy/simple MPR dialog
      mpr_workstation.py          # MPR workstation (current embedded tab)
      slicer3d_window.py          # 3D/MPR view window (mask/volume preview)
      segmentation_dialog.py      # segmentation workspace (large, central UI)
      pacs_dialog.py              # PACS UI
      body_localizer.py           # body localizer widget

    mpr/                          # MPR engine/geometry/reconstruction (data/logic layer)
      volume_geometry.py          # DICOM geometry -> volume/plane mapping (LPS)
      resampling.py               # resampling utilities
      mpr_engine.py               # slice extraction / MPR rendering engine
      mpr_controller.py           # controller/state
      measurements/               # MPR measurements (distance/angle/area etc.)
      navigation/                 # crosshair/orientation/plane managers
      processing/                 # filtering/enhancement helpers
      reconstruction/             # standard/oblique/slab/curved reconstruction helpers

    segmentation/                 # segmentation logic/data/IO (non-UI core)
      engine/                     # mask/label/history/model objects
      algorithms/                 # threshold/region grow/morphology/etc.
      analysis/                   # stats/volume calculations
      io/                         # NIfTI/NRRD/DICOM-SEG/mesh IO helpers
      ai/                         # (placeholder/bridge area for seg+AI)

    ai/                           # GUI-side AI service integration
      client.py                   # blocking HTTP client (calls local AI service)
      service_manager.py          # start/stop local service process (QProcess)
      volume_export.py            # export DICOM volume + geometry manifest for AI

  ai_service/                     # local AI backend (separate process/env)
    main.py                       # FastAPI app entrypoint
    config.py                     # env/config (models_dir, data_dir, host/port, limits)
    api/routes/                   # /health, /system, /models, /jobs, /ws
    engine/                       # inference engine + optional TotalSegmentator runner
      totalsegmentator_runner.py  # isolated CLI child process, cancel/log/geometry handling
    imaging/                      # volume/mask IO for service
    jobs/                         # async job manager
    models/                       # model registry + optional-runtime discovery
      model_registry.py
      totalsegmentator.py         # lazy package/version/task-label lookup
      adapters/                   # MONAI bundle adapters
        base.py
        spleen.py
    tests/                        # API smoke/IO tests
    requirements.txt              # AI service deps (install in .venv-ai)

  shared/
    ai_protocol/schemas.py        # Pydantic request/response schemas (API contract)

  scripts/                        # setup/start/stop/install helper scripts
    setup_ai_env_windows.cmd/.ps1
    setup_ai_env.py
    start_ai_service.py
    stop_ai_service.py
    check_gpu.py
    install_ai_model_bundle.py

  sample_data/                    # sample DICOM
```

---

## 3) Runtime architecture

### 3.1 Viewer (GUI) runtime

```text
run.py / python -m medview
  -> medview.app.main()
      -> MainWindow
          -> loads DICOM (dicom_loader / series_model)
          -> shows 2D viewport (viewport.py)
          -> opens MPR workstation (widgets/mpr_workstation.py + mpr/*)
          -> opens Segmentation dialog (widgets/segmentation_dialog.py + segmentation/*)
          -> optional PACS (pacs.py/widgets/pacs_dialog.py)
          -> optional AI service control (medview/ai/*)
```

### 3.2 AI runtime (local service)

```text
MainWindow / SegmentationDialog (AI tab)
  -> AIServiceManager (QProcess) starts ai_service
  -> AIServiceClient (HTTP, worker thread)
      -> /api/v1/health, /system, /models, /jobs

AI inference job:
  GUI exports volume (NPZ/NIfTI) + geometry manifest JSON (medview/ai/volume_export.py)
  -> POST /jobs (model_id, input_path, geometry, device, params)
  -> JobManager routes to threshold / MONAI bundle / TotalSegmentator backend
  -> TotalSegmentator runs as a cancellable child process; task labels come from upstream metadata
  -> result mask (.npz) + meta.json
  -> GUI polls job, applies available segment names, and imports the candidate mask

TotalSegmentator tasks currently exposed are CT `total` and MR `total_mr` (single 3D volume only). Its weights can download on first use; MedView opts out of its anonymous usage statistics by default. Real model inference must be validated in the target AI environment.
```

### 3.3 Geometry/provenance contract (critical)

The shared contract is in `shared/ai_protocol/schemas.py` (`GeometryManifest`).

`shape_zyx` is always `(z, y, x)` for exported volumes. The service validates input shape against the manifest. The viewer should only import masks whose shape matches the target volume.

When adding features that transform/resample volumes, preserve:
- spacing/order (`zyx`)
- origin/direction/orientation metadata
- source DICOM UIDs/provenance

**Direction convention (easy to get wrong):** the manifest's
`direction_cosines` and `row_dir_xyz` / `col_dir_xyz` / `slice_dir_xyz` are
the voxel-axis directions listed as **rows**. SimpleITK/NIfTI store the
direction matrix **transposed** (axis directions are *columns*:
`physical = origin + D @ (spacing * index)`). Always convert with
`itk_direction_cosines()` from `medview/ai/volume_export.py` when calling
`SetDirection` or building a NIfTI affine — passing the row-layout directly
silently mis-orients coronal/sagittal/oblique volumes.

### 3.4 Liver-first 3D organ preview

The Segmentation toolbar's **3D Organ View** opens `Slicer3DWindow` with the
shared `PreparedVolume` (no duplicate DICOM decode/stack), the active segment
mask for MPR, and the full multi-label segmentation map for 3D surfaces.
`VolumeGeometry.direction_matrix_xyz`, the source LPS origin, and
`(col, row, slice)` spacing are passed to VTK for both the CT and label image.
A single `vtkDiscreteFlyingEdges3D` pass extracts every non-empty visible label;
a categorical RGBA lookup table applies each segment's color and opacity. MPR
preparation and mesh generation stay off the UI thread, while Qt/VTK actors and
image widgets are updated on the GUI thread.

The three MPR panes composite the active segment in its configured style. The
3D view can show all visible labeled structures together; clicking a rendered
surface is picked in patient coordinates (LPS mm), transformed with
`VolumeGeometry.patient_to_voxel()`, and used to set the axial, coronal and
sagittal indices. This renders existing labels; it does not automatically
segment organs or detect lesions and is not a surgical-planning/resectability
workflow. AI masks continue through the separate local service and remain
candidates for user review.

---

## 4) Main GUI modules (where to change what)

### `medview/app.py`
- App startup, global icon, QApplication setup.

### `medview/main_window.py` (central integration point)
Contains:
- menus/actions/toolbar
- dock layout and center tabs (2D / MPR / Segmentation)
- DICOM loading/indexing and current-series state
- W/L preset propagation
- tool selection propagation
- cine playback
- AI service start/stop/status actions
- PACS dialog actions

**Add a new toolbar/menu action here** when the feature is global.

### `medview/viewport.py`
2D image rendering and interaction:
- image display / fit / zoom
- W/L drag
- pan
- measurements (length/angle/rect/ellipse)
- slice scroll signal

**Add a new 2D interaction tool here** (and wire it from `main_window.py`).

### `medview/widgets/segmentation_dialog.py`
Segmentation workspace UI (largest file). Includes:
- slice views (`_MaskSliceView`) for axial/coronal/sagittal
- view transforms (rotate/flip), zoom/pan, wheel slice scroll, and per-view size/aspect adjustment
- image and segmentation overlay are composed on the voxel grid, then transformed together as one pixmap so differing pane sizes do not shift the mask relative to the slice
- drawing/brush/threshold/region grow tools
- measurement tools in segmentation view
- mask import/export (NPZ/NPY/NIfTI/NRRD/DICOM SEG)
- AI tab (start service, list models, run job, poll, import mask)

**Be careful:** this file mixes UI and some logic. Prefer moving reusable logic into `medview/segmentation/*` and keeping UI glue here.

### `medview/widgets/mpr_workstation.py`
MPR UI with 3 `MPRViewport`s and controls. Uses `mpr/` engine/geometry.

### `medview/mpr/*`
Geometry and MPR computation layer.
- `volume_geometry.py`: DICOM orientation/spacing/position -> geometry
- `mpr_engine.py`: slice extraction
- `mpr_controller.py`: interaction/orientation state

**If you fix orientation bugs, start here** (geometry is the source of truth).

---

## 5) Coding conventions / guidelines

- Keep UI responsive: long work goes to `QThread`/worker or external process.
- Do not block GUI thread with network calls, file decoding loops, or model inference.
- Keep DICOM geometry explicit (`zyx` volume order; LPS-aware patient coords where used).
- Prefer small, testable functions in `medview/segmentation/*`, `medview/mpr/*`, `ai_service/*`.
- When adding AI features, fail with clear errors (missing deps, missing bundle, shape/modality mismatch).
- Never silently treat "no mask produced" as success.
- Avoid hardcoded clinical labels. Read MONAI bundle metadata or TotalSegmentator task maps from the installed upstream package.
- Invoke external inference with an argument list (never `shell=True`), keep it cancellable, and test with a fake executable.
- Keep TotalSegmentator optional/lazy; its usage statistics are disabled by default and model weights may download on first run.

### Style
- Python 3.10+ type hints where practical.
- `pathlib.Path` for paths.
- Keep module names descriptive.
- Avoid introducing heavy global imports in AI service (MONAI/torch are lazy-imported).

---

## 6) Development workflow

### Run viewer
```bash
python -m venv .venv
# activate venv...
pip install -r requirements.txt
python -m medview
```

### Run AI service (separate env)
```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121
# Add --with-totalsegmentator to install the optional nnU-Net runtime as well.
.venv-ai/Scripts/python scripts/ai/start_ai_service.py   # Windows
# or .venv-ai/bin/python scripts/ai/start_ai_service.py
```

### Compile/sanity checks
```bash
python -m py_compile run.py medview/main_window.py medview/widgets/segmentation_dialog.py
```

### Tests
```bash
# Viewer / GUI suite (offscreen Qt; no display needed)
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q

# AI service suite
python -m pytest ai_service/tests/ -v
```
The GUI tests spawn offscreen-Qt subprocesses (see `tests/test_medical_grade_fixes.py`
and `tests/test_deep_scan_round2.py` for the fixture helpers). Some IO tests skip
when optional deps (SimpleITK/nibabel) are missing. `ai_service/tests/test_totalsegmentator.py`
uses a fake CLI for output, label-map, privacy-default and cancellation coverage; it does not
replace a real-model acceptance test on the target GPU/CPU.

Deep-scan findings and their regression tests are archived under
`docs/scan_reports/`.

---

## 7) How to add a new GUI feature

### Example: add a new 2D viewer tool
1. **Viewport behavior** (`medview/viewport.py`)
   - add tool mode handling in mouse/wheel events
   - add rendering/overlay if needed
2. **Action/button** (`medview/main_window.py`)
   - create `QAction`
   - add to toolbar/menu
   - wire to `_set_tool_by_name()` / viewport method
3. **Status/help text** (optional)
   - update status tip / README controls
4. **Test manually** with sample DICOM
5. **Add docs** (`README.md` / this guide if developer-facing)

### Example: add a new segmentation tool
1. Add core algorithm in `medview/segmentation/algorithms/` (pure numpy/function where possible).
2. Add UI control in `medview/widgets/segmentation_dialog.py` (button/mode).
3. Apply result to active mask (`self.mask` / segmentation model), push undo history.
4. Call `_refresh_all()` and emit `maskChanged`.
5. Keep heavy operations off the UI thread if they can be slow.

### Example: add a new export/import format
1. Implement IO in `medview/segmentation/io/`.
2. Add UI action/button in `segmentation_dialog.py`.
3. Preserve geometry metadata/provenance where possible.
4. Add a round-trip test if feasible.

---

## 8) How to add additional MONAI packages / bundles (step-by-step)

This is the most common AI extension path.

### Overview of touchpoints
To add a new MONAI bundle-backed model, you usually touch:
- `scripts/ai/install_ai_model_bundle.py` (usually no change needed; it downloads by bundle name)
- `ai_service/models/model_registry.py` (register model metadata)
- `ai_service/models/adapters/<new>.py` (optional but recommended: defaults/labels/param validation)
- `ai_service/models/adapters/__init__.py` and/or `ai_service/engine/inference_engine.py` (wire adapter)
- `ai_service/tests/` (add smoke/adapter tests)
- GUI model list is automatic (fetched from `/models`)

### Step 1 — Confirm the bundle
- Identify the MONAI bundle name (e.g. `spleen_ct_segmentation`).
- Review bundle docs/metadata: modality, input format, labels, spacing/orientation assumptions, license.
- Do **not** guess labels or clinical meaning.

### Step 2 — Install the bundle locally (AI env)

Use the AI env (`.venv-ai`) where MONAI is installed:

```bash
.venv-ai/Scripts/python scripts/ai/install_ai_model_bundle.py <bundle_name>   # Windows
# .venv-ai/bin/python scripts/ai/install_ai_model_bundle.py <bundle_name>     # Linux/macOS
```

This downloads into the configured models directory (`$MEDVIEW_AI_DATA_DIR/models`, default `~/.medview_ai/models`), unless `MEDVIEW_AI_MODELS_DIR` overrides it.

Manual equivalent:
```python
from monai.bundle import download
from ai_service.config import load_config

download(name="<bundle_name>", bundle_dir=str(load_config().models_dir))
```

### Step 3 — Register the model in the service

Edit `ai_service/models/model_registry.py` and add a `ModelRecord` in `DEFAULT_MODELS`.

Example template:

```python
ModelRecord(
    id="liver_ct_segmentation",
    name="Liver CT Segmentation (MONAI Bundle)",
    task="CT liver segmentation",
    modality="CT",
    architecture="MONAI Bundle (see bundle metadata)",
    bundle_id="liver_ct_segmentation",   # folder name under models_dir
    version="bundle",
    description="MONAI bundle for ... (see bundle metadata for labels/preprocessing).",
    labels={"1": "liver (verify with bundle metadata)"},
    input_requirements={
        "modality": "CT",
        "input_type": "3D volume (NIfTI)",
        "spacing": "as defined by bundle config",
        "channels": 1,
    },
    supports_cpu=True,
    supports_gpu=True,
    installed=False,     # refreshed automatically by registry
    loaded=False,
    license="See MONAI Model Zoo / bundle license",
    source="MONAI Model Zoo (bundle: liver_ct_segmentation)",
)
```

Notes:
- `id` is what the GUI sends as `model_id`.
- `bundle_id` is the bundle folder name under `models_dir`.
- `installed` is computed by `ModelRegistry.refresh_install_status()` (bundle dir exists).
- If you need local overrides without code changes, `registry.json` in the configured models directory (default `~/.medview_ai/models/registry.json`) can overlay entries.

### Step 4 — Add an adapter (recommended)

Create `ai_service/models/adapters/<name>.py`:

```python
from __future__ import annotations
from .base import BundleAdapter

class LiverCTAdapter(BundleAdapter):
    def __init__(self):
        super().__init__(
            model_id="liver_ct_segmentation",
            bundle_id="liver_ct_segmentation",
            display_name="Liver CT Segmentation (MONAI Bundle)",
            default_parameters={
                # optional bundle-specific params
            },
            label_map={
                # only if verified from bundle metadata/docs
                "1": "liver"
            },
        )

    # Optional: stricter validation
    def validate_geometry(self, geometry):
        super().validate_geometry(geometry)
        # e.g. check modality/spacing/channel expectations
```

Why adapter?
- central place for default parameters
- label map handling
- bundle-specific validation/pre/post hooks
- avoids scattering model-specific conditionals in the engine

### Step 5 — Wire the adapter

Register it in `ai_service/engine/inference_engine.py`:

```python
from ..models.adapters import SpleenCTAdapter, LiverCTAdapter

_ADAPTERS = {
    'spleen_ct_segmentation': SpleenCTAdapter(),
    'liver_ct_segmentation': LiverCTAdapter(),
}
```

(You can also export from `ai_service/models/adapters/__init__.py` for cleanliness.)

### Step 6 — Make sure the engine can run the bundle

`InferenceEngine.run_bundle()` currently uses a generic strategy:
1. lazy import torch/monai
2. locate `configs/inference.json|yaml|yml`
3. try MONAI `ConfigParser` with common key patterns (`datalist`, `dataset_dir`, `image`, `evaluator`, etc.)
4. fallback to MONAI bundle CLI (`python -m monai.bundle run ...`)

This works for some bundles but **not all** bundle configs have the same keys.

If a new bundle fails:
- check the service job error message (GUI AI log / API response)
- inspect the bundle's `configs/inference.json` and metadata
- add bundle-specific config/CLI args handling in `InferenceEngine.run_bundle()`
- prefer implementing the special case behind an adapter/model-id branch (small, explicit)

Common things to adapt:
- config filename / key names (`image`, `datalist`, `dataset_dir`, `output_dir`, etc.)
- required preprocessing/postprocessing
- multi-channel inputs
- output file naming / folder structure
- label channel format (argmax vs sigmoid threshold)

### Step 7 — Test

1. Start service and confirm model appears:
   - GUI: Segmentation > AI > Refresh Models
   - API: `GET /api/v1/models`
2. Install bundle (if not installed) via GUI Install button or script.
3. Run `pipeline_test_threshold` first on the same series to validate the full GUI->service->mask import path.
4. Run the new bundle on a compatible DICOM series.
5. Confirm:
   - job completes
   - mask is found
   - mask shape matches input volume
   - mask imports into the correct geometry
   - labels make sense (or are clearly "verify")

Recommended automated tests to add:
- adapter default/label test (`ai_service/tests/test_io_and_adapters.py` style)
- model registry contains the model id
- API smoke (service still starts and `/models` returns expected schema)

### Step 8 — GUI considerations

No GUI code change is usually required for a new model entry because the GUI loads models from the service.

You may need GUI changes if:
- model requires special parameters (add UI fields)
- model requires multiple inputs
- model returns multi-label map that needs custom color/label UI
- model is not a 3D volume segmentation mask

---

## 9) Adding a non-MONAI/custom model (advanced)

If the model is not a MONAI bundle:
1. Add a `ModelRecord` with `bundle_id=None` (or custom type metadata).
2. Implement a runner path in `InferenceEngine` (new method like `run_custom_model()`).
3. Route it in `jobs/job_manager.py` or in `InferenceEngine` dispatch based on model type.
4. Return mask + metadata in the same output contract.

Keep the same output contract:
- mask saved to disk (`.npz` currently used)
- metadata JSON
- labels/stats
- shape must match input geometry

---

## 10) AI service API (local)

Base URL (default): `http://127.0.0.1:8765/api/v1`

Endpoints:
- `GET /health` — liveness
- `GET /system` — torch/monai/CUDA/python/models_dir info
- `GET /models` — registry + install status
- `POST /models/{model_id}/install` — install bundle (background/long-running)
- `POST /jobs` — submit inference job
- `GET /jobs/{job_id}` — status/progress
- `GET /jobs/{job_id}/result` — result/mask path
- `POST /jobs/{job_id}/cancel` — cancel
- `WS /ws/jobs/{job_id}` — progress stream (GUI currently polls; WS available)

Schemas live in `shared/ai_protocol/schemas.py`.

---

## 11) Troubleshooting (developer)

### GUI
- **Segmentation view names wrong for oblique/non-axial acquisitions:** inspect `medview/mpr/volume_geometry.py` and MPR/segmentation label mapping.
- **UI freezes:** move heavy work off the GUI thread; use worker/thread/process; coalesce repaint updates.

### AI
- **CUDA false but GPU exists:** wrong torch wheel in `.venv-ai` (CPU-only). Reinstall CUDA torch.
- **Bundle not found:** bundle not installed in configured `models_dir`.
- **No output mask found:** bundle ran but outputs didn't match expected patterns; inspect bundle config/output and engine logs.
- **Shape mismatch:** input geometry/export mismatch or model output not resampled back to input grid.
- **Wrong mask covers whole volume:** check normalization/mask interpretation (probability map vs label map) and postprocessing.

### Build
- Windows EXE must be built on Windows.
- Linux Nuitka builds may require `patchelf`.

---

## 12) Safety / release checklist

- [ ] No clinical diagnosis claims added
- [ ] AI labels come from bundle metadata/adapter, not guesses
- [ ] Mask shape/orientation validated before import
- [ ] Errors surfaced clearly (no silent failure)
- [ ] GUI remains responsive during long tasks
- [ ] Docs updated (`README.md`, `AI_SERVICE.md`, this guide)
- [ ] Compile/tests run
