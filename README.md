# MedView — PySide6 DICOM Viewer

A desktop DICOM viewer built with **Python + PySide6**.

MedView includes a real DICOM rendering pipeline (pydicom + NumPy) and an interactive Qt UI inspired by common clinical viewer layouts: study browser, toolbars, central viewport, window/level controls, metadata inspector, measurements, cine playback, MPR, segmentation tools, and PACS query/retrieve.

> **Note:** This is a prototype/learning viewer and is **not intended for clinical diagnosis**.

## Documentation (Quick Links)

- [Alerts and Diagnostic Logs](docs/DIAGNOSTICS.md) — local logs, privacy and troubleshooting

- [Setup / Environment Guide](docs/SETUP_ENVIRONMENT.md) — Python/venv install, AI env setup, troubleshooting
- [Build / Compile Guide](docs/BUILD_NUITKA.md) — Nuitka Windows EXE / Linux binary build
- [Developer Guide](docs/DEVELOPER_GUIDE.md) — code architecture, extension points, MONAI bundle integration
- [GUI Responsiveness](docs/RESPONSIVENESS.md) — worker-thread patterns, stale-result safeguards, validation
- [AI Service Guide](docs/AI_SERVICE.md) — local AI sidecar setup, API, safety notes
- [Feature Status](docs/FEATURE_STATUS.md) — feature/spec status mapping
- [Medical-Grade Roadmap](docs/MEDICAL_GRADE_ROADMAP.md) — accuracy-critical defects and remediation status
- [Three.js Architecture](docs/THREEJS_ARCHITECTURE.md) — experimental GLB/WebGL renderer, coordinate contract and diagnostics
- [Three.js Migration Plan](docs/THREEJS_MIGRATION.md) — staged acceptance gates; VTK remains until real-data validation
- [Deep-Scan Reports](docs/scan_reports/README.md) — archived audit reports per scan round (findings, evidence, fixes)
- [Scripts README](scripts/README.md) — build + AI helper scripts

## Table of Contents

- [Documentation (Quick Links)](#documentation-quick-links)
- [Features](#features)
  - [Core Viewing](#core-viewing)
  - [Series / Cine](#series--cine)
  - [Measurements & ROI](#measurements--roi)
  - [Image Tools](#image-tools)
  - [MPR (Multi-Planar Reconstruction)](#mpr-multi-planar-reconstruction)
  - [Segmentation (Experimental)](#segmentation-experimental)
  - [PACS (DICOM Networking)](#pacs-dicom-networking)
  - [Local AI Segmentation Service (Experimental)](#local-ai-segmentation-service-experimental)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
  - [1. Viewer Setup](#1-viewer-setup)
  - [2. Run the Viewer](#2-run-the-viewer)
  - [3. Optional: AI Service Setup](#3-optional-ai-service-setup)
  - [4. Run the Tests](#4-run-the-tests)
- [Controls](#controls)
- [Build / Package](#build--package)
- [App Icon](#app-icon)
- [Safety / Disclaimer](#safety--disclaimer)

## Features

### Core Viewing
- Open a single DICOM file, folder, ZIP archive, or DICOMDIR (recursive scan)
- Drag-and-drop files/folders/ZIPs into the window
- Study/Series browser (Patient → Study → Series)
- 2D viewport with smooth pan/zoom
- Mouse window/level adjustment (drag)
- CT window presets (Brain, Subdural, Bone, Lung, Soft Tissue, Liver)
- Invert grayscale, reset view, fit-to-window, 1:1 zoom
- DICOM metadata/tag inspector (filterable)
- Icon-based toolbar and tool panels
- Anatomical orientation labels (when `ImageOrientationPatient` is available)
- Duplicate detection and file-read error reporting

### Series / Cine
- Slice navigation (slider, spin box, Page Up/Down)
- Mouse wheel scrolls slices (Ctrl+wheel zooms)
- Cine playback (play/pause, adjustable FPS)

### Measurements & ROI
- **Length** measurement (mm when PixelSpacing is available)
- **Angle** measurement (3-point)
- **Rectangle ROI** with stats (area, mean/min/max/std)
- **Ellipse ROI** with stats (area, mean/min/max/std)
- **Select/Move tool:** drag measurements to reposition; drag handles/endpoints/corners to resize/edit
- Measurement info panel (shows last/selected measurement details)
- Delete selected/last measurement (Delete/Backspace), clear all

### Image Tools
- Rotate 90° CW/CCW
- Flip horizontal / vertical
- Export current view as PNG/JPEG (with overlays) or rendered image only
- Export DICOM copy
- Anonymize & export DICOM (basic de-identification)
- Overlay visibility toggle

### MPR (Multi-Planar Reconstruction)
- Embedded MPR tab (Axial / Coronal / Sagittal) + MPR action
- Spacing-aware aspect ratio (pixel spacing + estimated slice spacing)
- Synchronized crosshairs across planes (click/drag)
- Double-click any MPR view to maximize (double-click or Esc to restore)
- Independent slice sliders per plane + W/L controls
- MPR / MIP / MinIP / AIP projection modes with slab thickness control
- Corrected coronal/sagittal orientation (superior at top)
- No VTK dependency (NumPy reslicing)

### Segmentation (Experimental)
- Embedded Segmentation tab and separate segmentation window
- 2D slice views (axial/coronal/sagittal) with drawing tools (brush/erase/region tools, etc.)
- Segment management (multi-segment labelmap, visibility/opacity controls)
- Mask import/export workflows (including NIfTI/NPZ/DICOM SEG paths supported by the codebase)
- Slice label annotations: right-click to add a label, store in local SQLite DB, optional export to CSV/XLSX, hover tooltip when label display is enabled
- **Multi-segment 3D organ workflow:** open a CT, create/import and review organ masks, then choose **3D Organ View**. The four-panel window shows axial, coronal and sagittal MPR plus the patient-space volume and every non-empty visible segment surface, colored and opacified by its segment settings. The active segment drives the MPR overlay; clicking a rendered segment surface moves the linked crosshairs to that patient LPS location. Only labels already present in the segmentation are rendered—this view does not automatically detect organs or lesions.
- **3D rendering status:** Segmentation → **3D Organ View** retains the existing VTK-backed patient-space CT and segment workflow; it requires optional VTK (`pip install "vtk>=9.2"`) and a working OpenGL context/driver. The independent **Three.js preview · Experimental** uses Qt WebEngine/WebGL and the optional requirements in `requirements-threejs.txt`; from the segmentation workspace, **Load all 3D** queues every defined non-empty segment sequentially, while individual NIfTI organ masks can also be added. The viewer includes search, inferred anatomy categories, group visibility and category-wide color application, with per-organ colors still editable. Rendering and surface smoothing affect display meshes only, not source segmentation masks; smoothing may alter apparent boundaries/details, so compare with source slices. It does not replace VTK/MPR. The Three.js route has synthetic reconstruction tests, but real-data and Windows/NVIDIA hardware validation are still required before any VTK removal. No CPU/software renderer is silently substituted for a failed WebGL context.
- AI results remain candidate masks for user review before acceptance. TotalSegmentator is used for anatomical segmentation where appropriate; it is **not** a comprehensive tumour detector. Lesion/pathology analysis is a separate future workflow, and the viewer does not infer treatment or resectability.

### PACS (DICOM Networking)
- PACS Query/Retrieve dialog (pynetdicom)
- C-ECHO (verify connection)
- C-FIND studies and series
- C-GET retrieve selected series to a local folder and load into viewer
- C-MOVE selected series to a destination AE
- C-STORE send current DICOM to PACS
- Runs in background thread (UI stays responsive)

### Local AI Segmentation Service (Experimental)
- Independent local FastAPI service (`ai_service/`) for model inference (separate process/env; GUI stays responsive)
- Viewer-side AI controls in **Segmentation > AI** tab (start/stop service, model status, run/cancel jobs, import candidate masks)
- File-based volume handoff (NPZ/NIfTI + geometry manifest) to preserve DICOM geometry/provenance
- Built-in `pipeline_test_threshold` workflow for end-to-end validation (not AI)
- MONAI bundle scaffold with `spleen_ct_segmentation` target
- Optional TotalSegmentator backend for whole-body CT (`total`) and MR (`total_mr`) tasks; install with `--with-totalsegmentator`
- TotalSegmentator task labels are read from upstream metadata; weights may download on first run; telemetry is disabled by default in the MedView service
- One-command AI dependency setup scripts in `scripts/ai/`

The AI integrations are experimental and not clinically validated; model outputs require human review. See the [AI Service Guide](docs/AI_SERVICE.md) for setup, privacy and limitations.

See [AI Service Guide](docs/AI_SERVICE.md) for setup, API, and safety notes.

## Project Structure

```text
medview/
  README.md
  .gitignore
  requirements.txt
  run.py
  docs/
    SETUP_ENVIRONMENT.md        # Environment/setup guide
    BUILD_NUITKA.md             # Build/compile guide (Nuitka)
    DEVELOPER_GUIDE.md          # Architecture + extension guide
    AI_SERVICE.md               # Local AI service guide
    FEATURE_STATUS.md           # Feature/spec status
    DIAGNOSTICS.md              # Diagnostic logs & troubleshooting
    MEDICAL_GRADE_ROADMAP.md    # Accuracy-critical defects & status
    THREEJS_ARCHITECTURE.md     # Experimental GLB/WebGL architecture and coordinates
    THREEJS_MIGRATION.md        # Staged validation plan; VTK-removal gates
    scan_reports/               # Archived deep-scan audit reports
      README.md                 #   index of scan rounds
      SCAN_ROUND2_FINDINGS.md   #   round #2 findings + fix table
  scripts/
    README.md
    build/                      # Build/packaging scripts
      scripts/build/build_windows_nuitka.cmd
      scripts/build/build_windows_nuitka.ps1
      scripts/build/build_linux_nuitka.sh
      scripts/build/installer_windows.iss
    ai/                         # AI env/service helper scripts
      setup_ai_env.py
      setup_ai_env.sh
      setup_ai_env_windows.cmd
      setup_ai_env_windows.ps1
      start_ai_service.py
      stop_ai_service.py
      check_gpu.py
      install_ai_model_bundle.py
  sample_data/
    CT-MONO2-16-brain.dcm
  medview/                      # GUI application package
    app.py
    main_window.py
    dicom_loader.py
    series_model.py
    viewport.py
    measurements.py
    label_store.py
    recent_files.py
    ai/                         # GUI-side AI service client/manager
    segmentation/               # Segmentation IO/helpers
    widgets/                    # UI panels/dialogs (MPR, segmentation, PACS, etc.)
  ai_service/                   # Local FastAPI AI sidecar (separate process/env)
  shared/                       # Shared schemas/contracts
  data/                         # Local runtime/model data (gitignored where appropriate)
```

## Requirements

- Python 3.10+
- PySide6
- pydicom >= 3.0.1
- NumPy
- highdicom >= 0.29 (DICOM SEG import/export in the segmentation workspace)

Optional:
- `pynetdicom` (for PACS Query/Retrieve)
- `pylibjpeg` (+ plugins) or `python-gdcm` (for compressed DICOM transfer syntaxes)
- `requirements-threejs.txt` (NiBabel, SciPy, scikit-image, Trimesh and fast-simplification for the experimental GLB/WebGL organ preview)

## Quick Start

### 1. Viewer Setup

```bash
cd medview
python -m venv .venv
# Windows CMD: .venv\Scripts\activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

python -m pip install -U pip
python -m pip install -r requirements.txt
```

Optional dependencies:

```bash
# PACS (C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE)
python -m pip install pynetdicom

# Compressed DICOM transfer syntaxes
python -m pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg

# Experimental Three.js/WebGL organ preview
python -m pip install -r requirements-threejs.txt
```

For full setup details (including AI environments and troubleshooting), see [docs/SETUP_ENVIRONMENT.md](docs/SETUP_ENVIRONMENT.md).

### 2. Run the Viewer

```bash
python -m medview
```

Or:

```bash
python run.py
```

Open a specific file/folder on launch:

```bash
python -m medview path/to/file.dcm
python -m medview path/to/folder
```

### 3. Optional: AI Service Setup

The AI service runs as a separate local process (FastAPI) so the GUI stays responsive.

**Windows (recommended):**

```bat
scripts\ai\setup_ai_env_windows.cmd --torch cuda121
.venv-ai\Scripts\python.exe scripts\ai\install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai\Scripts\python.exe scripts\ai\check_gpu.py
.venv-ai\Scripts\python.exe scripts\ai\start_ai_service.py
```

**Cross-platform:**

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121
.venv-ai/bin/python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai/bin/python scripts/ai/check_gpu.py
.venv-ai/bin/python scripts/ai/start_ai_service.py
```

To add the optional TotalSegmentator runtime, append `--with-totalsegmentator` to either setup command above. Model weights are fetched upstream on first inference; MedView disables anonymous usage statistics by default.

See [docs/AI_SERVICE.md](docs/AI_SERVICE.md) for details, safety notes, and troubleshooting.

### 4. Run the Tests

```bash
# GUI/viewer suite (offscreen Qt — works headless)
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q

# AI service suite
python -m pytest ai_service/tests/ -q
```

Requires `pytest` (and SimpleITK for the NIfTI/direction tests — they skip if missing).
Deep-scan audit reports and their fix tables live in [docs/scan_reports/](docs/scan_reports/README.md).

## Controls

- **Left drag (Window/Level tool):** adjust window/level
- **Right/Middle drag:** pan
- **Mouse wheel:** scroll slices (multi-slice series) / zoom (single image)
- **Ctrl + Mouse wheel:** zoom
- **Double-click:** reset view (fit + default W/L)
- **W / P / Z:** Window/Level / Pan / Zoom tools
- **V:** Select/Move measurement tool
- **L / A / G / E:** Length / Angle / Rectangle ROI / Ellipse ROI tools
- **Delete / Backspace:** delete selected (or last) measurement
- **Esc:** cancel measurement in progress
- **I:** invert grayscale
- **R:** reset view
- **F:** fit to window
- **Page Up / Page Down:** previous/next slice
- **Space:** play/pause cine
- **Ctrl+O:** open file
- **Ctrl+Shift+O:** open folder
- **Ctrl+E:** export view as PNG
- **Ctrl+M:** open MPR view
- **Ctrl+P:** open PACS Query/Retrieve
- **Ctrl+] / Ctrl+[**: rotate CW/CCW
- **Ctrl+H / Ctrl+Shift+H:** flip horizontal/vertical

### Segmentation / MPR View Notes

- **Segmentation:** right-click a view for Play/Pause Cine (with a Cine Speed submenu), Rotate/Flip/Reset and slice-label actions; the cine animates only the view you right-clicked; mouse wheel scrolls slices; Ctrl+wheel zooms; middle-drag pans; main toolbar Pan/Select/Length/Angle/Rect ROI/Ellipse ROI tools work in segmentation views.
- **MPR:** Select = crosshair navigation, Pan = drag pan, middle-drag pan, Ctrl+wheel zoom.

## Build / Package

See [docs/BUILD_NUITKA.md](docs/BUILD_NUITKA.md) for the full build guide.

### Windows (Nuitka, one-file EXE)

```bat
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -U nuitka ordered-set zstandard
scripts\build\scripts/build/build_windows_nuitka.cmd
```

Output:

```text
build\MedView.exe
```

Notes:
- Build the Windows `.exe` on **Windows** (Nuitka compiles for the host OS).
- The AI service is a separate local Python service/process (not bundled into the GUI exe). Run it from `.venv-ai` as documented in [docs/SETUP_ENVIRONMENT.md](docs/SETUP_ENVIRONMENT.md) / [docs/AI_SERVICE.md](docs/AI_SERVICE.md).
- Optional installer: `scripts/build/installer_windows.iss` (Inno Setup).

### Linux (optional)

```bash
python3 -m pip install -U nuitka ordered-set zstandard
bash scripts/build/build_linux_nuitka.sh
```

## App Icon

The app uses a radiological brain CT themed icon:
- `medview/resources/app_icon.png`
- `medview/resources/app_icon.ico` (Windows)

## Safety / Disclaimer

MedView is a prototype/learning project. It is **not a medical device** and is **not intended for clinical diagnosis or treatment decisions**. AI outputs (when enabled) are experimental and must be reviewed by qualified humans.
