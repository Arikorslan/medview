# MedView — PySide6 DICOM Viewer

A desktop DICOM viewer built with **Python + PySide6**.

It includes a real DICOM rendering pipeline (pydicom + numpy) and an interactive Qt UI inspired by common clinical viewer layouts: study browser, icon toolbar, central viewport, tool panel, window/level controls, metadata inspector, measurements, cine playback, MPR, and PACS query/retrieve.

> **Note:** This is a prototype/learning viewer and is **not intended for clinical diagnosis**.
>
> See `FEATURE_STATUS.md` for a detailed mapping against the full professional feature specification.

## Features

### Core viewing
- Open a single DICOM file, folder, ZIP archive, or DICOMDIR (recursive scan)
- Drag-and-drop files/folders/ZIPs into the window
- Study/Series browser (Patient → Study → Series)
- 2D viewport with smooth pan/zoom
- Mouse window/level adjustment (drag)
- CT window presets (Brain, Subdural, Bone, Lung, Soft Tissue, Liver)
- Invert grayscale, reset view, fit-to-window, 1:1 zoom
- DICOM metadata/tag inspector (filterable)
- Icon-based toolbar and tool panels (quick access to tools/actions)
- Anatomical orientation labels (when ImageOrientationPatient is available)
- Duplicate detection and file-read error reporting

### Series / cine
- Slice navigation (slider, spin box, Page Up/Down)
- Mouse wheel scrolls slices (Ctrl+wheel zooms)
- Cine playback (play/pause, adjustable FPS)

### Measurements & ROI
- **Length** measurement (mm when PixelSpacing is available)
- **Angle** measurement (3-point)
- **Rectangle ROI** with stats (area, mean/min/max/std)
- **Ellipse ROI** with stats (area, mean/min/max/std)
- **Select/Move tool:** drag measurements to reposition; drag handles/endpoints/corners to resize/edit shapes (ellipse/rect/line/angle)
- Measurement info panel (shows last/selected measurement details)
- Delete selected/last measurement (Delete/Backspace), clear all

### Image tools
- Rotate 90° CW/CCW
- Flip horizontal / vertical
- Export current view as PNG/JPEG (with overlays) or rendered image only
- Export DICOM copy
- Anonymize & export DICOM (basic de-identification)
- Overlay visibility toggle

### MPR (Multi-Planar Reconstruction)
- Embedded MPR tab in main view (Axial / Coronal / Sagittal) + MPR action
- Spacing-aware aspect ratio (pixel spacing + estimated slice spacing)
- Synchronized crosshairs across planes (click/drag in a view to move crosshair)
- Double-click any MPR view to maximize/fullscreen it (double-click or Esc to restore)
- Independent slice sliders per plane + W/L controls
- MPR / MIP / MinIP / AIP projection modes with slab thickness control
- Corrected coronal/sagittal orientation (superior at top)
- No VTK dependency (numpy reslicing)

### PACS (DICOM networking)
- PACS Query/Retrieve dialog (pynetdicom)
- C-ECHO (verify connection)
- C-FIND studies and series
- C-GET retrieve selected series to a local folder and load into viewer
- C-MOVE selected series to a destination AE
- C-STORE send current DICOM to PACS
- Runs in background thread (UI stays responsive)

### Performance / UX
- **Lazy slice loading** (metadata indexed first, pixels decoded on demand)
- **LRU pixel cache** (bounds memory usage for large series)
- Background threaded folder loading
- Bundled sample image: `sample_data/CT-MONO2-16-brain.dcm`

### Local AI segmentation service (MONAI, experimental)
- Independent local FastAPI service (`ai_service/`) for AI inference (separate process/env; GUI stays responsive)
- Viewer-side AI controls in **Segmentation > AI** tab (start/stop service, refresh models, run job, poll progress, import result)
- File-based volume handoff (NPZ/NIfTI + JSON geometry manifest) to preserve DICOM geometry/provenance
- Built-in `pipeline_test_threshold` dev pipeline for end-to-end validation (not AI)
- MONAI bundle scaffold for `spleen_ct_segmentation` (requires MONAI/PyTorch + installed bundle)
- One-command AI dependency setup: `scripts\setup_ai_env_windows.cmd` (Windows) / `scripts/setup_ai_env.py` (cross-platform)
- See `AI_SERVICE.md` for setup and safety notes

## Project structure

```text
medview/
  README.md
  requirements.txt
  run.py
  sample_data/
    CT-MONO2-16-brain.dcm
  medview/
    __init__.py
    __main__.py
    app.py
    main_window.py
    dicom_loader.py        # DICOM loading + pixel pipeline (lazy pixels, W/L, LUT)
    series_model.py        # Patient/Study/Series grouping and sorting
    viewport.py            # QGraphicsView 2D viewport (W/L, pan, zoom, measurements)
    measurements.py        # Length/angle/ROI graphics items
    icons.py               # Inline SVG icons for the UI
    pacs.py                # PACS C-ECHO/C-FIND/C-GET helpers (pynetdicom)
    widgets/
      __init__.py
      study_browser.py     # Study/series tree panel
      tools_panel.py       # Icon tool panel (measurements/actions)
      wl_panel.py          # Window/Level controls + presets
      metadata_panel.py    # DICOM tag table
      mpr_dialog.py        # Spacing-aware orthogonal MPR dialog
      pacs_dialog.py       # PACS Query/Retrieve dialog
```

## Requirements

- Python 3.10+
- PySide6
- pydicom
- numpy

Optional:
- `pynetdicom` (for PACS Query/Retrieve)
- `pylibjpeg` (+ plugins) or `python-gdcm` (for compressed DICOM transfer syntaxes)

## Setup / Environment Guide

See **`SETUP_ENVIRONMENT.md`** for the full setup guide (Windows/Linux/macOS, AI service environment, troubleshooting).

### Quick setup (viewer)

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
```

### Optional: AI segmentation environment (local MONAI service)

The AI service runs as a separate local process (FastAPI) so the GUI stays responsive.

```bat
:: Windows (recommended)
scripts\setup_ai_env_windows.cmd --torch cuda121
.venv-ai\Scripts\python.exe scripts\install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai\Scripts\python.exe scripts\check_gpu.py
.venv-ai\Scripts\python.exe scripts\start_ai_service.py
```

Cross-platform:

```bash
python scripts/setup_ai_env.py --venv .venv-ai --torch cuda121
.venv-ai/bin/python scripts/install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai/bin/python scripts/check_gpu.py
.venv-ai/bin/python scripts/start_ai_service.py
```

See **`AI_SERVICE.md`** for details, safety notes, and troubleshooting.

## Run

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

### Segmentation / MPR view notes

- **Segmentation:** right-click a view for Rotate/Flip/Reset; mouse wheel scrolls slices; Ctrl+wheel zooms; middle-drag pans; main toolbar Pan/Select/Length/ROI tools work in the segmentation tab.
- **MPR:** Select = crosshair navigation, Pan = drag pan, middle-drag pan, Ctrl+wheel zoom.

## Compile / Build (Standalone EXE)

See **`BUILD_NUITKA.md`** for the full compile/build guide.

For codebase architecture and extension instructions (including adding MONAI bundles), see **`DEVELOPER_GUIDE.md`**.

### Windows (Nuitka, one-file EXE)

```bat
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -U nuitka ordered-set zstandard
build_windows_nuitka.cmd
```

Output:

```text
build\MedView.exe
```

Notes:
- Build the Windows `.exe` on **Windows** (Nuitka compiles for the host OS).
- The AI service is a separate local Python service/process (not bundled into the GUI exe). Run it from `.venv-ai` as documented in `SETUP_ENVIRONMENT.md` / `AI_SERVICE.md`.
- Optional installer: `installer_windows.iss` (Inno Setup).

### Linux (optional)

```bash
python3 -m pip install -U nuitka ordered-set zstandard
bash build_linux_nuitka.sh
```

## App icon

The app uses a radiological brain CT themed icon:
- `medview/resources/app_icon.png`
- `medview/resources/app_icon.ico` (Windows)

## Notes / limitations

- MPR is orthogonal numpy reslicing with spacing-aware aspect ratio and crosshairs (no oblique MPR, no full 3D volume rendering).
- PACS uses C-GET for retrieval (C-MOVE requires local SCP configuration and is not included in this dialog).
- Multi-frame DICOMs are displayed as the first frame (MVP behavior).
- Compressed transfer syntaxes require optional decoder packages.
- The viewer is a prototype and **not for clinical diagnosis**.

## Suggested next steps

1. Full orientation-aware MPR/3D (VTK) with oblique reslicing.
2. C-MOVE + local Storage SCP for broader PACS compatibility.
3. Measurement persistence/export (CSV/JSON, DICOM SR/PR).
4. Hanging protocols / multi-viewport compare layout.
5. Segmentation overlays and ROI mask export.
