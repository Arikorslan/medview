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

## Setup

```bash
cd medview
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
# Optional:
# pip install pynetdicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
```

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

## App icon

The app uses a radiological brain CT themed icon:
- `medview/resources/app_icon.png`
- `medview/resources/app_icon.ico` (Windows)

## Build standalone / installable EXE (Nuitka)

See **`BUILD_NUITKA.md`** for full instructions.

Quick Windows build (from project root):

```bat
build_windows_nuitka.cmd
```

This produces `build\MedView.exe` (standalone one-file, no console, app icon).  
An Inno Setup installer script is also included: `installer_windows.iss`.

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
