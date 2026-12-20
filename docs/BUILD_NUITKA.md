# MedView Compile / Build Guide (Nuitka)

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

This guide explains how to compile MedView into a standalone desktop application using **Nuitka**.

> **Important:** A Windows `.exe` must be built **on Windows**. Building on Linux/macOS produces a Linux/macOS binary. This Linux workspace cannot produce a Windows `.exe`.

## 1) Prerequisites

### Windows (for MedView.exe)
- **Python 3.10+** (3.11/3.12 recommended)
- **pip** (latest)
- **C compiler** (Nuitka can download MSVC/MinGW automatically if prompted)
- Enough disk space (Nuitka builds can use several GB temporarily)

### All platforms
- Project source (folder containing `run.py`, `requirements.txt`, `medview/`)
- Internet access for first-time dependency downloads

## 2) Set up the build environment

Open a terminal in the project root (where `run.py` is).

### Windows (CMD)
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -r requirements.txt
# Optional experimental Three.js / Qt WebEngine organ preview:
python -m pip install -r requirements-threejs.txt
python -m pip install -U nuitka ordered-set zstandard
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
# Optional experimental Three.js / Qt WebEngine organ preview:
python -m pip install -r requirements-threejs.txt
python -m pip install -U nuitka ordered-set zstandard
```

### Linux (for a Linux binary)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
# Optional experimental Three.js / Qt WebEngine organ preview:
python -m pip install -r requirements-threejs.txt
python -m pip install -U nuitka ordered-set zstandard
# Nuitka on Linux may also require: patchelf ccache (distro packages)
# Ubuntu/Debian: sudo apt-get install -y patchelf ccache
```

## 3) Compile (Windows) — one-file EXE

### Option A: build script (recommended)

**CMD:**
```bat
scripts/build/build_windows_nuitka.cmd
```

**PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build\build_windows_nuitka.ps1
```

### Option B: manual Nuitka command

```bat
python -m nuitka ^
  --standalone ^
  --onefile ^
  --enable-plugin=pyside6 ^
  --windows-console-mode=disable ^
  --windows-icon-from-ico=medview\resources\app_icon.ico ^
  --include-data-dir=medview\resources=medview\resources ^
  --include-data-dir=sample_data=sample_data ^
  --include-package=medview ^
  --include-package-data=medview ^
  --output-dir=build ^
  --output-filename=MedView.exe ^
  --assume-yes-for-downloads ^
  run.py
```

### Output
- `build\MedView.exe`

The EXE is built with:
- PySide6 plugin enabled
- GUI mode (no console window)
- App icon: `medview/resources/app_icon.ico`
- Bundled resources: `medview/resources`, `sample_data` (includes the local Three.js modules and viewer page)
- Included packages: `medview`, `pydicom`, `numpy`, `highdicom` (and optional `pynetdicom` if installed)
- If `requirements-threejs.txt` is installed before building, verify the packaged PySide6 WebEngine/WebChannel runtime, QtWebEngineProcess/resources and the embedded viewer's loopback asset server in the produced binary.

## 4) Optional: standalone folder build (easier to debug)

Remove `--onefile` (keep `--standalone`) in the build script/command.

Pros:
- faster startup
- easier to inspect missing files
- less likely to trigger antivirus false positives

Output will be a folder under `build\` containing `MedView.exe` and dependencies.

## 5) Optional: Windows installer (Inno Setup)

After building `build\MedView.exe`:

1. Install [Inno Setup](https://jrsoftware.org/isinfo.php)
2. Open `scripts/build/installer_windows.iss`
3. Compile

Output:
- `build\installer\MedView-Setup-0.2.0.exe`

## 6) Linux build (optional)

```bash
bash scripts/build/build_linux_nuitka.sh
```

Output:
- `build/MedView`

Notes:
- Install `patchelf` if Nuitka reports it missing.
- The produced binary is for Linux, not Windows.

## 7) What to test after compiling

- App launches (no console window)
- Open a DICOM file/folder/ZIP/DICOMDIR
- W/L, pan, zoom, measurements
- MPR tab (axial/coronal/sagittal)
- Segmentation tab (draw/rotate/flip, export mask)
- If Three.js extras are installed: open **3D Slicer → Organ surfaces → Open Three.js preview · Experimental**, confirm WebChannel readiness, then verify the reported WebGL/ANGLE renderer. Do not accept software rendering as hardware validation.
- On target Windows/NVIDIA hardware, verify WebGL renderer details identify the expected GPU before validating a real TotalSegmentator liver NIfTI and linked MPR coordinates.
- PACS dialog opens (if `pynetdicom` installed)
- AI service panel opens (AI service itself runs as separate Python process; see `AI_SERVICE.md`)

## 8) Troubleshooting

- **Nuitka asks to download a compiler/tool:** allow it (`--assume-yes-for-downloads` is already set in scripts).
- **Missing module at runtime:** add `--include-package=<module>` to the build command.
- **Antivirus flags onefile EXE:** use standalone-folder build or sign the executable.
- **Build is slow:** use `ccache` (Linux) or keep the Nuitka cache between builds.
- **`patchelf` missing (Linux):** install it via your distro package manager.
- **AI service not included in EXE:** by design the AI service is a separate local Python service/process; run it from a Python environment (`.venv-ai`) as documented in `SETUP_ENVIRONMENT.md` / `AI_SERVICE.md`.

## 9) Source/package verification (this workspace)

Before building, you can sanity-check the source compiles:

```bash
python -m py_compile run.py medview/main_window.py medview/widgets/segmentation_dialog.py medview/widgets/mpr_workstation.py
```
