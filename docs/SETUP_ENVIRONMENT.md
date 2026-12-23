# MedView Setup & Environment Guide

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

This guide explains how to set up MedView on a clean machine for development/running, and how to prepare the optional local AI segmentation service.

> **Important:** MedView is a prototype/learning viewer and is **not intended for clinical diagnosis**. AI outputs (when enabled) are candidate masks and require human review.

---

## 1) System requirements

### Minimum (viewer only)
- **OS:** Windows 10/11 (recommended), Linux, or macOS
- **Python:** 3.10+ (3.11/3.12 recommended)
- **RAM:** 8 GB minimum (16 GB recommended for large CT series)
- **Disk:** ~1–2 GB for venv + dependencies (more for AI models)

### Optional (local AI segmentation service)
- **NVIDIA GPU (optional but recommended):** CUDA-capable GPU (e.g. RTX 4050 6GB works for supported MONAI bundle inference with appropriate settings)
- **NVIDIA driver:** recent driver compatible with your CUDA/PyTorch build
- **Extra disk:** model bundles + torch/monai dependencies can take several GB

---

## 2) Get the source

If you have the zip package (`MedView_PySide6.zip`), extract it:

```bat
:: Windows (PowerShell)
Expand-Archive -Path .\MedView_PySide6.zip -DestinationPath .\MedView_PySide6
cd .\MedView_PySide6\medview
```

```bash
# Linux/macOS
unzip MedView_PySide6.zip -d MedView_PySide6
cd MedView_PySide6/medview
```

The project root is the folder containing `run.py`, `requirements.txt`, and the `medview/` package.

---

## 3) Create a Python virtual environment (recommended)

### Windows (CMD)
```bat
cd /d path\to\medview
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
```

### Windows (PowerShell)
```powershell
cd path\to\medview
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

### Linux/macOS
```bash
cd /path/to/medview
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

To deactivate later:
```bash
deactivate
```

---

## 4) Install viewer dependencies

From the project root (with the venv activated):

```bash
pip install -r requirements.txt
```

### Optional DICOM/PACS dependencies

PACS networking (C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE):
```bash
pip install pynetdicom
```

Compressed DICOM transfer syntaxes (common JPEG/JPEG2000):
```bash
pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
```

An optional in-app Three.js surface preview is available from the Segmentation workspace. Install it with `python -m pip install -r requirements-3d.txt`; the core viewer modules are vendored locally and do not require a CDN. TotalSegmentator, mask review/editing, 2D MPR, and independent mesh reconstruction/export remain available.

---

## 5) Run MedView

```bash
python -m medview
```

Or:

```bash
python run.py
```

Open a file/folder on launch:

```bash
python -m medview path\to\file.dcm
python -m medview path\to\folder
```

---

## 6) Optional: Local AI segmentation service setup (MONAI + TotalSegmentator)

The AI service runs as a **separate local process** (FastAPI) and the GUI communicates with it over localhost. The viewer remains usable without AI.

### 6.1 Create AI environment (Windows, recommended)

From the project root:

```bat
scripts\ai\setup_ai_env_windows.cmd
```

This creates `.venv-ai` and installs AI dependencies (MONAI/PyTorch, SimpleITK by default). TotalSegmentator is an optional backend. For NVIDIA CUDA (RTX series), use:

```bat
scripts\ai\setup_ai_env_windows.cmd --torch cuda121
```

Options: `cuda121`, `cuda118`, `cuda124`, `cpu`, `skip`. To install the optional TotalSegmentator runtime as well, add `--with-totalsegmentator`; this preserves the selected PyTorch wheel. The upstream task weights can download on first inference.

### 6.2 Create AI environment (cross-platform)

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121
```

Use `--torch cpu` for CPU-only, or `--torch skip` if you want to install PyTorch manually. Add `--with-totalsegmentator` to include the optional nnU-Net runtime. For example:

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
```

The TotalSegmentator package is installed in the AI-service environment, not through the MONAI bundle installer. Its upstream model weights may be downloaded on first inference. MedView disables upstream anonymous usage statistics by default; set `MEDVIEW_AI_TOTALSEG_USAGE_STATS=1` in the service environment only if you explicitly want to opt in.

### 6.3 Install a MONAI bundle (example: spleen CT)

```bash
.venv-ai\Scripts\python.exe scripts\ai\install_ai_model_bundle.py spleen_ct_segmentation
```

Linux/macOS:
```bash
.venv-ai/bin/python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
```

### 6.4 Start the AI service

```bash
.venv-ai\Scripts\python.exe scripts\ai\start_ai_service.py
```

The service defaults to `http://127.0.0.1:8765`.

You can also start/stop it from the MedView GUI: **AI Service** menu / **Segmentation > AI** tab.

### 6.5 Verify GPU / environment

```bash
.venv-ai\Scripts\python.exe scripts\ai\check_gpu.py
```

This reports Python, torch, CUDA availability, GPU name, and MONAI availability.

### 6.6 Common AI setup issues

- **`CUDA available: False` on an NVIDIA GPU:** PyTorch CPU build is installed in `.venv-ai`. Reinstall torch with the CUDA wheel:
  ```bat
  .venv-ai\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
  Then restart the AI service.

- **`No module named 'fire'` / bundle errors:** install missing deps in `.venv-ai`:
  ```bat
  .venv-ai\Scripts\python.exe -m pip install fire nibabel scikit-image
  ```
  Then restart the AI service.

- **Service starts but model unavailable:** install the bundle (step 6.3) and click **Refresh Models** in the GUI.

- **Port already in use / old service running:** stop the existing service (GUI Stop button, or `scripts/ai/stop_ai_service.py`) and start again.

- **Spleen model gives poor/no mask:** confirm the input is a compatible abdominal CT series; confirm GPU torch + MONAI bundle are installed; restart the AI service after updating code/deps. AI masks are experimental and must be reviewed manually.

---

## 7) Build / Compile (standalone app)

See **`BUILD_NUITKA.md`** for the full compile/build guide (Windows EXE via Nuitka, optional Inno Setup installer).

Quick Windows build:

```bat
python -m pip install -U nuitka ordered-set zstandard
scripts/build/build_windows_nuitka.cmd
```

Output: `build\MedView.exe`

---

## 8) Development checks

Compile-check Python sources:

```bash
python -m py_compile medview/main_window.py medview/widgets/segmentation_dialog.py medview/widgets/mpr_workstation.py
```

Run AI service smoke tests (from project root):

```bash
python -m pytest ai_service/tests/test_api_smoke.py -v
python -m pytest ai_service/tests/test_io_and_adapters.py -v
```

Note: some tests may skip if optional deps (SimpleITK/nibabel) are not installed.
