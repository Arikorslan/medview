# Scripts

Helper scripts for running/building the viewer and the local AI service.

## Viewer/build

- `build_windows_nuitka.cmd` / `build_windows_nuitka.ps1` — build Windows standalone EXE (Nuitka)
- `build_linux_nuitka.sh` — Linux Nuitka build

## AI service / environment

- `setup_ai_env_windows.cmd` / `setup_ai_env_windows.ps1` — create `.venv-ai` and install AI deps (Windows)
- `setup_ai_env.py` / `setup_ai_env.sh` — cross-platform AI env setup
- `start_ai_service.py` — start local FastAPI AI service
- `stop_ai_service.py` — stop local AI service
- `check_gpu.py` — print torch/CUDA/MONAI availability
- `install_ai_model_bundle.py` — download/install a MONAI bundle into `data/models`

## Typical AI setup

```bat
scripts\setup_ai_env_windows.cmd --torch cuda121
.venv-ai\Scripts\python.exe scripts\install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai\Scripts\python.exe scripts\check_gpu.py
.venv-ai\Scripts\python.exe scripts\start_ai_service.py
```

See `../DEVELOPER_GUIDE.md` and `../AI_SERVICE.md`.
