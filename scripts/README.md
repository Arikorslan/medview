# Scripts

Helper scripts for building the viewer and running the local AI service.

## Layout

```text
scripts/
  build/   Build/packaging scripts (Nuitka + Windows installer)
  ai/      AI environment setup, MONAI bundle install, and AI service helpers
```

## Build / packaging (`scripts/build/`)

- `scripts/build/build_windows_nuitka.cmd` / `scripts/build/build_windows_nuitka.ps1` — build a Windows standalone EXE (Nuitka)
- `scripts/build/build_linux_nuitka.sh` — build a Linux standalone binary (Nuitka)
- `scripts/build/installer_windows.iss` — Inno Setup installer script (Windows)

All build scripts resolve the project root automatically, so you can run them from the project root:

```bat
scripts\build\scripts/build/build_windows_nuitka.cmd
```

```bash
bash scripts/build/build_linux_nuitka.sh
```

## AI service / environment (`scripts/ai/`)

- `setup_ai_env_windows.cmd` / `setup_ai_env_windows.ps1` — create `.venv-ai` and install AI deps (Windows)
- `setup_ai_env.py` / `setup_ai_env.sh` — cross-platform AI env setup
- `start_ai_service.py` — start local FastAPI AI service
- `stop_ai_service.py` — stop hint (service is managed by the viewer)
- `check_gpu.py` — print torch/CUDA/MONAI availability; `/system` also reports TotalSegmentator version when installed
- `install_ai_model_bundle.py` — download/install a MONAI bundle into the configured models directory (default `~/.medview_ai/models`)

## Typical AI setup (Windows)

```bat
scripts\ai\setup_ai_env_windows.cmd --torch cuda121 --with-totalsegmentator
.venv-ai\Scripts\python.exe scripts\ai\install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai\Scripts\python.exe scripts\ai\check_gpu.py
.venv-ai\Scripts\python.exe scripts\ai\start_ai_service.py
```

## Typical AI setup (Linux/macOS)

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
.venv-ai/bin/python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
.venv-ai/bin/python scripts/ai/check_gpu.py
.venv-ai/bin/python scripts/ai/start_ai_service.py
```

See also: [Developer Guide](../docs/DEVELOPER_GUIDE.md) and [AI Service](../docs/AI_SERVICE.md).
