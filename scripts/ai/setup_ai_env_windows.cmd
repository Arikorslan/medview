@echo off
setlocal
REM Create a dedicated AI virtual environment and install MONAI/PyTorch dependencies.
REM Run from anywhere:
REM   scripts\ai\setup_ai_env_windows.cmd
REM Optional args are passed through to setup_ai_env.py (e.g. --torch cpu --with-totalsegmentator)

cd /d "%~dp0\..\.."
echo === MedView AI environment setup ===
echo.
echo Default: installs PyTorch CUDA 12.1 + MONAI + SimpleITK into .venv-ai
echo Use --torch cpu for CPU-only, or --torch skip if torch is already installed.
echo.

python scripts\ai\setup_ai_env.py --venv .venv-ai --torch cuda121 %*
if errorlevel 1 (
  echo.
  echo Setup failed. See messages above.
  exit /b 1
)

echo.
echo === Done ===
echo Activate with: .venv-ai\Scripts\activate
echo Then check:    python scripts\ai\check_gpu.py
echo Start service: python scripts\ai\start_ai_service.py --host 127.0.0.1 --port 8765
endlocal
