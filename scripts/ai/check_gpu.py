#!/usr/bin/env python3
"""Check AI runtime/GPU availability for the MedView AI service."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path

# scripts/ai/<this file> -> project root is parents[2]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_service.engine.device_manager import detect_environment


def main() -> int:
    info = detect_environment("auto").to_dict()
    info["python_executable"] = sys.executable
    info["python_version"] = sys.version.split()[0]
    info["platform"] = platform.platform()
    info["nvidia_smi"] = shutil.which("nvidia-smi") or ""

    # Extra torch diagnostics
    try:
        import torch  # type: ignore
        info["torch_version"] = getattr(torch, "__version__", "")
        info["torch_cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        info["torch_cuda_is_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["torch_cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch_import_error"] = str(e)

    try:
        import monai  # type: ignore
        info["monai_version"] = getattr(monai, "__version__", "")
    except Exception as e:
        info["monai_import_error"] = str(e)

    print(json.dumps(info, indent=2))

    if not info.get("torch_available"):
        print("\n[DIAGNOSIS] PyTorch is not installed in this Python environment.")
        print("Fix: run scripts/setup_ai_env_windows.cmd (Windows) or scripts/setup_ai_env.py --torch cuda121")
        print("Make sure you are using the AI env Python (.venv-ai), not the GUI/system Python.")
    elif not info.get("cuda_available"):
        print("\n[DIAGNOSIS] PyTorch is installed but CUDA is not available.")
        print("Common causes:")
        print(" - CPU-only PyTorch wheel installed (most common). Reinstall torch with CUDA:")
        print("     pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        print(" - NVIDIA driver missing/outdated. Check: nvidia-smi")
        print(" - You are running check_gpu.py in the wrong Python env (not .venv-ai).")
        print(" - PyTorch CUDA version doesn't match your driver.")
        print(f"Python used: {sys.executable}")
        if info.get("nvidia_smi"):
            print(f"nvidia-smi found: {info['nvidia_smi']}")
        else:
            print("nvidia-smi not found on PATH (driver may not be installed or PATH not set).")
    else:
        print("\n[OK] CUDA is available. AI service can use GPU.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
