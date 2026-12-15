#!/usr/bin/env python3
"""Start the MedView AI service."""
from __future__ import annotations
import os
import sys
from pathlib import Path

# scripts/ai/<this file> -> project root is parents[2]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _check_deps() -> list[str]:
    missing = []
    for mod in ["fastapi", "uvicorn", "pydantic", "numpy"]:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    return missing


if __name__ == "__main__":
    missing = _check_deps()
    if missing:
        print("ERROR: Missing AI service dependencies in this Python environment:")
        for m in missing:
            print(f"  - {m}")
        print()
        print(f"Python: {sys.executable}")
        print("Fix:")
        print("  pip install -r ai_service/requirements.txt")
        print("Or run the full setup:")
        print("  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121")
        sys.exit(1)

    from ai_service.config import load_config
    from ai_service.main import main

    cfg = load_config()
    print(f"Starting MedView AI service on http://{cfg.host}:{cfg.port}/api/v1")
    print(f"Python: {sys.executable}")
    print(f"Data dir: {cfg.data_dir}")
    print(f"Models dir: {cfg.models_dir}")
    main()
