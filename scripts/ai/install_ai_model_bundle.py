#!/usr/bin/env python3
"""Download a MONAI bundle into the local MedView AI models directory.

This must be run in the AI service environment (where MONAI is installed).

Examples:
  python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
  python scripts/ai/install_ai_model_bundle.py wholeBody_ct_segmentation --models-dir data/models
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# scripts/ai/<this file> -> project root is parents[2]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_service.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_name", help="MONAI bundle name (e.g. spleen_ct_segmentation)")
    ap.add_argument("--models-dir", default=None, help="Models directory (default: AI service config)")
    args = ap.parse_args()

    cfg = load_config()
    models_dir = Path(args.models_dir).resolve() if args.models_dir else cfg.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Models dir: {models_dir}")
    print(f"Bundle:     {args.bundle_name}")
    print()

    try:
        from monai.bundle import download  # type: ignore
    except Exception as e:
        print("ERROR: MONAI is not installed in this Python environment.")
        print(f"Import error: {e}")
        print("Install MONAI first (see scripts/setup_ai_env.py or AI_SERVICE.md).")
        return 2

    try:
        download(name=args.bundle_name, bundle_dir=str(models_dir))
    except Exception as e:
        print(f"ERROR: Bundle download failed: {e}")
        return 1

    bundle_dir = models_dir / args.bundle_name
    if bundle_dir.exists():
        print(f"\nInstalled bundle at: {bundle_dir}")
    else:
        print(f"\nDownload command finished, but bundle directory was not found at: {bundle_dir}")
        print("Check the bundle name and MONAI bundle catalog.")
        return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
