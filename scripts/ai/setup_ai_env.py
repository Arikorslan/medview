#!/usr/bin/env python3
"""Create/update a dedicated AI-service virtual environment and install dependencies.

This keeps MONAI/PyTorch separate from the GUI environment (recommended).

Examples:
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cpu
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch skip   # if torch already installed
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-nnunet
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-r-super
  python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-swinunetr-v4

Torch options:
  cpu      -> official CPU wheels
  cuda121  -> CUDA 12.1 wheels (common for NVIDIA RTX 40-series; recommended starting point)
  cuda118  -> CUDA 11.8 wheels
  skip     -> do not install torch
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

# scripts/ai/<this file> -> project root is parents[2]
ROOT = Path(__file__).resolve().parents[2]

TORCH_INDEX = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "cuda118": "https://download.pytorch.org/whl/cu118",
    "cuda121": "https://download.pytorch.org/whl/cu121",
    "cuda124": "https://download.pytorch.org/whl/cu124",
}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(cwd) if cwd else None)


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", default=str(ROOT / ".venv-ai"), help="Path to AI virtualenv (default: .venv-ai)")
    ap.add_argument("--torch", default="cuda121", choices=["cpu", "cuda118", "cuda121", "cuda124", "skip"],
                    help="PyTorch wheel type to install (default: cuda121)")
    ap.add_argument("--skip-monai", action="store_true", help="Do not install MONAI")
    ap.add_argument("--skip-simpleitk", action="store_true", help="Do not install SimpleITK")
    ap.add_argument(
        "--with-totalsegmentator",
        action="store_true",
        help="Install optional TotalSegmentator runtime in addition to MONAI",
    )
    ap.add_argument(
        "--with-nnunet",
        action="store_true",
        help="Install the optional nnU-Net v2 runtime (nnunetv2 + huggingface_hub) for published checkpoints",
    )
    ap.add_argument(
        "--with-r-super",
        action="store_true",
        help="Install the optional R-Super inference dependencies without replacing the selected PyTorch build",
    )
    ap.add_argument(
        "--with-swinunetr-v4",
        action="store_true",
        help="Pin MONAI 1.5.2 for the SwinUNETR V4 liver/tumor checkpoint",
    )
    ap.add_argument("--upgrade-pip", action="store_true", default=True, help="Upgrade pip/setuptools/wheel first")
    args = ap.parse_args()
    if args.with_swinunetr_v4 and args.skip_monai:
        ap.error("--with-swinunetr-v4 cannot be combined with --skip-monai")

    venv_dir = Path(args.venv).resolve()
    py = sys.executable

    print(f"Project root: {ROOT}")
    print(f"Target venv:  {venv_dir}")
    print(f"Platform:     {platform.platform()}")
    print()

    if not venv_dir.exists():
        run([py, "-m", "venv", str(venv_dir)])
    else:
        print(f"Using existing venv: {venv_dir}")

    vpy = venv_python(venv_dir)
    if not vpy.exists():
        raise SystemExit(f"Venv python not found: {vpy}")

    if args.upgrade_pip:
        run([str(vpy), "-m", "pip", "install", "-U", "pip", "setuptools", "wheel"])

    # Base AI service deps
    run([str(vpy), "-m", "pip", "install", "-r", str(ROOT / "ai_service" / "requirements.txt")])

    # Optional runtime deps
    if not args.skip_simpleitk:
        run([str(vpy), "-m", "pip", "install", "SimpleITK"])

    # Torch (platform/CUDA specific)
    if args.torch != "skip":
        index = TORCH_INDEX[args.torch]
        print(f"\nInstalling PyTorch ({args.torch}) from {index}")
        run([str(vpy), "-m", "pip", "install", "torch", "torchvision", "--index-url", index])
    else:
        print("Skipping torch install (--torch skip)")

    # MONAI (+ common optional deps needed by bundle CLI / NIfTI / workflows)
    if not args.skip_monai:
        # Install MONAI after torch so it can detect the environment.
        # Include common extras used by MONAI bundles (fire is required by `monai.bundle run`).
        run([str(vpy), "-m", "pip", "install", "-U", "monai", "fire", "nibabel", "scikit-image"])
        # Best-effort: ignite is useful for some bundle workflows (optional).
        try:
            run([str(vpy), "-m", "pip", "install", "-U", "pytorch-ignite"])
        except Exception as e:
            print(f"Warning: could not install pytorch-ignite (optional): {e}")
    else:
        print("Skipping MONAI install (--skip-monai)")

    if args.with_swinunetr_v4:
        run([str(vpy), "-m", "pip", "install", "monai==1.5.2"])

    if args.with_totalsegmentator:
        # Optional: keep this out of the default AI environment because the
        # nnU-Net runtime adds substantial dependencies and model weights are
        # fetched by TotalSegmentator on first inference.
        # Avoid `-U` here: it could replace the specifically selected PyTorch
        # CUDA/CPU wheel while resolving TotalSegmentator's dependencies.
        run([str(vpy), "-m", "pip", "install", "TotalSegmentator"])

    if args.with_nnunet:
        # Optional: the published-checkpoint backend runs the official
        # nnUNetv2_predict CLI. huggingface_hub is what installs the weights into
        # the MedView models directory. Weights are NOT downloaded here.
        # 2.9.0 is the first release that reads safetensors checkpoints, which
        # is the format the published KiTS21 weights ship in. It also requires
        # Python 3.11+.
        run([str(vpy), "-m", "pip", "install", "nnunetv2>=2.9.0", "huggingface_hub"])

    if args.with_r_super:
        # Upstream pins torch==2.1.0. Do not install that pin here: it could
        # replace the CUDA/CPU build selected above and break other runtimes.
        run([
            str(vpy), "-m", "pip", "install",
            "einops==0.6.0",
            "PyYAML==6.0",
            "scikit-image==0.20.0",
            "scikit-learn==1.2.2",
            "timm==0.6.12",
            "tqdm==4.65.0",
            "matplotlib==3.8.4",
            "scipy",
            "pandas",
            "tensorboard",
            "batchgenerators",
            "cvxpy",
            "seaborn",
            "nibabel",
        ])

    print("\n=== Setup complete ===")
    print(f"AI env python: {vpy}")
    print()
    print("Next steps:")
    if os.name == "nt":
        print(f"  {venv_dir}\\Scripts\\activate")
        print("  python scripts\\ai\\check_gpu.py")
        print("  python scripts\\ai\\start_ai_service.py --host 127.0.0.1 --port 8765")
    else:
        print(f"  source {venv_dir}/bin/activate")
        print("  python scripts/ai/check_gpu.py")
        print("  python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765")
    print("  # Install the spleen MONAI bundle (after MONAI is installed):")
    if os.name == "nt":
        print("  python scripts\\ai\\install_ai_model_bundle.py spleen_ct_segmentation")
    else:
        print("  python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation")
    print()
    print("If CUDA is not detected after install, confirm your NVIDIA driver and install the matching PyTorch CUDA wheel.")
    print("For RTX 4050 on Windows, --torch cuda121 is usually a good default.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
