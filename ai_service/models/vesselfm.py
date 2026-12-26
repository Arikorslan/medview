"""Pinned VesselFM checkpoint install and license metadata."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

MODEL_ID = "vesselfm_ct_vessels"
HUB_REPO_ID = "bwittmann/vesselFM"
MODEL_REVISION = "60fe0454ab8718e766e96390e13f1a199b5f6148"
CHECKPOINT_FILENAME = "vesselFM_all.pt"
LICENSE_FILENAME = "LICENSE"
REQUIRED_FILES = (CHECKPOINT_FILENAME, LICENSE_FILENAME, "README.md", "meta.yaml")
INSTALL_MANIFEST = "medview_install.json"
LABELS = {"1": "Vessel network"}


def model_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / MODEL_ID


def checkpoint_path(models_dir: str | Path) -> Path:
    return model_root(models_dir) / CHECKPOINT_FILENAME


def is_installed(models_dir: str | Path) -> bool:
    root = model_root(models_dir)
    try:
        manifest = json.loads((root / INSTALL_MANIFEST).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        return (
            manifest.get("repo_id") == HUB_REPO_ID
            and manifest.get("revision") == MODEL_REVISION
            and all((root / name).is_file() and (root / name).stat().st_size > 0 for name in REQUIRED_FILES)
        )
    except (OSError, json.JSONDecodeError):
        return False


def license_is_accepted(record: Any) -> bool:
    return (
        bool(getattr(record, "license_accepted", False))
        and getattr(record, "license_accepted_revision", "") == MODEL_REVISION
    )


def install(models_dir: str | Path) -> Path:
    """Download the pinned inference checkpoint and its license atomically."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    root = model_root(models_dir)
    if is_installed(models_dir):
        return root
    if root.exists():
        raise RuntimeError(
            f"Incomplete VesselFM directory exists at {root}; move it aside before retrying the install."
        )

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the AI environment
        raise RuntimeError(
            "huggingface_hub is required to download VesselFM "
            "(install the AI-service dependencies and restart the service): "
            f"{exc}"
        ) from exc

    stage = Path(tempfile.mkdtemp(prefix=".vesselfm-install-", dir=models_dir))
    try:
        snapshot_download(
            repo_id=HUB_REPO_ID,
            revision=MODEL_REVISION,
            allow_patterns=list(REQUIRED_FILES),
            local_dir=str(stage),
        )
        missing = [
            name for name in REQUIRED_FILES
            if not (stage / name).is_file() or (stage / name).stat().st_size == 0
        ]
        if missing:
            raise RuntimeError(f"Downloaded VesselFM files are incomplete: {', '.join(missing)}")

        (stage / INSTALL_MANIFEST).write_text(
            json.dumps(
                {
                    "repo_id": HUB_REPO_ID,
                    "revision": MODEL_REVISION,
                    "checkpoint": CHECKPOINT_FILENAME,
                    "license": LICENSE_FILENAME,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stage.rename(root)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return root
