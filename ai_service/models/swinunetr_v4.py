"""Pinned SwinUNETR V4 liver and tumor checkpoint."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

MODEL_ID = "swinunetr_v4_liver_tumor"
HUB_REPO_ID = "Wafaamidouni/swinunetr-liver-tumor"
MODEL_REVISION = "607cca0fefd01cdc2a1f7788c81676434c62121d"
CHECKPOINT_FILENAME = "swin_best_model_v4.pt"
CHECKPOINT_SIZE = 256346264
CHECKPOINT_SHA256 = "bc92dedd4c4d8b033f82028d23db53db87a8ee5e152bbb3404e92f6dfa945c9b"
LICENSE_REPO = "wafamidouni1/liver-tumor-segmentation"
LICENSE_REVISION = "660001559d071229a760c13c97d6766c1b7a0b8d"
LICENSE_URL = (
    f"https://raw.githubusercontent.com/{LICENSE_REPO}/{LICENSE_REVISION}/LICENSE"
)
LICENSE_FILENAME = "LICENSE"
MODEL_CARD_FILENAME = "MODEL_CARD.md"
INSTALL_MANIFEST = "medview_install.json"
LABELS = {"1": "Liver", "2": "Liver tumor"}


def model_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / MODEL_ID


def checkpoint_path(models_dir: str | Path) -> Path:
    return model_root(models_dir) / CHECKPOINT_FILENAME


def license_is_accepted(record: Any) -> bool:
    return (
        bool(getattr(record, "license_accepted", False))
        and getattr(record, "license_accepted_revision", "") == MODEL_REVISION
    )


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_checkpoint(path: Path) -> bool:
    try:
        return (
            path.stat().st_size == CHECKPOINT_SIZE
            and _checkpoint_sha256(path) == CHECKPOINT_SHA256
        )
    except OSError:
        return False


def is_installed(models_dir: str | Path) -> bool:
    return _is_installed_root(model_root(models_dir))


def _is_installed_root(root: Path) -> bool:
    try:
        manifest = json.loads((root / INSTALL_MANIFEST).read_text(encoding="utf-8"))
        checkpoint = root / CHECKPOINT_FILENAME
        return (
            isinstance(manifest, dict)
            and manifest.get("model_repo") == HUB_REPO_ID
            and manifest.get("model_revision") == MODEL_REVISION
            and manifest.get("checkpoint_sha256") == CHECKPOINT_SHA256
            and manifest.get("license_repo_revision") == LICENSE_REVISION
            and checkpoint.is_file()
            and checkpoint.stat().st_size == CHECKPOINT_SIZE
            and (root / LICENSE_FILENAME).is_file()
            and (root / LICENSE_FILENAME).stat().st_size > 0
            and (root / MODEL_CARD_FILENAME).is_file()
            and (root / MODEL_CARD_FILENAME).stat().st_size > 0
        )
    except (OSError, json.JSONDecodeError):
        return False


def _download_license(path: Path) -> None:
    request = Request(LICENSE_URL, headers={"User-Agent": "MedView"})
    with urlopen(request, timeout=60) as response, path.open("wb") as license_file:
        shutil.copyfileobj(response, license_file)
    text = path.read_text(encoding="utf-8")
    if "MIT License" not in text or "MEDICAL DISCLAIMER:" not in text:
        raise RuntimeError("SwinUNETR V4 upstream license or medical disclaimer is missing")


def install(models_dir: str | Path) -> Path:
    """Download and verify the pinned V4 checkpoint and its upstream terms."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    root = model_root(models_dir)
    if is_installed(models_dir):
        return root
    if root.exists():
        raise RuntimeError(
            f"Incomplete SwinUNETR V4 directory exists at {root}; "
            "move it aside before retrying the install."
        )

    stage = Path(tempfile.mkdtemp(prefix=".swin-", dir=models_dir))
    download_dir = stage / "download"
    download_dir.mkdir()
    try:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on the AI environment
            raise RuntimeError(
                "huggingface_hub is required to download SwinUNETR V4 "
                "(install the AI-service dependencies and restart the service): "
                f"{exc}"
            ) from exc

        snapshot_download(
            repo_id=HUB_REPO_ID,
            revision=MODEL_REVISION,
            allow_patterns=[CHECKPOINT_FILENAME, "README.md"],
            local_dir=str(download_dir),
        )
        downloaded_checkpoint = download_dir / CHECKPOINT_FILENAME
        downloaded_card = download_dir / "README.md"
        if not _verify_checkpoint(downloaded_checkpoint):
            raise RuntimeError("SwinUNETR V4 checkpoint failed size or SHA-256 verification")
        if not downloaded_card.is_file() or downloaded_card.stat().st_size == 0:
            raise RuntimeError("SwinUNETR V4 download is missing its model card")

        shutil.move(str(downloaded_checkpoint), str(stage / CHECKPOINT_FILENAME))
        shutil.move(str(downloaded_card), str(stage / MODEL_CARD_FILENAME))
        _download_license(stage / LICENSE_FILENAME)
        shutil.rmtree(download_dir, ignore_errors=True)
        (stage / INSTALL_MANIFEST).write_text(
            json.dumps(
                {
                    "model_repo": HUB_REPO_ID,
                    "model_revision": MODEL_REVISION,
                    "checkpoint": CHECKPOINT_FILENAME,
                    "checkpoint_sha256": CHECKPOINT_SHA256,
                    "license_repo": LICENSE_REPO,
                    "license_repo_revision": LICENSE_REVISION,
                    "license": LICENSE_FILENAME,
                    "model_card": MODEL_CARD_FILENAME,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if not _is_installed_root(stage):
            raise RuntimeError("SwinUNETR V4 installation did not produce its required files")
        stage.rename(root)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return root
