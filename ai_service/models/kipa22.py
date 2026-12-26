"""Pinned KiPA22 baseline artifacts and local research-use acknowledgment."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

MODEL_ID = "kipa22_renal_structures"
HUB_REPO_ID = "KiPA2022/kipa22"
MODEL_REVISION = "fcad1ed385f76780b4462de332c972a8d5dd41ec"
MODEL_CODE_FILENAME = "DenseBiasNet_state_b_deeper.py"
CHECKPOINT_FILENAME = "DenseBiasNet_epoch_200.pth"
INSTALL_MANIFEST = "medview_install.json"
NOTICE_FILENAME = "UPSTREAM_NOTICE.txt"
REQUIRED_FILES = (MODEL_CODE_FILENAME, CHECKPOINT_FILENAME, NOTICE_FILENAME)
LABELS = {
    "1": "Kidney",
    "2": "Tumor",
    "3": "Renal artery",
    "4": "Renal vein",
}

# Git blob IDs and sizes at MODEL_REVISION; downloads are refused on any mismatch.
ARTIFACTS = {
    MODEL_CODE_FILENAME: (
        "BASELINES/models/DenseBiasNet_state_b_deeper.py",
        14943,
        "f6146f9f5c9b625e5a8b2360bf8ea978ddc83f20",
    ),
    CHECKPOINT_FILENAME: (
        "BASELINES/weights/DenseBiasNet_epoch_200.pth",
        26104693,
        "b574f2aba1f105e1be14992d429c700f07c3847d",
    ),
}


def model_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / MODEL_ID


def checkpoint_path(models_dir: str | Path) -> Path:
    return model_root(models_dir) / CHECKPOINT_FILENAME


def verify_artifact(path: str | Path, filename: str) -> bool:
    """Verify a downloaded artifact against its pinned Git blob ID and size."""
    spec = ARTIFACTS.get(filename)
    if spec is None:
        return False
    _, expected_size, expected_sha = spec
    artifact_path = Path(path)
    try:
        if artifact_path.stat().st_size != expected_size:
            return False
        digest = hashlib.sha1(f"blob {expected_size}\0".encode("ascii"))
        with artifact_path.open("rb") as artifact:
            for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == expected_sha
    except OSError:
        return False


def is_installed(models_dir: str | Path) -> bool:
    root = model_root(models_dir)
    try:
        manifest = json.loads((root / INSTALL_MANIFEST).read_text(encoding="utf-8"))
        return (
            isinstance(manifest, dict)
            and manifest.get("repo_id") == HUB_REPO_ID
            and manifest.get("revision") == MODEL_REVISION
            and manifest.get("artifact_shas") == {
                name: values[2] for name, values in ARTIFACTS.items()
            }
            and all((root / name).is_file() and (root / name).stat().st_size > 0 for name in REQUIRED_FILES)
        )
    except (OSError, json.JSONDecodeError):
        return False


def license_is_accepted(record: Any) -> bool:
    return (
        bool(getattr(record, "license_accepted", False))
        and getattr(record, "license_accepted_revision", "") == MODEL_REVISION
    )


def _download_artifact(root: Path, filename: str) -> None:
    remote_path, expected_size, expected_sha = ARTIFACTS[filename]
    url = f"https://raw.githubusercontent.com/{HUB_REPO_ID}/{MODEL_REVISION}/{remote_path}"
    target = root / filename
    digest = hashlib.sha1(f"blob {expected_size}\0".encode("ascii"))
    size = 0
    try:
        with urlopen(url, timeout=120) as response, target.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > expected_size:
                    raise RuntimeError(f"Downloaded KiPA22 artifact is larger than expected: {filename}")
                digest.update(chunk)
                output.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if size != expected_size or digest.hexdigest() != expected_sha:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded KiPA22 artifact failed integrity verification: {filename}")


def install(models_dir: str | Path) -> Path:
    """Download only the pinned baseline code and checkpoint into a staging dir."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    root = model_root(models_dir)
    if is_installed(models_dir):
        return root
    if root.exists():
        raise RuntimeError(
            f"Incomplete KiPA22 directory exists at {root}; move it aside before retrying the install."
        )

    stage = Path(tempfile.mkdtemp(prefix=".kipa22-install-", dir=models_dir))
    try:
        for filename in ARTIFACTS:
            _download_artifact(stage, filename)
        (stage / NOTICE_FILENAME).write_text(
            "Source: https://github.com/KiPA2022/kipa22\n"
            f"Pinned source revision: {MODEL_REVISION}\n"
            "The upstream repository does not publish a separate license file for these baseline "
            "code/weight artifacts. KiPA22 challenge rules require users to agree to the dataset's "
            "CC BY-NC-ND 3.0 terms; confirm that you have permission to use these model artifacts "
            "for your intended non-commercial research use.\n"
            "The MedView installer records only your local acknowledgment; it does not grant rights.\n",
            encoding="utf-8",
        )
        (stage / INSTALL_MANIFEST).write_text(
            json.dumps(
                {
                    "repo_id": HUB_REPO_ID,
                    "revision": MODEL_REVISION,
                    "checkpoint": CHECKPOINT_FILENAME,
                    "model_code": MODEL_CODE_FILENAME,
                    "artifact_shas": {name: values[2] for name, values in ARTIFACTS.items()},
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
