"""Pinned R-Super Merlin-Cancer-Super model and upstream inference source."""
from __future__ import annotations

import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

MODEL_ID = "r_super_merlin_cancer"
HUB_REPO_ID = "AbdomenAtlas/Merlin-Cancer-Super"
MODEL_REVISION = "493d3aafbb783418a3cc4da0f416feb9d7b439ff"
SOURCE_REPO_URL = "https://github.com/MrGiovanni/R-Super"
SOURCE_REVISION = "ebb604f121ad2432bbcf2cb0e1e952b844feae7d"
SOURCE_ARCHIVE_URL = f"https://codeload.github.com/MrGiovanni/R-Super/zip/{SOURCE_REVISION}"
CHECKPOINT_RELATIVE_PATH = Path("checkpoint") / "fold_0_latest.pth"
LABELS_RELATIVE_PATH = Path("checkpoint") / "label_names.yaml"
LICENSE_FILENAME = "LICENSE"
INSTALL_MANIFEST = "medview_install.json"
SOURCE_DIR_NAME = "upstream"

LABEL_NAMES = (
    "adrenal_gland_left",
    "adrenal_gland_right",
    "adrenal_lesion",
    "aorta",
    "bladder",
    "bladder_lesion",
    "colon",
    "common_bile_duct",
    "duodenum",
    "duodenum_lesion",
    "esophagus",
    "esophagus_lesion",
    "femur_left",
    "femur_right",
    "gall_bladder",
    "gallbladder_lesion",
    "hepatic_vessel",
    "intestine",
    "kidney_left",
    "kidney_right",
    "liver",
    "lung_left",
    "lung_right",
    "pancreas",
    "portal_vein_and_splenic_vein",
    "postcava",
    "prostate",
    "prostate_lesion",
    "spleen",
    "spleen_lesion",
    "stomach",
    "stomach_lesion",
    "superior_mesenteric_artery",
    "uterus_lesion",
    "veins",
)
LABELS = {
    str(index): label.replace("_", " ").title()
    for index, label in enumerate(LABEL_NAMES, start=1)
}
LESION_LABEL_IDS = frozenset(
    index for index, label in enumerate(LABEL_NAMES, start=1) if "lesion" in label
)


def model_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / MODEL_ID


def checkpoint_path(models_dir: str | Path) -> Path:
    return model_root(models_dir) / CHECKPOINT_RELATIVE_PATH


def labels_path(models_dir: str | Path) -> Path:
    return model_root(models_dir) / LABELS_RELATIVE_PATH


def source_root(models_dir: str | Path) -> Path:
    return model_root(models_dir) / SOURCE_DIR_NAME / "rsuper_train"


def is_installed(models_dir: str | Path) -> bool:
    root = model_root(models_dir)
    try:
        manifest = json.loads((root / INSTALL_MANIFEST).read_text(encoding="utf-8"))
        return (
            isinstance(manifest, dict)
            and manifest.get("model_repo") == HUB_REPO_ID
            and manifest.get("model_revision") == MODEL_REVISION
            and manifest.get("source_revision") == SOURCE_REVISION
            and checkpoint_path(models_dir).is_file()
            and checkpoint_path(models_dir).stat().st_size > 0
            and labels_path(models_dir).is_file()
            and (source_root(models_dir) / "predict_abdomenatlas.py").is_file()
            and (root / LICENSE_FILENAME).is_file()
        )
    except (OSError, json.JSONDecodeError):
        return False


def license_is_accepted(record: Any) -> bool:
    return (
        bool(getattr(record, "license_accepted", False))
        and getattr(record, "license_accepted_revision", "") == MODEL_REVISION
    )


def _parse_label_names(path: Path) -> tuple[str, ...]:
    labels = tuple(
        line.strip()[2:].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("- ")
    )
    if labels != LABEL_NAMES:
        raise RuntimeError(
            "R-Super label_names.yaml does not match the pinned Merlin-Cancer-Super label map"
        )
    return labels


def read_labels(models_dir: str | Path) -> dict[str, str]:
    names = _parse_label_names(labels_path(models_dir))
    return {
        str(index): label.replace("_", " ").title()
        for index, label in enumerate(names, start=1)
    }


def _extract_upstream_source(archive_path: Path, destination: Path) -> None:
    expected_prefix = f"R-Super-{SOURCE_REVISION}/"
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            filename = info.filename
            if "\\" in filename or ":" in filename:
                raise RuntimeError("R-Super source archive contains an invalid path")
            parts = PurePosixPath(filename).parts
            if not parts or parts[0] != expected_prefix.rstrip("/"):
                continue
            relative_parts = parts[1:]
            if not relative_parts:
                continue
            if relative_parts[0] != "rsuper_train" and relative_parts != ("LICENSE",):
                continue
            if any(part in {"", ".", ".."} for part in relative_parts):
                raise RuntimeError("R-Super source archive contains an unsafe path")
            target = destination.joinpath(*relative_parts)
            resolved = target.resolve()
            if not resolved.is_relative_to(root):
                raise RuntimeError("R-Super source archive contains a path outside its install directory")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def install(models_dir: str | Path) -> Path:
    """Install the pinned checkpoint and unmodified upstream inference source."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    root = model_root(models_dir)
    if is_installed(models_dir):
        return root
    if root.exists():
        raise RuntimeError(
            f"Incomplete R-Super directory exists at {root}; move it aside before retrying the install."
        )

    stage_parent = Path(tempfile.mkdtemp(prefix=".rsuper-install-", dir=models_dir))
    stage = stage_parent / MODEL_ID
    stage.mkdir()
    try:
        weights_dir = stage / "weights"
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on the AI environment
            raise RuntimeError(
                "huggingface_hub is required to download R-Super "
                "(install the AI-service dependencies and restart the service): "
                f"{exc}"
            ) from exc
        snapshot_download(
            repo_id=HUB_REPO_ID,
            revision=MODEL_REVISION,
            allow_patterns=[
                str(CHECKPOINT_RELATIVE_PATH).replace("\\", "/"),
                str(LABELS_RELATIVE_PATH).replace("\\", "/"),
            ],
            local_dir=str(weights_dir),
        )
        downloaded_checkpoint = weights_dir / CHECKPOINT_RELATIVE_PATH
        downloaded_labels = weights_dir / LABELS_RELATIVE_PATH
        if not downloaded_checkpoint.is_file() or downloaded_checkpoint.stat().st_size == 0:
            raise RuntimeError("R-Super checkpoint download is missing or empty")
        _parse_label_names(downloaded_labels)

        archive_path = stage / "source.zip"
        request = urllib.request.Request(
            SOURCE_ARCHIVE_URL,
            headers={"User-Agent": "MedView"},
        )
        with urllib.request.urlopen(request, timeout=120) as response, archive_path.open("wb") as archive:
            shutil.copyfileobj(response, archive)
        _extract_upstream_source(archive_path, stage / SOURCE_DIR_NAME)

        required_source = stage / SOURCE_DIR_NAME / "rsuper_train" / "predict_abdomenatlas.py"
        source_license = stage / SOURCE_DIR_NAME / "LICENSE"
        if not required_source.is_file() or not source_license.is_file():
            raise RuntimeError("R-Super source archive is missing its inference script or license")
        shutil.copy2(source_license, stage / LICENSE_FILENAME)
        (stage / CHECKPOINT_RELATIVE_PATH).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(downloaded_checkpoint), str(stage / CHECKPOINT_RELATIVE_PATH))
        shutil.move(str(downloaded_labels), str(stage / LABELS_RELATIVE_PATH))
        shutil.rmtree(weights_dir)
        archive_path.unlink()
        (stage / INSTALL_MANIFEST).write_text(
            json.dumps(
                {
                    "model_repo": HUB_REPO_ID,
                    "model_revision": MODEL_REVISION,
                    "source_repo": SOURCE_REPO_URL,
                    "source_revision": SOURCE_REVISION,
                    "checkpoint": str(CHECKPOINT_RELATIVE_PATH).replace("\\", "/"),
                    "labels": str(LABELS_RELATIVE_PATH).replace("\\", "/"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if not is_installed(stage_parent):
            raise RuntimeError("R-Super installation did not produce its required model files")
        stage.rename(root)
    except Exception:
        shutil.rmtree(stage_parent, ignore_errors=True)
        raise
    shutil.rmtree(stage_parent, ignore_errors=True)
    return root


def describe(models_dir: str | Path) -> dict[str, str]:
    return {
        "model_repo": HUB_REPO_ID,
        "model_revision": MODEL_REVISION,
        "source_repo": SOURCE_REPO_URL,
        "source_revision": SOURCE_REVISION,
        "checkpoint": str(checkpoint_path(models_dir)),
        "label_names": str(labels_path(models_dir)),
    }
