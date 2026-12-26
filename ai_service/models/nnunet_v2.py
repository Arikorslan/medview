"""nnU-Net v2 backend: published-checkpoint install and metadata.

The registry entry declares which public checkout to install; this module owns
the layout knowledge. A MedView install is an ``nnUNet_results`` tree:

    <models_dir>/<model_id>/Dataset135_KiTS2021/
        splits_final.json
        nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
            dataset.json
            plans.json
            fold_all/checkpoint_final.pth

Only the files one fold needs are downloaded (2.9 GB repository -> a few hundred
MB), and the tree is built in a staging directory so an interrupted download is
never reported as installed.

The checkpoint's own ``dataset.json`` is the source of truth for label names, so
MedView does not invent a clinical taxonomy for a model it did not train.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Protocol

# Published checkpoint this backend knows how to install. The model record
# carries the same values; they are duplicated here so the layout logic works
# even for a record built from an older persisted registry.
HUB_REPO_ID = "MIC-DKFZ/nnUNet_kits2021"
DATASET_NAME = "Dataset135_KiTS2021"
DATASET_ID = "135"
DEFAULT_VARIANT = "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"
DEFAULT_TRAINER = "nnUNetTrainer"
DEFAULT_PLANS = "nnUNetResEncUNetLPlans"
DEFAULT_CONFIGURATION = "3d_fullres"
DEFAULT_FOLD = "all"
DEFAULT_CHECKPOINT = "checkpoint_final"

# Used only when the installed tree has no readable dataset.json; the values are
# the ones the published model card documents for Dataset135_KiTS2021.
FALLBACK_LABELS: dict[str, str] = {
    "1": "kidney",
    "2": "kidney tumor",
    "3": "kidney cyst",
}

# Friendlier segment names for the same ids (the dataset.json names are kept for
# provenance; these are what the segment list shows).
DISPLAY_NAMES: dict[str, str] = {
    "kidney": "Kidney",
    # Dataset135_KiTS2021/dataset.json calls the classes "kidney", "tumor" and
    # "cyst"; other checkpoints spell out the organ, so accept both.
    "tumor": "Kidney tumor",
    "kidney tumor": "Kidney tumor",
    "cyst": "Kidney cyst",
    "kidney cyst": "Kidney cyst",
    "liver": "Liver",
    "cancer": "Liver tumor",
}


class _RecordLike(Protocol):
    id: str
    nnunet_hub_repo: str
    nnunet_hub_revision: str
    nnunet_dataset: str
    nnunet_dataset_id: str
    nnunet_variant: str
    nnunet_fold: str
    nnunet_checkpoint: str


def _attr(record: Any, name: str, default: str) -> str:
    value = getattr(record, name, "") or ""
    return str(value) if value else default


def hub_repo(record: Any) -> str:
    return _attr(record, "nnunet_hub_repo", HUB_REPO_ID)


def hub_revision(record: Any) -> str:
    return str(getattr(record, "nnunet_hub_revision", "") or "")


def dataset_name(record: Any) -> str:
    return _attr(record, "nnunet_dataset", DATASET_NAME)


def dataset_id(record: Any) -> str:
    return _attr(record, "nnunet_dataset_id", DATASET_ID)


def variant(record: Any) -> str:
    return _attr(record, "nnunet_variant", DEFAULT_VARIANT)


def fold(record: Any) -> str:
    return _attr(record, "nnunet_fold", DEFAULT_FOLD)


def checkpoint(record: Any) -> str:
    return _attr(record, "nnunet_checkpoint", DEFAULT_CHECKPOINT)


def trainer(record: Any) -> str:
    return _attr(record, "nnunet_trainer", DEFAULT_TRAINER)


def plans(record: Any) -> str:
    return _attr(record, "nnunet_plans", DEFAULT_PLANS)


def configuration(record: Any) -> str:
    return _attr(record, "nnunet_configuration", DEFAULT_CONFIGURATION)


def results_root(models_dir: str | Path, record: Any) -> Path:
    """Directory that is handed to nnU-Net as ``$nnUNet_results``."""
    return Path(models_dir) / record.id


def variant_dir(models_dir: str | Path, record: Any) -> Path:
    return results_root(models_dir, record) / dataset_name(record) / variant(record)


# nnU-Net writes .pth checkpoints up to 2.8 and .safetensors from 2.9. The
# published KiTS21 checkpoint is safetensors, so both must be accepted; only the
# reader (nnU-Net version) decides which one it can load.
CHECKPOINT_SUFFIXES = (".safetensors", ".pth")


def checkpoint_candidates(models_dir: str | Path, record: Any) -> list[Path]:
    base = variant_dir(models_dir, record) / f"fold_{fold(record)}"
    return [base / f"{checkpoint(record)}{suffix}" for suffix in CHECKPOINT_SUFFIXES]


def checkpoint_filename(models_dir: str | Path, record: Any) -> str:
    """The `-chk` value: the checkpoint file name *including* its extension.

    nnU-Net never appends an extension to `-chk`; it opens the name as given
    (2.8 defaults to "checkpoint_final.pth", 2.9 looks the literal path up and
    only then tries the other checkpoint format). Passing the bare
    "checkpoint_final" therefore fails with "Checkpoint not found" on every
    version. Prefer the file that is actually installed.
    """
    path = checkpoint_path(models_dir, record)
    if path.is_file():
        return path.name
    return f"{checkpoint(record)}{CHECKPOINT_SUFFIXES[1]}"


def checkpoint_path(models_dir: str | Path, record: Any) -> Path:
    """The checkpoint file that is actually present, else the expected .pth path."""
    for candidate in checkpoint_candidates(models_dir, record):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return checkpoint_candidates(models_dir, record)[1]


def _required_paths(models_dir: str | Path, record: Any) -> list[Path]:
    base = variant_dir(models_dir, record)
    return [
        base / "plans.json",
        base / "dataset.json",
    ]


def _has_checkpoint(models_dir: str | Path, record: Any) -> bool:
    try:
        return any(
            candidate.is_file() and candidate.stat().st_size > 0
            for candidate in checkpoint_candidates(models_dir, record)
        )
    except OSError:
        return False


def is_installed(models_dir: str | Path, record: Any) -> bool:
    """True only when every file inference needs is present and non-empty."""
    try:
        return _has_checkpoint(models_dir, record) and all(
            p.is_file() and p.stat().st_size > 0 for p in _required_paths(models_dir, record)
        )
    except OSError:
        return False


def verify_tree(root: str | Path, record: Any) -> None:
    """Raise ``RuntimeError`` unless ``root`` looks like a usable install."""
    root = Path(root)
    missing = []
    for expected in _required_paths_from_root(root, record):
        if not expected.is_file() or expected.stat().st_size == 0:
            missing.append(str(expected.relative_to(root)) if expected.is_relative_to(root) else str(expected))
    if not _has_checkpoint_from_root(root, record):
        weight_names = " or ".join(
            f"fold_{fold(record)}/{checkpoint(record)}{suffix}" for suffix in CHECKPOINT_SUFFIXES
        )
        missing.append(weight_names)
    if missing:
        raise RuntimeError("Downloaded nnU-Net model is incomplete; missing: " + ", ".join(missing))


def _required_paths_from_root(root: Path, record: Any) -> list[Path]:
    base = root / dataset_name(record) / variant(record)
    return [
        base / "plans.json",
        base / "dataset.json",
    ]


def _has_checkpoint_from_root(root: Path, record: Any) -> bool:
    base = root / dataset_name(record) / variant(record) / f"fold_{fold(record)}"
    return any(
        (base / f"{checkpoint(record)}{suffix}").is_file()
        and (base / f"{checkpoint(record)}{suffix}").stat().st_size > 0
        for suffix in CHECKPOINT_SUFFIXES
    )


def download_patterns(record: Any) -> list[str]:
    """Only the files one fold needs, out of a 2.9 GB multi-fold repository."""
    base = f"{dataset_name(record)}/{variant(record)}"
    return [
        f"{base}/dataset.json",
        f"{base}/plans.json",
        # 48 kB; nnU-Net reads it alongside the plans during preprocessing.
        f"{base}/dataset_fingerprint.json",
        f"{base}/fold_{fold(record)}/*",
        f"{dataset_name(record)}/splits_final.json",
    ]


def install(
    models_dir: str | Path,
    record: Any,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Download the published checkpoint into the MedView models directory.

    The download is staged next to the final location and moved into place only
    after verification, so a failed or cancelled download never looks installed.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    root = results_root(models_dir, record)

    def say(message: str) -> None:
        if progress:
            progress(message)

    if is_installed(models_dir, record):
        say(f"{record.id} is already installed at {root}")
        return root

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the AI environment
        raise RuntimeError(
            "huggingface_hub is required to download nnU-Net models "
            "(pip install huggingface_hub in the AI-service environment): "
            f"{exc}"
        ) from exc

    repo = hub_repo(record)
    say(f"Downloading {repo} ({variant(record)}, fold {fold(record)}) into {root}")
    stage = Path(tempfile.mkdtemp(prefix=".nnunet-", dir=models_dir))
    try:
        download_kwargs: dict[str, Any] = {
            "repo_id": repo,
            "allow_patterns": download_patterns(record),
            "local_dir": str(stage),
        }
        revision = hub_revision(record)
        if revision:
            download_kwargs["revision"] = revision
        snapshot_download(**download_kwargs)
        verify_tree(stage, record)
        if root.exists():
            # An existing tree that failed is_installed() is a partial or manual
            # copy; replace it rather than merging two different downloads.
            import shutil

            shutil.rmtree(root, ignore_errors=True)
        stage.rename(root)
    except Exception:
        import shutil

        shutil.rmtree(stage, ignore_errors=True)
        raise
    say(f"Installed {record.id} at {root}")
    return root


def read_labels(models_dir: str | Path, record: Any) -> dict[str, str]:
    """Label id -> display name, from the checkpoint's ``dataset.json``.

    Falls back to the registry labels when the file is missing or unreadable,
    and never returns an empty map: the client uses these names for the
    segments it creates on import.
    """
    path = variant_dir(models_dir, record) / "dataset.json"
    fallback = (
        FALLBACK_LABELS
        if dataset_id(record) == DATASET_ID
        else dict(getattr(record, "labels", {}) or FALLBACK_LABELS)
    )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return fallback
    raw = payload.get("labels")
    if not isinstance(raw, dict):
        return fallback
    labels: dict[str, str] = {}
    for name, value in raw.items():
        try:
            label_id = int(value)
        except (TypeError, ValueError):
            continue
        if label_id <= 0:
            continue
        key = str(name).strip()
        if not key or key.lower() == "background":
            continue
        labels[str(label_id)] = DISPLAY_NAMES.get(key.lower(), key)
    return labels or fallback


def describe(models_dir: str | Path, record: Any) -> dict[str, Any]:
    """Non-clinical provenance for the job metadata."""
    return {
        "hub_repo": hub_repo(record),
        "hub_revision": hub_revision(record),
        "dataset": dataset_name(record),
        "dataset_id": dataset_id(record),
        "variant": variant(record),
        "trainer": trainer(record),
        "plans": plans(record),
        "configuration": configuration(record),
        "fold": fold(record),
        "checkpoint": checkpoint(record),
        "checkpoint_file": checkpoint_path(models_dir, record).name,
        "results_root": str(results_root(models_dir, record)),
    }
