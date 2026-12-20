"""Model registry.

The registry describes available AI models/bundles. It does NOT imply that a model
is installed locally. Bundle/model metadata should be verified against official
MONAI Model Zoo / bundle documentation before clinical or production use.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any
import json

from .totalsegmentator import is_installed as _totalsegmentator_installed
from .totalsegmentator import task_labels as _totalsegmentator_task_labels


@dataclass
class ModelRecord:
    id: str
    name: str
    task: str = ""
    modality: str = ""
    architecture: str = ""
    bundle_id: str | None = None
    task_id: str = ""
    backend: str = ""
    version: str = ""
    description: str = ""
    labels: dict[str, str] = field(default_factory=dict)
    input_requirements: dict[str, Any] = field(default_factory=dict)
    supports_cpu: bool = True
    supports_gpu: bool = True
    installed: bool = False
    loaded: bool = False
    license: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        # Preserve compatibility with user registry entries written before the
        # explicit backend field was introduced.
        if not self.backend:
            self.backend = "monai_bundle" if self.bundle_id else "threshold"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_MODELS: list[ModelRecord] = [
    ModelRecord(
        id="spleen_ct_segmentation",
        name="Spleen CT Segmentation (MONAI Bundle)",
        task="CT spleen segmentation",
        modality="CT",
        architecture="MONAI Bundle (see bundle metadata)",
        bundle_id="spleen_ct_segmentation",
        backend="monai_bundle",
        version="bundle",
        description=(
            "MONAI Model Zoo bundle for spleen CT segmentation. "
            "Label definitions and preprocessing/postprocessing must be read from the bundle metadata/config. "
            "This entry is a registry target; the bundle must be downloaded/installed before inference."
        ),
        labels={
            # Intentionally minimal; authoritative labels come from bundle metadata.
            "1": "spleen (bundle-defined; verify)"
        },
        input_requirements={
            "modality": "CT",
            "input_type": "3D volume (NIfTI)",
            "spacing": "as defined by bundle config",
            "channels": 1,
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="See MONAI Model Zoo / bundle license",
        source="MONAI Model Zoo (bundle: spleen_ct_segmentation)",
    ),
    ModelRecord(
        id="totalsegmentator_total",
        name="TotalSegmentator — Whole-body CT",
        task="Whole-body CT segmentation",
        modality="CT",
        architecture="nnU-Net (TotalSegmentator)",
        backend="totalsegmentator",
        task_id="total",
        version="",
        description=(
            "TotalSegmentator total task for a single 3D CT volume. The optional runtime package "
            "and task weights are installed/downloaded separately; weights may download on first run. "
            "Requires human review and is not a diagnostic device."
        ),
        labels={},
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D NIfTI-compatible volume",
            "channels": 1,
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="See upstream software and task-specific model/data terms",
        source="https://github.com/wasserth/TotalSegmentator",
    ),
    ModelRecord(
        id="totalsegmentator_total_mr",
        name="TotalSegmentator — Whole-body MR",
        task="Whole-body MR segmentation",
        modality="MR",
        architecture="nnU-Net (TotalSegmentator)",
        backend="totalsegmentator",
        task_id="total_mr",
        version="",
        description=(
            "TotalSegmentator total_mr task for a single 3D MR volume. The optional runtime package "
            "and task weights are installed/downloaded separately; weights may download on first run. "
            "Requires human review and is not a diagnostic device."
        ),
        labels={},
        input_requirements={
            "modality": "MR",
            "input_type": "single 3D NIfTI-compatible volume",
            "channels": 1,
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="See upstream software and task-specific model/data terms",
        source="https://github.com/wasserth/TotalSegmentator",
    ),
    ModelRecord(
        id="pipeline_test_threshold",
        name="Pipeline Test (Threshold, non-AI)",
        task="Pipeline test only (not medical AI)",
        modality="CT/MR (test)",
        architecture="Simple threshold (no ML)",
        bundle_id=None,
        version="test",
        description=(
            "Development-only pipeline test. Applies a simple intensity threshold to validate "
            "the DICOM->NIfTI->service->mask->viewer workflow. NOT a medical AI model."
        ),
        labels={"1": "thresholded region (test)"},
        input_requirements={"modality": "any", "input_type": "3D volume"},
        supports_cpu=True,
        supports_gpu=False,
        installed=True,
        loaded=True,
        license="N/A (test utility)",
        source="Built-in test utility",
    ),
]


# Catalog entries are downloadable but deliberately not runnable until their
# bundle-specific input, checkpoint loading, labels and geometry are tested.
_DOWNLOADABLE_MODELS = (
    ("multi_organ_segmentation", "Multi-organ abdomen", "CT", "Eight abdominal structures"),
    ("swin_unetr_btcv_segmentation", "Swin UNETR abdominal organs", "CT", "13 abdominal structures"),
    ("wholeBody_ct_segmentation", "Whole-body CT", "CT", "104 anatomical structures"),
    ("pancreas_ct_dints_segmentation", "Pancreas and tumor", "CT", "Pancreas and pancreatic tumors"),
    ("pediatric_abdominal_ct_segmentation", "Pediatric abdominal organs", "CT", "Liver, spleen and pancreas"),
    ("vista3d", "VISTA-3D", "CT", "Interactive and automatic anatomy segmentation"),
    ("brats_mri_segmentation", "BraTS brain tumor", "MR", "Requires four registered MRI sequences"),
)
for _id, _name, _modality, _description in _DOWNLOADABLE_MODELS:
    DEFAULT_MODELS.append(ModelRecord(
        id=_id, name=f"{_name} (MONAI Bundle)", bundle_id=_id,
        task=_description, modality=_modality, backend="monai_bundle",
        description=_description + "; download available, inference adapter not yet implemented.",
        input_requirements={"modality": _modality, "medview_inference_ready": False},
        license="See bundle license and data terms", source="MONAI Model Zoo",
    ))


class ModelRegistry:
    def __init__(self, models_dir: Path, registry_path: Path | None = None):
        self.models_dir = Path(models_dir)
        self.registry_path = registry_path or (self.models_dir / "registry.json")
        self._models: dict[str, ModelRecord] = {}

    def load(self) -> None:
        self._models = {m.id: m for m in DEFAULT_MODELS}
        # overlay user registry if present
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                for item in data.get("models", []):
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    base = self._models.get(item["id"])
                    if base:
                        merged = base.to_dict()
                        merged.update(item)
                        if base.input_requirements.get("medview_inference_ready") is False:
                            merged["input_requirements"] = dict(base.input_requirements)
                        self._models[item["id"]] = ModelRecord(**merged)
                    else:
                        # only accept minimal known fields
                        try:
                            self._models[item["id"]] = ModelRecord(**item)
                        except Exception:
                            continue
            except Exception:
                # keep defaults
                pass
        self.refresh_install_status()

    def refresh_install_status(self) -> None:
        for model in self._models.values():
            # MONAI bundles are installed as directories; TotalSegmentator is an
            # optional package in the AI-service Python environment; built-in
            # utilities need no installation.
            if model.bundle_id:
                bdir = self.models_dir / model.bundle_id
                model.installed = bdir.exists() and bdir.is_dir()
            elif model.backend == "totalsegmentator":
                model.installed = _totalsegmentator_installed()
                if model.installed and not model.labels:
                    model.labels = _totalsegmentator_task_labels(model.task_id)
            else:
                model.installed = True

    def list_models(self) -> list[ModelRecord]:
        return list(self._models.values())

    def get(self, model_id: str) -> ModelRecord | None:
        return self._models.get(model_id)

    def set_loaded(self, model_id: str, loaded: bool) -> None:
        m = self._models.get(model_id)
        if m:
            m.loaded = loaded

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"models": [m.to_dict() for m in self._models.values()]}
        self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
