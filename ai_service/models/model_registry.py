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
from .rsuper import LABELS as _rsuper_labels
from .swinunetr_v4 import LABELS as _swinunetr_v4_labels
from .aortaseg24 import LABELS as _aortaseg24_labels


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
    license_accepted: bool = False
    license_accepted_at: str = ""
    license_accepted_revision: str = ""
    # nnU-Net v2 install layout; empty means "use the defaults in nnunet_v2".
    nnunet_hub_repo: str = ""
    nnunet_hub_revision: str = ""
    nnunet_dataset: str = ""
    nnunet_dataset_id: str = ""
    nnunet_variant: str = ""
    nnunet_trainer: str = ""
    nnunet_plans: str = ""
    nnunet_configuration: str = ""
    nnunet_fold: str = ""
    nnunet_checkpoint: str = ""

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
        id="renal_masses_ct_nnunet_v2",
        name="Renal Masses (CT) — nnU-Net v2 (KiTS21)",
        task="CT kidney / renal mass / cyst segmentation",
        modality="CT",
        architecture="nnU-Net v2 (nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres, fold_all)",
        bundle_id=None,
        task_id="kits2021",
        backend="nnunet_v2",
        version="nnU-Net 2.8.1 checkpoint, Dataset135_KiTS2021",
        description=(
            "Published nnU-Net v2 checkpoint for contrast-enhanced abdominal CT (KiTS21, 300 cases) "
            "labelling kidney, kidney tumor and kidney cyst. Install downloads only the files the "
            "recommended fold needs into the models directory; inference runs the official "
            "nnUNetv2_predict CLI in a cancellable child process. Research use only: not clinically "
            "validated, requires human review of label ids and alignment."
        ),
        labels={
            # Documented on the model card; the installed dataset.json is authoritative.
            "1": "Kidney",
            "2": "Kidney tumor",
            "3": "Kidney cyst",
        },
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D volume (NIfTI-staged by the service)",
            "channels": 1,
            "contrast": "contrast-enhanced abdominal CT (training domain)",
            "medview_inference_ready": True,
            "medview_pipeline": "renal_mass_tumor",
            "medview_requires": "nnunetv2 + huggingface_hub in the AI-service environment",
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="CC BY-NC-SA 4.0 (weights inherit the KiTS21 data terms); research use only",
        source="https://huggingface.co/MIC-DKFZ/nnUNet_kits2021",
        nnunet_hub_repo="MIC-DKFZ/nnUNet_kits2021",
        nnunet_dataset="Dataset135_KiTS2021",
        nnunet_variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
        nnunet_trainer="nnUNetTrainer",
        nnunet_plans="nnUNetResEncUNetLPlans",
        nnunet_configuration="3d_fullres",
        nnunet_fold="all",
        nnunet_checkpoint="checkpoint_final",
    ),
    ModelRecord(
        id="lits_liver_tumor_nnunet_v2",
        name="LiTS Liver & Tumor (CT) — nnU-Net v2",
        task="CT liver and liver tumor segmentation",
        modality="CT",
        architecture="nnU-Net v2 (nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres, fold_all)",
        backend="nnunet_v2",
        version="MSD Task03_Liver checkpoint @ 56132f80",
        description=(
            "Published nnU-Net v2 checkpoint trained on Medical Segmentation Decathlon Task03_Liver "
            "(LiTS): 131 labeled CT training cases, with liver and liver-tumor labels. The fold_all "
            "checkpoint uses the training cohort; it is not an independent LiTS test-set evaluation. "
            "Research use only; requires human review."
        ),
        labels={"1": "Liver", "2": "Liver tumor"},
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D volume (NIfTI-staged by the service)",
            "channels": 1,
            "contrast": "contrast-enhanced abdominal CT (mostly portal venous phase)",
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "lits_liver_tumor",
            "human_review_required": True,
            "research_only": True,
            "medview_requires": "nnunetv2>=2.9.0 + huggingface_hub in the AI-service environment",
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="CC BY-SA 4.0 (model weights and LiTS/MSD training data); research use only",
        source="https://huggingface.co/MIC-DKFZ/nnUNet_msd-liver",
        nnunet_hub_repo="MIC-DKFZ/nnUNet_msd-liver",
        nnunet_hub_revision="56132f80eedd3023d58fd2310e26e27c9b775f5f",
        nnunet_dataset="Dataset003_Liver",
        nnunet_dataset_id="3",
        nnunet_variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
        nnunet_trainer="nnUNetTrainer",
        nnunet_plans="nnUNetResEncUNetLPlans",
        nnunet_configuration="3d_fullres",
        nnunet_fold="all",
        nnunet_checkpoint="checkpoint_final",
    ),
    ModelRecord(
        id="swinunetr_v4_liver_tumor",
        name="SwinUNETR V4 — Liver & Liver Tumor (CT)",
        task="CT liver and liver tumor segmentation",
        modality="CT",
        architecture="MONAI SwinUNETR 3D (feature_size=48, 63.1M parameters)",
        backend="swinunetr_v4",
        version="SwinUNETR V4 @ 607cca0f",
        description=(
            "Published LiTS-trained SwinUNETR V4 checkpoint. The upstream model card reports "
            "validation on 27 held-out LiTS cases; the MedView adapter has not been independently "
            "validated. Research, education, and development only; not for real-patient medical use."
        ),
        labels=dict(_swinunetr_v4_labels),
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D CT volume (NIfTI-staged by the service)",
            "channels": 1,
            "contrast": "portal-venous phase CT; other phases may reduce performance",
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "swinunetr_v4_liver_tumor",
            "human_review_required": True,
            "research_only": True,
            "license_restricted": True,
            "requires_monai": "MONAI 1.5.2-compatible SwinUNETR",
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license=(
            "MIT with upstream medical disclaimer; research, education, and development only; "
            "not for medical decisions on real patients"
        ),
        source="https://huggingface.co/Wafaamidouni/swinunetr-liver-tumor",
    ),
    ModelRecord(
        id="r_super_merlin_cancer",
        name="R-Super — Merlin-Cancer-Super (9 tumor types)",
        task="CT multi-organ tumor segmentation",
        modality="CT",
        architecture="MedFormer 3D (R-Super report-supervised checkpoint)",
        backend="rsuper",
        version="Merlin-Cancer-Super @ 493d3aaf",
        description=(
            "Published CT-only inference checkpoint trained on Merlin Plus. Predicts tumor masks "
            "for bladder, gallbladder, spleen, esophagus, stomach, duodenum, prostate, uterus and "
            "adrenal glands, alongside its anatomy labels. It does not include liver tumors. "
            "CUDA is required; this MedView adapter has not been independently validated."
        ),
        labels=dict(_rsuper_labels),
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D volume (NIfTI-staged by the service)",
            "channels": 1,
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "r_super_multiorgan_tumor",
            "human_review_required": True,
            "license_restricted": True,
            "research_only": True,
            "requires_cuda": True,
            "medview_requires": "PyTorch + R-Super inference dependencies + SimpleITK + huggingface_hub",
        },
        supports_cpu=False,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="CC BY-NC-ND 4.0; non-commercial use only; no derivatives",
        source="https://huggingface.co/AbdomenAtlas/Merlin-Cancer-Super",
    ),
    ModelRecord(
        id="aortaseg24_cta",
        name="AortaSeg24 — Aortic Branches (CTA)",
        task="CTA aorta and aortic branch segmentation",
        modality="CT",
        architecture=(
            "Two-stage nnU-Net v2.5 (binary 3d_lowres localization, "
            "then 24-class 3d_fullres ROI segmentation)"
        ),
        backend="aortaseg24",
        version="AortaSeg24 final-phase solution @ 6730735d",
        description=(
            "Published AortaSeg24 challenge model for CT angiography. It first localizes the aorta, "
            "then predicts 23 aortic regions and branches inside an expanded ROI. The MedView adapter "
            "uses the official fold ensembles with CPU-backed inference buffers; it has not been "
            "independently validated and is not for clinical decision-making."
        ),
        labels=dict(_aortaseg24_labels),
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D CT angiography volume",
            "channels": 1,
            "contrast": "CT angiography (CTA), the model's training domain",
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "aortaseg24_aortic_branches",
            "human_review_required": True,
            "license_restricted": True,
            "research_only": True,
            "medview_requires": (
                "Python 3.10 AortaSeg24 runtime, custom nnU-Net v2.5 fork, "
                "PyTorch, SimpleITK, and SciPy"
            ),
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="CC BY-NC 4.0 (model weights; non-commercial use and attribution required)",
        source="https://huggingface.co/spc819/AortaSeg24",
    ),
    ModelRecord(
        id="vesselfm_ct_vessels",
        name="VesselFM — CT Vascular Network",
        task="CT whole-vascular-network segmentation",
        modality="CT",
        architecture="MONAI DynUNet (3D residual encoder-decoder)",
        backend="vesselfm",
        version="VesselFM checkpoint @ 60fe0454",
        description=(
            "Original VesselFM checkpoint, not VesselFM-CT. Produces one binary mask for the visible "
            "vascular network; named vessels, graph interpretation and measurements are not included. "
            "Research-only and non-commercial; dataset rights are separate."
        ),
        labels={"1": "Vessel network"},
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D volume (NIfTI staged by the service)",
            "channels": 1,
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "vesselfm_binary_vessels",
            "human_review_required": True,
            "license_restricted": True,
            "research_only": True,
            "medview_requires": "PyTorch + MONAI + SimpleITK + huggingface_hub in the AI-service environment",
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license="VesselFM Research and Noncommercial Model License (research-only; non-commercial use)",
        source="https://huggingface.co/bwittmann/vesselFM",
    ),
    ModelRecord(
        id="kipa22_renal_structures",
        name="KiPA22 — Kidney, Tumor & Renal Vessels",
        task="CTA kidney, tumor, renal artery and renal vein segmentation",
        modality="CT",
        architecture="KiPA22 DenseBiasNet (3D)",
        backend="kipa22",
        version="Official DenseBiasNet baseline @ fcad1ed3",
        description=(
            "Official KiPA22 DenseBiasNet baseline checkpoint. Produces integer labels for kidney, "
            "tumor, renal artery and renal vein. Non-commercial research use only; the upstream "
            "repository does not publish a separate license for these model artifacts. Confirm "
            "your rights before installing; research results require human review."
        ),
        labels={
            "1": "Kidney",
            "2": "Tumor",
            "3": "Renal artery",
            "4": "Renal vein",
        },
        input_requirements={
            "modality": "CT",
            "input_type": "single 3D CTA volume (NIfTI-staged by the service)",
            "channels": 1,
            "contrast": "contrast-enhanced renal CTA (KiPA22 training domain)",
            "medview_inference_ready": True,
            "medview_inference_status": "adapter_available_unvalidated",
            "medview_pipeline": "kipa22_multiclass_renal_structures",
            "human_review_required": True,
            "license_restricted": True,
            "research_only": True,
            "medview_requires": "PyTorch in the AI-service environment",
        },
        supports_cpu=True,
        supports_gpu=True,
        installed=False,
        loaded=False,
        license=(
            "Non-commercial research only; KiPA22 challenge dataset terms are CC BY-NC-ND 3.0. "
            "Upstream code/weights have no separate published license; confirm use rights."
        ),
        source="https://github.com/KiPA2022/kipa22",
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


# Keep the active MONAI catalog intentionally limited to the spleen bundle.
# The other CT bundle adapters remain in code for future re-enablement, but are
# not advertised or accepted from a stale user registry for now.
ACTIVE_MONAI_BUNDLE_IDS = {"spleen_ct_segmentation"}
DEFERRED_MONAI_MODEL_IDS = {
    "vista3d", "brats_mri_segmentation",
    "multi_organ_segmentation", "swin_unetr_btcv_segmentation",
    "wholeBody_ct_segmentation", "pancreas_ct_dints_segmentation",
    "pediatric_abdominal_ct_segmentation",
}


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
                    if item["id"] in DEFERRED_MONAI_MODEL_IDS:
                        continue
                    # Do not resurrect removed MONAI bundle entries from an old
                    # persisted registry. Spleen remains the sole active bundle.
                    stored_backend = item.get("backend") or ("monai_bundle" if item.get("bundle_id") else "")
                    if stored_backend == "monai_bundle" and item["id"] not in ACTIVE_MONAI_BUNDLE_IDS:
                        continue
                    base = self._models.get(item["id"])
                    if base:
                        merged = base.to_dict()
                        merged.update(item)
                        # Registry persistence may contain stale readiness flags
                        # from an older download-only release. Adapter/input
                        # capabilities in the shipped registry are authoritative.
                        stored_requirements = item.get("input_requirements", {})
                        if not isinstance(stored_requirements, dict):
                            stored_requirements = {}
                        merged["input_requirements"] = {
                            **stored_requirements,
                            **base.input_requirements,
                        }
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
            elif model.backend == "vesselfm":
                from . import vesselfm as _vesselfm

                model.installed = _vesselfm.is_installed(self.models_dir)
                model.license_accepted = _vesselfm.license_is_accepted(model)
                if not model.license_accepted:
                    model.license_accepted_at = ""
                model.labels = dict(_vesselfm.LABELS)
            elif model.backend == "kipa22":
                from . import kipa22 as _kipa22

                model.installed = _kipa22.is_installed(self.models_dir)
                model.license_accepted = _kipa22.license_is_accepted(model)
                if not model.license_accepted:
                    model.license_accepted_at = ""
                model.labels = dict(_kipa22.LABELS)
            elif model.backend == "rsuper":
                from . import rsuper as _rsuper

                model.installed = _rsuper.is_installed(self.models_dir)
                model.license_accepted = _rsuper.license_is_accepted(model)
                if not model.license_accepted:
                    model.license_accepted_at = ""
                if model.installed:
                    model.labels = _rsuper.read_labels(self.models_dir)
            elif model.backend == "swinunetr_v4":
                from . import swinunetr_v4 as _swinunetr_v4

                model.installed = _swinunetr_v4.is_installed(self.models_dir)
                model.license_accepted = _swinunetr_v4.license_is_accepted(model)
                if not model.license_accepted:
                    model.license_accepted_at = ""
                model.labels = dict(_swinunetr_v4.LABELS)
            elif model.backend == "aortaseg24":
                from . import aortaseg24 as _aortaseg24

                model.installed = _aortaseg24.is_installed(self.models_dir)
                model.license_accepted = _aortaseg24.license_is_accepted(model)
                if not model.license_accepted:
                    model.license_accepted_at = ""
                model.labels = dict(_aortaseg24.LABELS)
                if model.installed:
                    model.labels = _aortaseg24.read_labels(self.models_dir)
            elif model.backend == "nnunet_v2":
                # A checkpoint counts as installed only when the fold's weights,
                # plans and dataset.json are all present in the models dir.
                from . import nnunet_v2 as _nnunet_v2

                model.installed = _nnunet_v2.is_installed(self.models_dir, model)
                if model.installed:
                    model.labels = _nnunet_v2.read_labels(self.models_dir, model)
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
