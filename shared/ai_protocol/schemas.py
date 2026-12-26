"""Pydantic schemas shared by the AI service and viewer client.

These schemas define the local API contract. Large volumes/masks are passed as
filesystem paths (NIfTI/NPZ), not as JSON arrays.
"""
from __future__ import annotations

from typing import Any, Literal, Optional
import math
import re
from pydantic import BaseModel, Field, field_validator


class ErrorResponse(BaseModel):
    detail: str
    error_type: str = "error"


class HealthResponse(BaseModel):
    status: str
    service: str = "medview-ai-service"
    version: str = "0.1.0"


class GPUInfo(BaseModel):
    cuda_available: bool = False
    device_count: int = 0
    devices: list[dict[str, Any]] = Field(default_factory=list)
    selected_device: str = "cpu"
    torch_available: bool = False
    monai_available: bool = False
    simpleitk_available: bool = False


class SystemResponse(BaseModel):
    status: str
    gpu: GPUInfo
    active_jobs: int = 0
    loaded_models: list[str] = Field(default_factory=list)
    python_executable: str = ""
    python_version: str = ""
    torch_version: str = ""
    monai_version: str = ""
    totalsegmentator_version: str = ""
    models_dir: str = ""
    data_dir: str = ""
    engine_version: str = ""


class ModelInfo(BaseModel):
    id: str
    name: str
    task: str = ""
    modality: str = ""
    architecture: str = ""
    bundle_id: Optional[str] = None
    task_id: str = ""
    backend: str = "threshold"
    version: str = ""
    description: str = ""
    labels: dict[str, str] = Field(default_factory=dict)
    input_requirements: dict[str, Any] = Field(default_factory=dict)
    supports_cpu: bool = True
    supports_gpu: bool = True
    installed: bool = False
    loaded: bool = False
    license: str = ""
    source: str = ""
    license_accepted: bool = False
    license_accepted_at: str = ""
    license_accepted_revision: str = ""


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class GeometryManifest(BaseModel):
    """Geometry/provenance for a volume exported for AI inference.

    The volume array is expected in (z, y, x) order. Validate fixed-size
    geometry vectors here so malformed manifests fail with HTTP 422 rather
    than later in an inference worker after a job has already been accepted.
    """
    space: Literal["LPS"] = "LPS"
    shape_zyx: list[int]
    spacing_zyx_mm: list[float]
    origin_xyz_mm: list[float]
    row_dir_xyz: list[float]
    col_dir_xyz: list[float]
    slice_dir_xyz: list[float]
    orientation_label: str = ""
    patient_id: str = ""
    study_instance_uid: str = ""
    series_instance_uid: str = ""
    frame_of_reference_uid: str = ""
    source_sop_instance_uids: list[str] = Field(default_factory=list)
    rescale_slope: Optional[float] = None
    rescale_intercept: Optional[float] = None
    modality: str = ""

    @field_validator("shape_zyx")
    @classmethod
    def _validate_shape_zyx(cls, value: list[int]) -> list[int]:
        if len(value) != 3 or any(int(v) <= 0 for v in value):
            raise ValueError("shape_zyx must contain exactly three positive dimensions (z, y, x)")
        return value

    @field_validator("spacing_zyx_mm")
    @classmethod
    def _validate_spacing_zyx(cls, value: list[float]) -> list[float]:
        if len(value) != 3 or any(not math.isfinite(float(v)) or float(v) <= 0 for v in value):
            raise ValueError("spacing_zyx_mm must contain exactly three positive finite values")
        return value

    @field_validator("origin_xyz_mm", "row_dir_xyz", "col_dir_xyz", "slice_dir_xyz")
    @classmethod
    def _validate_finite_xyz(cls, value: list[float]) -> list[float]:
        if len(value) != 3 or any(not math.isfinite(float(v)) for v in value):
            raise ValueError("physical XYZ vectors must contain exactly three finite values")
        return value

    @field_validator("rescale_slope", "rescale_intercept")
    @classmethod
    def _validate_rescale_value(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("rescale values must be finite")
        return value


class InferenceRequest(BaseModel):
    model_id: str
    input_path: str
    geometry: GeometryManifest
    output_dir: Optional[str] = None
    device: Optional[str] = None  # auto|cpu|cuda[:index]; omitted means service default
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        device = value.strip().lower()
        if device in {"auto", "cpu", "cuda"} or re.fullmatch(r"cuda:\d+", device):
            return device
        raise ValueError("device must be auto, cpu, cuda, or cuda:<non-negative index>")


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    model_id: str
    progress: float = 0.0
    message: str = ""
    created_at: str = ""
    updated_at: str = ""
    error: Optional[str] = None
    result: Optional[dict[str, Any]] = None


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str


class JobCancelResponse(BaseModel):
    job_id: str
    status: str
    cancelled: bool


class JobResultResponse(BaseModel):
    job_id: str
    status: str
    mask_path: Optional[str] = None
    mask_meta_path: Optional[str] = None
    geometry: Optional[GeometryManifest] = None
    labels: dict[str, str] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
