"""Adapt a 3-D NRRD image volume for MedView's existing slice/MPR viewer."""
from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
from pydicom.dataset import Dataset

from .dicom_loader import DicomImage
from .series_model import SeriesNode
from .segmentation.io.nrrd_io import load_nrrd


def is_nrrd_file(path: str | Path) -> bool:
    """Identify NRRD by its magic header, not only its file extension."""
    try:
        with Path(path).open("rb") as stream:
            return stream.read(8).startswith(b"NRRD")
    except OSError:
        return False


def load_nrrd_series(path: str | Path) -> SeriesNode:
    """Load a scalar 3-D NRRD as a slice series without changing its geometry.

    SimpleITK reports NRRD physical coordinates in LPS. Each original voxel
    plane becomes one display image; full per-slice patient positions preserve
    oblique orientation and spacing for the MPR geometry path.
    """
    source = Path(path)
    volume, meta = load_nrrd(source)
    volume = np.asarray(volume)
    if volume.ndim != 3 or any(int(size) < 1 for size in volume.shape):
        raise ValueError(f"Expected a non-empty 3-D scalar NRRD volume; got {volume.shape}")
    if volume.dtype.kind not in "uif" or not np.isfinite(volume).all():
        raise ValueError("NRRD voxel data must be finite real scalar values")

    spacing = np.asarray(meta.get("spacing_xyz", (1, 1, 1)), dtype=np.float64)
    origin = np.asarray(meta.get("origin_xyz", (0, 0, 0)), dtype=np.float64)
    direction = np.asarray(meta.get("direction", np.eye(3).reshape(-1)), dtype=np.float64).reshape(3, 3)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("NRRD spacing must contain three positive finite values")
    if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(direction).all():
        raise ValueError("NRRD origin/direction contains invalid geometry")
    if abs(float(np.linalg.det(direction))) < 1e-8:
        raise ValueError("NRRD direction matrix is singular")

    # Direction matrix is row-major in metadata, with columns corresponding to
    # NRRD x, y, z voxel axes. DICOM's six-value orientation convention uses
    # those first two axis directions; slice positions carry the third axis.
    x_axis = direction[:, 0] / np.linalg.norm(direction[:, 0])
    y_axis = direction[:, 1] / np.linalg.norm(direction[:, 1])
    z_axis = direction[:, 2] / np.linalg.norm(direction[:, 2])
    orientation = tuple(float(v) for v in np.concatenate((x_axis, y_axis)))
    data = volume.astype(np.float32, copy=False)
    vmin, vmax = float(np.min(data)), float(np.max(data))
    uid_seed = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:24]
    uid = f"2.25.{int(uid_seed, 16)}"
    images = []
    rows, cols = int(data.shape[1]), int(data.shape[2])
    window_center = 40.0
    window_width = 400.0
    if vmax - vmin < 1e-6:
        window_center, window_width = vmin, 1.0
    for z in range(data.shape[0]):
        position = origin + z * spacing[2] * direction[:, 2]
        ds = Dataset()
        ds.Rows, ds.Columns = rows, cols
        ds.PixelSpacing = [float(spacing[1]), float(spacing[0])]
        ds.ImageOrientationPatient = list(orientation)
        ds.ImagePositionPatient = [float(v) for v in position]
        ds.Modality = "CT"
        image = DicomImage(
            path=source, dataset=ds, rows=rows, cols=cols,
            bits_allocated=32, bits_stored=32, pixel_representation=1,
            samples_per_pixel=1, photometric="MONOCHROME2", slope=1.0,
            intercept=0.0, window_center=window_center, window_width=window_width,
            pixel_spacing=(float(spacing[1]), float(spacing[0])),
            slice_location=float(position[2]), instance_number=z + 1,
            frame_index=z, modality_pixels=data[z], min_value=vmin, max_value=vmax,
            pixels_loaded=True, patient_name="NRRD volume", patient_id="",
            modality="CT", study_description=source.stem,
            series_description=f"NRRD volume — {source.name}",
            body_part_examined="HEAD", series_uid=uid, study_uid=uid,
            sop_instance_uid=f"{uid}.{z + 1}",
        )
        image.frame_meta = {
            "image_position_patient": tuple(float(v) for v in position),
            "image_orientation_patient": orientation,
        }
        images.append(image)
    return SeriesNode(uid, f"NRRD volume — {source.name}", "CT", images)
