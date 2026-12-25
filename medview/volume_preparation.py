"""Background-safe preparation of 3-D volumes from DICOM slices."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .dicom_loader import DicomImage, ensure_pixels_loaded
from .mpr.volume_geometry import (
    VolumeGeometry,
    _explicit_image_position,
    _image_orientation_patient,
    geometry_from_images,
    slice_spacing_report,
    sort_images_by_patient_position,
)


@dataclass
class PreparedVolume:
    """Volume data and geometry computed before constructing a GUI workspace.

    ``images`` contains one representative source image per output Z slice and
    is kept aligned with ``volume`` for display metadata. ``source_images`` is
    the full original, sorted stack and is used for DICOM SEG import/export.
    When no resampling is needed the two lists are identical.
    """

    images: list[DicomImage]
    volume: np.ndarray
    geometry: VolumeGeometry
    spacing_row: float
    spacing_col: float
    spacing_slice: float
    slice_spacing_report: dict
    decode_errors: list[tuple[str, str]]
    min_value: float
    max_value: float
    source_images: list[DicomImage] | None = None
    resampled: bool = False
    resampling_info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_images is None:
            self.source_images = list(self.images)


def release_stacked_slice_pixels(images: Iterable, *, keep: Iterable = ()) -> int:
    """Release decoded slice buffers that a stacked volume already duplicates.

    ``prepare_series_volume`` decodes every slice to build its float32 volume,
    and that volume is a complete second copy of the same voxels. Nothing freed
    the per-slice buffers afterwards, so every study held ~2x its volume in RAM
    for the rest of the session (measured 2.00x: 125.8 MB volume + 125.8 MB of
    slices for a 120-slice 512^2 series, i.e. ~1.26 GB for a 600-slice CT).

    Dropping them is safe because decoding is lazy and idempotent:
    ``dicom_loader.ensure_pixels_loaded`` re-decodes a single frame on demand
    behind a per-image lock. Slices that must stay resident are passed through
    ``keep`` (typically the displayed frame, which measurements and the cursor
    read directly). The per-image lock is taken so this cannot race with the
    cine prefetch thread decoding the same image.

    Returns the number of buffers released.
    """
    from .dicom_loader import _decode_lock_for

    keep_ids = {id(image) for image in keep if image is not None}
    released = 0
    for image in images:
        if image is None or id(image) in keep_ids:
            continue
        if getattr(image, "modality_pixels", None) is None:
            continue
        # Same lock ensure_pixels_loaded() uses, so a concurrent prefetch decode
        # either finishes before the release or starts after it.
        with _decode_lock_for(image):
            if id(image) in keep_ids:
                continue
            if getattr(image, "modality_pixels", None) is not None:
                image.modality_pixels = None
                image.pixels_loaded = False
                released += 1
    return released


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-8 else value.copy()


def _image_axes(image, fallback_row, fallback_col) -> tuple[np.ndarray, np.ndarray]:
    orientation = _image_orientation_patient(image)
    if orientation is None:
        return np.asarray(fallback_row, dtype=np.float64), np.asarray(fallback_col, dtype=np.float64)
    row = _unit(np.asarray(orientation[:3], dtype=np.float64))
    col_raw = np.asarray(orientation[3:6], dtype=np.float64)
    col = _unit(col_raw - float(np.dot(col_raw, row)) * row)
    if np.linalg.norm(col) <= 1e-8:
        return np.asarray(fallback_row, dtype=np.float64), np.asarray(fallback_col, dtype=np.float64)
    return row, col


def _image_pixel_spacing(image) -> tuple[float, float]:
    spacing = getattr(image, "pixel_spacing", None)
    if spacing is None:
        dataset = getattr(image, "dataset", None)
        spacing = getattr(dataset, "PixelSpacing", None) if dataset is not None else None
    if spacing is None or len(spacing) < 2:
        return 1.0, 1.0
    row, col = float(spacing[0]), float(spacing[1])
    if not np.isfinite(row) or not np.isfinite(col) or row <= 0 or col <= 0:
        raise ValueError("Invalid PixelSpacing: values must be finite and positive.")
    return row, col


def _has_explicit_pixel_spacing(image) -> bool:
    if getattr(image, "pixel_spacing", None) is not None:
        return True
    dataset = getattr(image, "dataset", None)
    return getattr(dataset, "PixelSpacing", None) is not None if dataset is not None else False


def _image_patient_position(image, normal: np.ndarray) -> np.ndarray | None:
    position = _explicit_image_position(image)
    if position is not None:
        return np.asarray(position, dtype=np.float64)
    location = getattr(image, "slice_location", None)
    if location is not None:
        try:
            value = float(location)
            if np.isfinite(value):
                # SliceLocation has no absolute patient origin. Using it along
                # the plane normal is a consistent, explicitly approximate fallback.
                return normal * value
        except Exception:
            pass
    return None


def _slice_plane_coordinates(images: list[DicomImage]) -> np.ndarray | None:
    """Return comparable per-slice plane coordinates for duplicate validation."""
    if not images:
        return np.asarray([], dtype=np.float64)
    orientation = next(
        (value for image in images if (value := _image_orientation_patient(image)) is not None),
        None,
    )
    if orientation is None:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        row = _unit(np.asarray(orientation[:3], dtype=np.float64))
        col_raw = np.asarray(orientation[3:6], dtype=np.float64)
        col = _unit(col_raw - float(np.dot(col_raw, row)) * row)
        normal = _unit(np.cross(row, col))
    positions = [_explicit_image_position(image) for image in images]
    if all(position is not None for position in positions):
        return np.asarray([float(np.dot(position, normal)) for position in positions], dtype=np.float64)
    if any(position is not None for position in positions):
        return None
    values = []
    for image in images:
        frame_meta = getattr(image, "frame_meta", None) or {}
        location = frame_meta.get("slice_location", getattr(image, "slice_location", None))
        try:
            value = float(location)
        except Exception:
            return None
        if not np.isfinite(value):
            return None
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def _bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample one source slice and also report which points fall inside its FOV."""
    source = np.asarray(image, dtype=np.float32)
    height, width = source.shape
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    output = np.zeros(x.shape, dtype=np.float32)
    valid = (x >= 0.0) & (x <= width - 1) & (y >= 0.0) & (y <= height - 1)
    if not np.any(valid):
        return output, valid
    xv = x[valid]
    yv = y[valid]
    x0 = np.floor(xv).astype(np.int64)
    y0 = np.floor(yv).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (xv - x0).astype(np.float32)
    wy = (yv - y0).astype(np.float32)
    v00 = source[y0, x0]
    v10 = source[y0, x1]
    v01 = source[y1, x0]
    v11 = source[y1, x1]
    output[valid] = (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v10 * wx * (1.0 - wy)
        + v01 * (1.0 - wx) * wy
        + v11 * wx * wy
    )
    return output, valid


def _needs_patient_grid(
    images: list[DicomImage],
    geometry: VolumeGeometry,
    spacing_report: dict,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    shapes = {
        tuple(int(value) for value in np.asarray(image.modality_pixels).shape)
        for image in images
    }
    if len(shapes) > 1:
        reasons.append("image matrix dimensions vary")
    spacings = [_image_pixel_spacing(image) for image in images]
    if any(not np.allclose(value, spacings[0], rtol=1e-3, atol=1e-3) for value in spacings[1:]):
        reasons.append("PixelSpacing varies")
    axes = [_image_axes(image, geometry.row_dir, geometry.col_dir) for image in images]
    canonical_row = np.array([1.0, 0.0, 0.0])
    canonical_col = np.array([0.0, 1.0, 0.0])
    if any(
        not np.allclose(row, canonical_row, atol=1e-4)
        or not np.allclose(col, canonical_col, atol=1e-4)
        for row, col in axes
    ):
        reasons.append("source orientation is not patient-axis aligned")
    if not np.allclose(geometry.slice_dir, (0.0, 0.0, 1.0), atol=1e-3):
        reasons.append("slice direction is not patient superior-inferior")
    if abs(float(geometry.spacing_slice) - geometry.slice_plane_spacing) > max(0.05, geometry.spacing_slice * 0.01):
        reasons.append("gantry tilt or in-plane slice shift is present")
    if not spacing_report.get("uniform", True):
        reasons.append("source slice intervals are irregular")
    if any("orientation varies" in warning.lower() for warning in geometry.warnings):
        reasons.append("source orientations vary")
    if any("displacement vectors vary" in warning.lower() for warning in geometry.warnings):
        reasons.append("source slice-step vectors vary")
    return bool(reasons), reasons


def _resample_to_patient_grid(
    images: list[DicomImage],
    source_geometry: VolumeGeometry,
    *,
    progress: Callable[[int, int, str], None] | None = None,
    max_voxels: int = 120_000_000,
) -> tuple[np.ndarray, VolumeGeometry, list[DicomImage], dict]:
    """Reconstruct a regular LPS-axis volume from positioned source slices.

    Each source frame is sampled using its own ImagePositionPatient,
    ImageOrientationPatient, PixelSpacing, and matrix. In-plane samples use
    bilinear interpolation and the intensity is interpolated between adjacent
    source planes. Output is chunked by rows to bound temporary memory.
    """
    if len(images) < 2:
        raise ValueError("Patient-space resampling requires at least two source slices.")
    if any(_image_orientation_patient(image) is None for image in images):
        raise ValueError(
            "Cannot resample this stack reliably: every source slice must have a valid "
            "ImageOrientationPatient. The source orientation is incomplete."
        )
    if any(not _has_explicit_pixel_spacing(image) for image in images):
        raise ValueError(
            "Cannot resample this stack reliably: PixelSpacing is missing from at least "
            "one source slice."
        )

    first_row, first_col = _image_axes(images[0], source_geometry.row_dir, source_geometry.col_dir)
    normal_ref = _unit(np.cross(first_row, first_col))
    if np.linalg.norm(normal_ref) <= 1e-8:
        raise ValueError("The source ImageOrientationPatient is degenerate; resampling stopped.")

    records = []
    for image in images:
        row, col = _image_axes(image, first_row, first_col)
        row_spacing, col_spacing = _image_pixel_spacing(image)
        position = _image_patient_position(image, normal_ref)
        if position is None:
            raise ValueError(
                "Cannot resample this stack to patient space: at least one slice lacks "
                "ImagePositionPatient and a usable SliceLocation."
            )
        normal = _unit(np.cross(row, col))
        if float(np.dot(normal, normal_ref)) < 0:
            normal = -normal
        angle = float(np.degrees(np.arccos(np.clip(np.dot(normal, normal_ref), -1.0, 1.0))))
        records.append({
            "image": image,
            "row": row,
            "col": col,
            "normal": normal,
            "position": np.asarray(position, dtype=np.float64),
            "row_spacing": row_spacing,
            "col_spacing": col_spacing,
            "plane_coordinate": float(np.dot(position, normal_ref)),
            "orientation_angle_deg": angle,
        })
    records.sort(key=lambda record: record["plane_coordinate"])

    max_orientation_change = max(record["orientation_angle_deg"] for record in records)
    if max_orientation_change > 15.0:
        raise ValueError(
            "Slice orientations change by more than 15 degrees within this stack. "
            "A single regular patient-space grid cannot be reconstructed reliably; "
            "separate the acquisition or review the source series."
        )
    plane_coordinates = np.asarray([record["plane_coordinate"] for record in records], dtype=np.float64)
    plane_gaps = np.diff(plane_coordinates)
    if not np.all(np.isfinite(plane_coordinates)) or np.any(plane_gaps <= 1e-3):
        raise ValueError(
            "Duplicate or non-increasing slice planes remain after acquisition grouping. "
            "MedView will not combine ambiguous time points/echoes into one volume."
        )

    positions = np.asarray([record["position"] for record in records], dtype=np.float64)
    step_vectors = np.diff(positions, axis=0)
    median_step = np.median(step_vectors, axis=0)
    if float(np.linalg.norm(median_step)) <= 1e-8:
        median_step = normal_ref * float(np.median(plane_gaps))

    median_row_spacing = float(np.median([record["row_spacing"] for record in records]))
    median_col_spacing = float(np.median([record["col_spacing"] for record in records]))
    source_basis = np.column_stack([
        first_row * median_col_spacing,
        first_col * median_row_spacing,
        median_step,
    ])
    try:
        if not np.all(np.isfinite(source_basis)) or abs(float(np.linalg.det(source_basis))) <= 1e-8:
            raise np.linalg.LinAlgError("singular source basis")
        source_basis_inverse = np.linalg.inv(source_basis)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Source slice geometry is singular; patient-space resampling is not possible.") from exc
    output_spacing = []
    for axis in range(3):
        basis_component = float(np.linalg.norm(source_basis_inverse[:, axis]))
        if not np.isfinite(basis_component) or basis_component <= 1e-10:
            raise ValueError("Source geometry cannot determine a regular patient-axis spacing.")
        output_spacing.append(max(0.05, 1.0 / basis_component))
    spacing_x, spacing_y, spacing_z = output_spacing

    corners = []
    source_shapes = []
    for record in records:
        image = record["image"]
        pixels = np.asarray(image.modality_pixels)
        if pixels.ndim != 2:
            raise ValueError("Patient-space resampling supports only 2-D grayscale source frames.")
        rows, cols = pixels.shape
        source_shapes.append([int(rows), int(cols)])
        for x_index in (0.0, float(cols - 1)):
            for y_index in (0.0, float(rows - 1)):
                corners.append(
                    record["position"]
                    + x_index * record["col_spacing"] * record["row"]
                    + y_index * record["row_spacing"] * record["col"]
                )
    corners = np.asarray(corners, dtype=np.float64)
    if corners.size == 0 or not np.all(np.isfinite(corners)):
        raise ValueError("Source patient-space bounds are invalid; resampling stopped.")
    minimum = np.min(corners, axis=0)
    maximum = np.max(corners, axis=0)
    dimensions_xyz = np.ceil(
        (maximum - minimum) / np.asarray(output_spacing) - 1e-8
    ).astype(np.int64) + 1
    nx, ny, nz = [int(value) for value in dimensions_xyz]
    voxel_count = int(nx) * int(ny) * int(nz)
    if min(nx, ny, nz) < 1 or voxel_count > int(max_voxels):
        raise ValueError(
            f"Patient-space resampling would require {nx}×{ny}×{nz} voxels "
            f"({voxel_count:,} total), exceeding the safe limit of {max_voxels:,}. "
            "Reduce the field of view or process a smaller stack."
        )

    # Include the source pixel-corner projections when determining support.
    # This matters when a small orientation variation makes the projected plane
    # coordinate vary slightly across an image. Outside the acquisition support,
    # the output remains zero instead of smearing an endpoint slice indefinitely.
    corner_coordinates = corners @ normal_ref
    support_low = float(np.min(corner_coordinates) - 0.5 * plane_gaps[0])
    support_high = float(np.max(corner_coordinates) + 0.5 * plane_gaps[-1])

    # Resampling is calibrated in modality-value space. Zero is water-like for
    # CT (and rendered mid-gray under brain windows), so using it as padding
    # creates conspicuous rectangular/wedge artifacts outside the acquired
    # source footprint. Fill unsupported samples with the lowest finite source
    # value instead; for CT this is air/out-of-field and maps to black, while
    # source voxels inside the support are left untouched.
    finite_minima = []
    for record in records:
        pixels = np.asarray(record["image"].modality_pixels, dtype=np.float32)
        if pixels.size and np.isfinite(pixels).any():
            finite_minima.append(float(np.nanmin(pixels)))
    background_value = min(finite_minima) if finite_minima else 0.0
    if any(str(getattr(record["image"], "modality", "")).upper() == "CT" for record in records):
        # Calibrated CT background is air. Use at most -1024 HU even when the
        # cropped source field happens not to contain air voxels.
        background_value = min(background_value, -1024.0)
    output = np.full((nz, ny, nx), background_value, dtype=np.float32)
    x_values = minimum[0] + np.arange(nx, dtype=np.float64) * spacing_x
    all_y_values = minimum[1] + np.arange(ny, dtype=np.float64) * spacing_y

    for zi in range(nz):
        if progress:
            progress(zi, nz, f"Resampling patient-aligned slice {zi + 1}/{nz}...")
        world_z = float(minimum[2] + zi * spacing_z)
        for row_start in range(0, ny, 64):
            row_end = min(ny, row_start + 64)
            y_values = all_y_values[row_start:row_end]
            chunk_shape = (row_end - row_start, nx)
            world_x = np.broadcast_to(x_values[None, :], chunk_shape)
            world_y = np.broadcast_to(y_values[:, None], chunk_shape)
            q = (
                normal_ref[0] * world_x
                + normal_ref[1] * world_y
                + normal_ref[2] * world_z
            )
            hi = np.searchsorted(plane_coordinates, q, side="right")
            lo_index = np.clip(hi - 1, 0, len(records) - 1)
            hi_index = np.clip(hi, 0, len(records) - 1)
            q0 = plane_coordinates[lo_index]
            q1 = plane_coordinates[hi_index]
            alpha = np.divide(
                q - q0,
                q1 - q0,
                out=np.zeros(chunk_shape, dtype=np.float64),
                where=(q1 - q0) > 1e-8,
            )
            alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
            supported = (q >= support_low - 1e-4) & (q <= support_high + 1e-4)

            # Bind the per-iteration arrays as defaults: the closure is called
            # inside the same iteration today, but a default keeps it correct
            # even if it ever escapes the loop (B023).
            def sample_assigned(
                indices: np.ndarray,
                _chunk_shape=chunk_shape,
                _world_x=world_x,
                _world_y=world_y,
                _world_z=world_z,
            ) -> tuple[np.ndarray, np.ndarray]:
                sampled = np.full(_chunk_shape, background_value, dtype=np.float32)
                valid_output = np.zeros(_chunk_shape, dtype=bool)
                for source_index in np.unique(indices):
                    selection = indices == source_index
                    record = records[int(source_index)]
                    rel_x = _world_x[selection] - record["position"][0]
                    rel_y = _world_y[selection] - record["position"][1]
                    rel_z = _world_z - record["position"][2]
                    source_col = (
                        rel_x * record["row"][0]
                        + rel_y * record["row"][1]
                        + rel_z * record["row"][2]
                    ) / record["col_spacing"]
                    source_row = (
                        rel_x * record["col"][0]
                        + rel_y * record["col"][1]
                        + rel_z * record["col"][2]
                    ) / record["row_spacing"]
                    source_pixels = np.asarray(record["image"].modality_pixels, dtype=np.float32)
                    values, valid = _bilinear_sample(source_pixels, source_col, source_row)
                    sampled[selection] = values
                    valid_output[selection] = valid
                return sampled, valid_output

            first_sample, first_valid = sample_assigned(lo_index)
            second_sample, second_valid = sample_assigned(hi_index)
            first_weight = (1.0 - alpha) * first_valid
            second_weight = alpha * second_valid
            total_weight = first_weight + second_weight
            chunk = np.divide(
                first_sample * first_weight + second_sample * second_weight,
                total_weight,
                out=np.full(chunk_shape, background_value, dtype=np.float32),
                where=total_weight > 1e-8,
            )
            chunk[~supported] = background_value
            output[zi, row_start:row_end, :] = chunk

    output_geometry = VolumeGeometry(
        shape=tuple(int(value) for value in output.shape),
        origin=minimum.astype(np.float64),
        row_dir=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        col_dir=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        slice_dir=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        spacing_row=float(spacing_y),
        spacing_col=float(spacing_x),
        spacing_slice=float(spacing_z),
        spacing_slice_normal=float(spacing_z),
        orientation_label="Patient-axis aligned (LPS)",
        warnings=list(source_geometry.warnings),
    )
    center_x = minimum[0] + (nx - 1) * spacing_x / 2.0
    center_y = minimum[1] + (ny - 1) * spacing_y / 2.0
    representative_images = []
    for zi in range(nz):
        point = np.array(
            [center_x, center_y, minimum[2] + zi * spacing_z], dtype=np.float64
        )
        coordinate = float(np.dot(point, normal_ref))
        nearest = int(np.argmin(np.abs(plane_coordinates - coordinate)))
        representative_images.append(records[nearest]["image"])
    info = {
        "method": "patient-axis linear resampling",
        "source_frame_count": len(images),
        "source_matrix_shapes_yx": source_shapes,
        "output_shape_zyx": [nz, ny, nx],
        "output_spacing_xyz_mm": [spacing_x, spacing_y, spacing_z],
        "max_orientation_change_deg": max_orientation_change,
        "source_plane_spacing_mm": [float(value) for value in plane_gaps],
    }
    return output, output_geometry, representative_images, info

def prepare_series_volume(
    images: Iterable[DicomImage],
    *,
    progress: Callable[[int, int, str], None] | None = None,
    decode_missing: bool = True,
    min_slices: int = 2,
) -> PreparedVolume:
    """Decode and prepare a patient-axis volume from a DICOM slice stack.

    Single, regular axial stacks retain their source grid. Stacks with varying
    dimensions/spacing/orientation, irregular intervals, gantry tilt, or a
    non-axial orientation are resampled to a regular LPS-aligned grid. The
    original source images remain available for DICOM SEG mapping/export.
    """
    source_images = list(images)
    errors: list[tuple[str, str]] = []
    total = len(source_images)
    for index, image in enumerate(source_images, start=1):
        if progress:
            progress(index - 1, max(1, total), f"Decoding DICOM slice {index}/{total}: {image.path.name}")
        if decode_missing and (not image.pixels_loaded or image.modality_pixels is None):
            try:
                ensure_pixels_loaded(image)
            except Exception as exc:
                errors.append((str(image.path), str(exc)))
        if progress:
            progress(index, max(1, total), f"Prepared DICOM slice {index}/{total}")

    loaded = [
        image for image in source_images
        if getattr(image, "modality_pixels", None) is not None
        and np.asarray(image.modality_pixels).ndim == 2
    ]
    if not loaded:
        detail = f" First decode error: {errors[0][1]}" if errors else ""
        raise ValueError("No readable grayscale DICOM slices were available." + detail)

    compatible = sort_images_by_patient_position(loaded)
    minimum = max(1, int(min_slices))
    if len(compatible) < minimum:
        raise ValueError(
            f"Need at least {minimum} readable slice(s) to form a volume; found {len(compatible)}."
        )

    source_geometry = geometry_from_images(compatible)
    source_report = slice_spacing_report(compatible)
    duplicate_intervals = [
        gap for gap in source_report.get("gaps", [])
        if float(gap[1]) <= 1e-6
    ]
    plane_coordinates = _slice_plane_coordinates(compatible)
    has_duplicate_planes = (
        plane_coordinates is not None
        and len(plane_coordinates) > 1
        and np.any(np.abs(np.diff(np.sort(plane_coordinates))) <= 1e-3)
    )
    if duplicate_intervals or has_duplicate_planes:
        raise ValueError(
            "This stack contains duplicate spatial slice positions. MedView separates "
            "time/echo/acquisition stacks when their DICOM dimension metadata is clear; "
            "these duplicates are still ambiguous, so volume preparation stopped rather "
            "than combining phases or echoes."
        )

    needs_resampling, reasons = _needs_patient_grid(compatible, source_geometry, source_report)
    if needs_resampling:
        volume, geometry, display_images, resampling_info = _resample_to_patient_grid(
            compatible,
            source_geometry,
            progress=progress,
        )
        message = "Resampled to a regular patient-axis grid: " + ", ".join(reasons) + "."
        if message not in geometry.warnings:
            geometry.warnings.append(message)
    else:
        volume = np.stack(
            [np.asarray(image.modality_pixels, dtype=np.float32) for image in compatible],
            axis=0,
        )
        geometry = source_geometry
        display_images = list(compatible)
        resampling_info = {"method": "source grid retained", "output_shape": list(volume.shape)}

    min_value = float(np.min(volume))
    max_value = float(np.max(volume))
    spacing_row = float(geometry.spacing_row)
    spacing_col = float(geometry.spacing_col)
    spacing_slice = float(geometry.spacing_slice) if geometry.spacing_slice > 0 else 1.0

    return PreparedVolume(
        images=display_images,
        volume=volume,
        geometry=geometry,
        spacing_row=spacing_row,
        spacing_col=spacing_col,
        spacing_slice=spacing_slice,
        slice_spacing_report=source_report,
        decode_errors=errors,
        min_value=min_value,
        max_value=max_value,
        source_images=list(compatible),
        resampled=needs_resampling,
        resampling_info=resampling_info,
    )
