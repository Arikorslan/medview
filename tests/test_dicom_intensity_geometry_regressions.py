"""Focused regressions for DICOM pixel transforms and affine volume geometry."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def _write_dicom(path: Path, pixels: np.ndarray, *, photometric="MONOCHROME2") -> FileDataset:
    arr = np.asarray(pixels)
    if arr.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("int16")):
        arr = arr.astype(np.uint16)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientName = "Regression^Fixture"
    ds.PatientID = "REG001"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Rows, ds.Columns = arr.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = arr.dtype.itemsize * 8
    ds.BitsStored = ds.BitsAllocated
    ds.HighBit = ds.BitsStored - 1
    ds.PixelRepresentation = int(arr.dtype == np.dtype("int16"))
    ds.PixelData = arr.tobytes()
    return ds


def _image(dataset, values, *, photometric="MONOCHROME2", wc=1.5, ww=4.0):
    from medview.dicom_loader import DicomImage

    values = np.asarray(values, dtype=np.float32)
    return DicomImage(
        path=Path("synthetic.dcm"),
        dataset=dataset,
        rows=values.shape[0],
        cols=values.shape[1],
        bits_allocated=16,
        bits_stored=16,
        pixel_representation=0,
        samples_per_pixel=1,
        photometric=photometric,
        slope=1.0,
        intercept=0.0,
        window_center=wc,
        window_width=ww,
        pixel_spacing=(0.7, 0.8),
        modality_pixels=values,
        pixels_loaded=True,
        voi_lut_function=str(getattr(dataset, "VOILUTFunction", "LINEAR")),
    )


def test_modality_lut_is_applied_instead_of_rescale_slope_intercept(tmp_path):
    from medview.dicom_loader import ensure_pixels_loaded, load_dicom

    path = tmp_path / "modality-lut.dcm"
    ds = _write_dicom(path, np.array([[0, 1, 2, 3]], dtype=np.uint16))
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 16]
    lut.LUTData = np.array([0, 100, 500, 1000], dtype="<u2").tobytes()
    lut.ModalityLUTType = "HU"
    ds.ModalityLUTSequence = Sequence([lut])
    # The LUT takes precedence; these tags must not be applied a second time.
    ds.RescaleSlope = 10
    ds.RescaleIntercept = -50
    ds.save_as(str(path), enforce_file_format=True)

    eager = load_dicom(path)
    assert np.array_equal(eager.modality_pixels, [[0, 100, 500, 1000]])

    lazy = load_dicom(path, defer_pixels=True)
    ensure_pixels_loaded(lazy)
    assert np.array_equal(lazy.modality_pixels, eager.modality_pixels)


def test_shared_enhanced_pixel_transform_and_orientation_are_read(tmp_path):
    from medview.dicom_loader import load_dicom_frames

    path = tmp_path / "enhanced-shared-fg.dcm"
    ds = _write_dicom(path, np.array([[[1, 2]], [[3, 4]]], dtype=np.uint16))
    ds.NumberOfFrames = 2
    shared = Dataset()
    measures = Dataset()
    measures.PixelSpacing = [0.7, 0.8]
    shared.PixelMeasuresSequence = Sequence([measures])
    shared_orientation = Dataset()
    shared_orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    shared.PlaneOrientationSequence = Sequence([shared_orientation])
    transform = Dataset()
    transform.RescaleSlope = 2
    transform.RescaleIntercept = -3
    shared.PixelValueTransformationSequence = Sequence([transform])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])

    frames = []
    for index, z in enumerate((0, 3)):
        group = Dataset()
        position = Dataset()
        position.ImagePositionPatient = [0, 0, z]
        group.PlanePositionSequence = Sequence([position])
        if index == 0:
            orientation = Dataset()
            orientation.ImageOrientationPatient = [1, 0, 0, 0, 0, 1]
            group.PlaneOrientationSequence = Sequence([orientation])
        frames.append(group)
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.save_as(str(path), enforce_file_format=True)

    loaded = load_dicom_frames(path)
    assert len(loaded) == 2
    assert np.array_equal(loaded[0].modality_pixels, [[-1, 1]])
    assert np.array_equal(loaded[1].modality_pixels, [[3, 5]])
    assert loaded[0].frame_meta["image_orientation_patient"] == (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert loaded[1].frame_meta["image_orientation_patient"] == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def test_voi_lut_and_dicom_window_functions_match_native_and_mpr_paths():
    from medview.dicom_loader import apply_window_level, apply_window_level_array
    from medview.widgets.mpr_dialog import _normalize_to_u8

    ds = Dataset()
    ds.PixelRepresentation = 0
    ds.WindowCenter = 1.5
    ds.WindowWidth = 4
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 8]
    lut.LUTData = [0, 50, 200, 255]
    ds.VOILUTSequence = Sequence([lut])
    values = np.array([[0, 1, 2, 3]], dtype=np.float32)
    image = _image(ds, values)
    expected_lut = np.array([[0, 50, 200, 255]], dtype=np.uint8)
    assert np.array_equal(apply_window_level(image, image.window_center, image.window_width), expected_lut)
    assert np.array_equal(
        _normalize_to_u8(values, image.window_center, image.window_width,
                         dataset=ds, use_voi_lut=True),
        expected_lut,
    )

    line = apply_window_level_array(
        np.array([[7, 8, 9, 10, 11, 12]], dtype=np.float32), 10, 5
    )
    assert np.array_equal(line, [[0, 32, 96, 159, 223, 255]])
    exact = apply_window_level_array(np.array([[8, 10, 12]], dtype=np.float32), 10, 4,
                                     voi_lut_function="LINEAR_EXACT")
    assert np.array_equal(exact, [[0, 128, 255]])
    sigmoid = apply_window_level_array(np.array([[9, 10, 11]], dtype=np.float32), 10, 2,
                                       voi_lut_function="SIGMOID")
    assert sigmoid[0, 0] < sigmoid[0, 1] < sigmoid[0, 2]
    assert sigmoid[0, 1] == 128


def test_monochrome1_inversion_is_consistent_in_native_and_mpr_normalizers():
    from medview.dicom_loader import apply_window_level
    from medview.widgets.mpr_dialog import _normalize_to_u8
    from medview.widgets.mpr_workstation import _normalize_to_u8 as normalize_workstation

    values = np.array([[0, 1, 2, 3]], dtype=np.float32)
    image = _image(Dataset(), values, photometric="MONOCHROME1")
    native = apply_window_level(image, image.window_center, image.window_width)
    mpr_dialog = _normalize_to_u8(values, image.window_center, image.window_width,
                                  photometric="MONOCHROME1")
    mpr_workstation = normalize_workstation(values, image.window_center, image.window_width,
                                             photometric="MONOCHROME1")
    assert np.array_equal(native, mpr_dialog)
    assert np.array_equal(native, mpr_workstation)
    assert np.all(np.diff(native[0].astype(np.int16)) < 0)


def _geometry_image(position, orientation=(1, 0, 0, 0, 1, 0), instance=0):
    return SimpleNamespace(
        rows=8,
        cols=9,
        pixel_spacing=(0.5, 0.8),
        dataset=SimpleNamespace(),
        slice_location=float(position[2]),
        instance_number=instance,
        frame_index=0,
        frame_meta={
            "image_position_patient": tuple(position),
            "image_orientation_patient": tuple(orientation),
        },
    )


def test_oblique_slice_sort_uses_plane_normal_projection():
    from medview.mpr.volume_geometry import sort_images_by_patient_position
    from medview.volume_preparation import prepare_series_volume

    # IOP normal is (0,-1,0). Patient Z is deliberately non-monotonic, so
    # sorting by IPP[2]/SliceLocation would produce the wrong order.
    images = [
        _geometry_image((0, 0, 20), (1, 0, 0, 0, 0, 1), instance=1),
        _geometry_image((5, -5, 0), (1, 0, 0, 0, 0, 1), instance=2),
        _geometry_image((2, -10, 30), (1, 0, 0, 0, 0, 1), instance=3),
    ]
    ordered = sort_images_by_patient_position(images)
    assert [image.instance_number for image in ordered] == [1, 2, 3]

    # Confirm the production volume-preparation path uses the same ordering.
    for image in images:
        image.modality_pixels = np.full((8, 9), image.instance_number, dtype=np.float32)
        image.pixels_loaded = True
        image.path = Path(f"slice-{image.instance_number}.dcm")
    prepared = prepare_series_volume(images, decode_missing=False)
    assert prepared.resampled is True
    assert [image.instance_number for image in prepared.source_images] == [1, 2, 3]
    assert np.allclose(prepared.geometry.row_dir, [1, 0, 0])
    assert np.allclose(prepared.geometry.col_dir, [0, 1, 0])
    assert np.allclose(prepared.geometry.slice_dir, [0, 0, 1])
    assert prepared.volume.ndim == 3
    assert prepared.volume.shape == prepared.geometry.shape


def test_duplicate_positions_are_reported_as_nonuniform_geometry():
    from medview.mpr.volume_geometry import geometry_from_images, slice_spacing_report

    images = [
        _geometry_image((0, 0, 0), instance=1),
        _geometry_image((0, 0, 0), instance=2),
        _geometry_image((0, 0, 2), instance=3),
    ]
    report = slice_spacing_report(images)
    assert report["uniform"] is False
    assert report["gaps"] and report["gaps"][0][1] == 0.0
    geometry = geometry_from_images(images)
    assert any("duplicate adjacent" in warning.lower() for warning in geometry.warnings)


def _linear_field_image(position, *, instance, shape=(5, 6), spacing=(1.0, 1.0), orientation=(1, 0, 0, 0, 1, 0)):
    """Make a source slice whose value is a linear function of LPS position."""
    image = _geometry_image(position, orientation, instance=instance)
    image.rows, image.cols = shape
    image.pixel_spacing = tuple(spacing)
    image.path = Path(f"linear-{instance}.dcm")
    row_dir = np.asarray(orientation[:3], dtype=np.float64)
    col_dir = np.asarray(orientation[3:6], dtype=np.float64)
    row_spacing, col_spacing = spacing
    origin = np.asarray(position, dtype=np.float64)
    pixels = np.zeros(shape, dtype=np.float32)
    for row in range(shape[0]):
        for col in range(shape[1]):
            point = origin + col * col_spacing * row_dir + row * row_spacing * col_dir
            pixels[row, col] = point[0] + 2.0 * point[1] + 3.0 * point[2]
    image.modality_pixels = pixels
    image.pixels_loaded = True
    return image


def _series_manager_image(position, *, instance, temporal=None, acquisition=None, modality="CT"):
    image = _geometry_image(position, instance=instance)
    image.path = Path(f"series-{instance}.dcm")
    image.sop_instance_uid = f"1.2.826.0.1.3680043.10.543.{instance}"
    image.patient_id = "PATIENT-1"
    image.patient_name = "Test^Patient"
    image.study_uid = "1.2.826.0.1.3680043.10.543.100"
    image.study_description = "Test study"
    image.study_date = "20240101"
    image.series_uid = "1.2.826.0.1.3680043.10.543.200"
    image.series_description = "Test CT"
    image.modality = modality
    if temporal is not None:
        image.frame_meta["temporal_position_index"] = temporal
    if acquisition is not None:
        image.frame_meta["acquisition_number"] = acquisition
    image.modality_pixels = np.full((8, 9), float(instance), dtype=np.float32)
    image.pixels_loaded = True
    return image


def test_irregular_axial_stack_is_resampled_onto_regular_patient_grid():
    from medview.volume_preparation import prepare_series_volume

    # Input order is scrambled and slice gaps are 2 mm then 3 mm. Linear values
    # let this test check both sorting and the interpolation result in LPS space.
    images = [
        _linear_field_image((0, 0, 5), instance=3),
        _linear_field_image((0, 0, 0), instance=1),
        _linear_field_image((0, 0, 2), instance=2),
    ]
    prepared = prepare_series_volume(images, decode_missing=False)
    assert prepared.resampled is True
    assert [image.instance_number for image in prepared.source_images] == [1, 2, 3]
    assert prepared.volume.shape == prepared.geometry.shape
    assert np.allclose(prepared.geometry.row_dir, [1, 0, 0])
    assert np.allclose(prepared.geometry.col_dir, [0, 1, 0])
    assert np.allclose(prepared.geometry.slice_dir, [0, 0, 1])
    assert np.isclose(prepared.geometry.spacing_slice, 2.5)

    z, y, x = np.indices(prepared.volume.shape, dtype=np.float64)
    patient_x = prepared.geometry.origin[0] + x * prepared.geometry.spacing_col
    patient_y = prepared.geometry.origin[1] + y * prepared.geometry.spacing_row
    patient_z = prepared.geometry.origin[2] + z * prepared.geometry.spacing_slice
    expected = patient_x + 2.0 * patient_y + 3.0 * patient_z
    assert np.allclose(prepared.volume, expected, atol=1e-4)
    assert "patient-axis linear resampling" in prepared.resampling_info["method"]


def test_varying_matrix_and_pixel_spacing_resample_and_retain_sources():
    from medview.volume_preparation import prepare_series_volume

    images = [
        _linear_field_image((0, 0, 0), instance=1, shape=(4, 5), spacing=(1.0, 1.0)),
        _linear_field_image((0, 0, 2), instance=2, shape=(6, 5), spacing=(0.5, 1.0)),
        _linear_field_image((0, 0, 4), instance=3, shape=(5, 5), spacing=(0.75, 1.0)),
    ]
    prepared = prepare_series_volume(images, decode_missing=False)
    assert prepared.resampled is True
    assert prepared.resampling_info["source_matrix_shapes_yx"] == [[4, 5], [6, 5], [5, 5]]
    assert len(prepared.source_images) == 3
    assert all(any(source is image for image in images) for source in prepared.source_images)
    assert prepared.volume.shape == prepared.geometry.shape
    assert np.allclose(prepared.geometry.row_dir, [1, 0, 0])
    assert np.allclose(prepared.geometry.col_dir, [0, 1, 0])
    assert np.allclose(prepared.geometry.slice_dir, [0, 0, 1])
    assert np.isfinite(prepared.volume).all()


def test_ambiguous_duplicate_positions_stop_volume_preparation():
    from medview.volume_preparation import prepare_series_volume

    images = [
        _series_manager_image((0, 0, 0), instance=1),
        _series_manager_image((0, 0, 0), instance=2),
        _series_manager_image((0, 0, 2), instance=3),
    ]
    with pytest.raises(ValueError, match="duplicate spatial slice positions"):
        prepare_series_volume(images, decode_missing=False)


def test_series_manager_splits_exact_metadata_separated_acquisitions():
    from medview.series_model import SeriesManager
    from medview.volume_preparation import prepare_series_volume

    manager = SeriesManager()
    for phase in (1, 2):
        for slice_index, z in enumerate((0, 2, 4), start=1):
            image = _series_manager_image(
                (0, 0, z),
                instance=phase * 10 + slice_index,
                temporal=phase,
            )
            manager.add_image(image)
    manager.sort_all()
    study = manager.patients["PATIENT-1"].studies["1.2.826.0.1.3680043.10.543.100"]
    stacks = list(study.series.values())
    assert len(stacks) == 2
    assert sorted(len(stack.images) for stack in stacks) == [3, 3]
    assert all("time" in stack.dimension_label for stack in stacks)
    for stack in stacks:
        prepared = prepare_series_volume(stack.images, decode_missing=False)
        assert prepared.resampled is False
        assert len(prepared.source_images) == 3

    # Different acquisition numbers across a single non-duplicated stack do
    # not trigger a split. Metadata must prove repeated spatial coverage.
    other = SeriesManager()
    for idx, (z, acquisition) in enumerate(((0, 1), (2, 2), (4, 1), (6, 2)), start=1):
        other.add_image(_series_manager_image((0, 0, z), instance=100 + idx, acquisition=acquisition))
    other.sort_all()
    other_study = other.patients["PATIENT-1"].studies["1.2.826.0.1.3680043.10.543.100"]
    assert len(other_study.series) == 1


@pytest.mark.parametrize("modality", ["CT", "MR"])
def test_series_manager_splits_nested_acquisition_coverage(modality):
    from medview.series_model import SeriesManager
    from medview.volume_preparation import prepare_series_volume

    manager = SeriesManager()
    short_stack = [0.0, 1.25, 2.5, 3.75, 5.0]
    long_stack = [-3.75, -2.5, -1.25, *short_stack]
    for acquisition, positions in ((1, short_stack), (2, long_stack)):
        for index, z in enumerate(positions, start=1):
            manager.add_image(
                _series_manager_image(
                    (0, 0, z),
                    instance=acquisition * 100 + index,
                    acquisition=acquisition,
                    modality=modality,
                )
            )

    manager.sort_all()
    study = manager.patients["PATIENT-1"].studies["1.2.826.0.1.3680043.10.543.100"]
    stacks = list(study.series.values())
    assert sorted(len(stack.images) for stack in stacks) == [5, 8]
    assert {stack.dimension_label for stack in stacks} == {
        "acquisition 1",
        "acquisition 2",
    }
    for stack in stacks:
        prepared = prepare_series_volume(stack.images, decode_missing=False)
        assert prepared.volume.shape[0] == len(stack.images)
        assert prepared.resampled is False


def test_series_manager_does_not_split_acquisitions_with_weak_plane_overlap():
    from medview.series_model import SeriesManager

    manager = SeriesManager()
    for acquisition, positions in ((1, range(10)), (2, range(1, 13))):
        for index, z in enumerate(positions, start=1):
            manager.add_image(
                _series_manager_image(
                    (0, 0, z),
                    instance=acquisition * 100 + index,
                    acquisition=acquisition,
                )
            )
    manager.sort_all()
    study = manager.patients["PATIENT-1"].studies["1.2.826.0.1.3680043.10.543.100"]
    assert len(study.series) == 1
    assert len(next(iter(study.series.values())).images) == 22


def test_enhanced_frame_temporal_index_metadata_is_loaded_and_partitioned(tmp_path):
    from pydicom.tag import Tag
    from medview.dicom_loader import load_dicom_frames
    from medview.series_model import SeriesManager

    path = tmp_path / "enhanced-temporal.dcm"
    ds = _write_dicom(path, np.arange(4 * 2 * 2, dtype=np.uint16).reshape(4, 2, 2))
    ds.NumberOfFrames = 4
    shared = Dataset()
    measures = Dataset()
    measures.PixelSpacing = [1.0, 1.0]
    shared.PixelMeasuresSequence = Sequence([measures])
    shared_orientation = Dataset()
    shared_orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    shared.PlaneOrientationSequence = Sequence([shared_orientation])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    dimension = Dataset()
    dimension.DimensionIndexPointer = Tag(0x00209128)  # TemporalPositionIndex
    dimension.FunctionalGroupPointer = Tag(0x00209111)  # FrameContentSequence
    ds.DimensionIndexSequence = Sequence([dimension])

    groups = []
    for phase, z in ((1, 0), (1, 2), (2, 0), (2, 2)):
        frame = Dataset()
        content = Dataset()
        content.TemporalPositionIndex = phase
        content.DimensionIndexValues = [phase]
        frame.FrameContentSequence = Sequence([content])
        position = Dataset()
        position.ImagePositionPatient = [0, 0, z]
        frame.PlanePositionSequence = Sequence([position])
        groups.append(frame)
    ds.PerFrameFunctionalGroupsSequence = Sequence(groups)
    ds.save_as(str(path), enforce_file_format=True)

    images = load_dicom_frames(path)
    assert [image.frame_meta["temporal_position_index"] for image in images] == [1, 1, 2, 2]
    assert [image.frame_meta["dimension_index_values"] for image in images] == [(1,), (1,), (2,), (2,)]
    manager = SeriesManager()
    for image in images:
        manager.add_image(image)
    manager.sort_all()
    study = next(iter(manager.patients.values())).studies[images[0].study_uid]
    assert sorted(len(stack.images) for stack in study.series.values()) == [2, 2]
    assert all(stack.dimension_label.startswith("time ") for stack in study.series.values())


def test_resampled_dicom_seg_uses_output_geometry_and_references_original_sources(tmp_path):
    pytest.importorskip("highdicom")
    from medview.mpr.volume_geometry import VolumeGeometry
    from medview.segmentation.io.dicom_seg import (
        export_dicom_seg,
        import_dicom_seg,
        map_dicom_seg_to_volume,
    )

    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()
    source_datasets = []
    for index, z in enumerate((0, 2, 4), start=1):
        path = tmp_path / f"source-{index}.dcm"
        ds = _write_dicom(path, np.zeros((3, 4), dtype=np.uint16))
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.SliceThickness = 2.0
        ds.PixelSpacing = [1.0, 1.0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, z]
        ds.InstanceNumber = index
        source_datasets.append(ds)

    geometry = VolumeGeometry(
        shape=(3, 4, 5),
        origin=np.array([0.0, 0.0, 0.0]),
        row_dir=np.array([1.0, 0.0, 0.0]),
        col_dir=np.array([0.0, 1.0, 0.0]),
        slice_dir=np.array([0.0, 0.0, 1.0]),
        spacing_row=1.0,
        spacing_col=0.75,
        spacing_slice=2.0,
        spacing_slice_normal=2.0,
    )
    labels = np.zeros(geometry.shape, dtype=np.uint16)
    labels[0, 1, 2] = 1
    labels[1, 2, 3] = 2
    output_path = tmp_path / "resampled-seg.dcm"
    export_dicom_seg(
        output_path,
        labels,
        source_datasets=source_datasets,
        label_map={1: "First", 2: "Second"},
        geometry=geometry,
        resampled=True,
    )

    import pydicom
    seg_ds = pydicom.dcmread(str(output_path))
    assert (int(seg_ds.Rows), int(seg_ds.Columns)) == (4, 5)
    assert str(seg_ds.FrameOfReferenceUID) == frame_uid
    referenced = {str(item.ReferencedSOPInstanceUID) for item in seg_ds.SourceImageSequence}
    assert referenced == {str(item.SOPInstanceUID) for item in source_datasets}

    imported = import_dicom_seg(output_path)
    mapped = map_dicom_seg_to_volume(
        imported,
        [],
        geometry.shape,
        volume_geometry=geometry,
    )
    assert mapped["report"]["mapped"] is True
    assert mapped["report"]["mapping_mode"].startswith("patient_space_")
    assert np.array_equal(mapped["labels"], labels)


def test_gantry_tilt_geometry_roundtrip_and_affine_voxel_volume():
    from medview.mpr.mpr_engine import MPREngine
    from medview.mpr.volume_geometry import geometry_from_images, slice_spacing_report
    from medview.segmentation.analysis.volume_calculator import volume_mm3
    from medview.segmentation_model import SegmentationModel

    images = [
        _geometry_image((0, 0, 0), instance=1),
        _geometry_image((2, 0, 3), instance=2),
        _geometry_image((4, 0, 6), instance=3),
    ]
    geometry = geometry_from_images(images)
    assert np.isclose(geometry.spacing_slice, np.sqrt(13.0))
    assert np.isclose(geometry.spacing_slice_normal, 3.0)
    assert np.allclose(geometry.slice_dir, np.array([2.0, 0.0, 3.0]) / np.sqrt(13.0))
    assert np.isclose(geometry.voxel_volume_mm3, 0.5 * 0.8 * 3.0)
    spacing_report = slice_spacing_report(images)
    assert np.isclose(spacing_report["median_step_length"], np.sqrt(13.0))
    assert np.isclose(spacing_report["median_normal_spacing"], 3.0)
    assert any("in-plane shift" in warning.lower() for warning in geometry.warnings)

    voxel = (1.25, 3.0, 4.5)
    patient = geometry.voxel_to_patient(*voxel)
    assert np.allclose(geometry.patient_to_voxel(patient), voxel)

    engine = MPREngine(np.zeros(geometry.shape, dtype=np.float32), geometry)
    plane = engine.make_coronal_plane()
    uv = (2.0, 1.5)
    assert np.allclose(plane.project_patient_to_uv(plane.patient_at(*uv)), uv)

    mask = np.ones((2, 2, 2), dtype=np.uint8)
    assert np.isclose(volume_mm3(mask, 0.5, 0.8, geometry.spacing_slice, geometry), 8 * 1.2)
    model = SegmentationModel(mask.shape)
    model.labels[:] = 1
    stats = model.stats_for_label(1, geometry=geometry)
    assert np.isclose(stats.volume_mm3, 8 * 1.2)


def test_patient_grid_resampling_pads_outside_source_with_air_not_zero():
    from medview.volume_preparation import prepare_series_volume

    angle = np.deg2rad(8.0)
    orientation = (float(np.cos(angle)), 0.0, float(-np.sin(angle)), 0.0, 1.0, 0.0)
    images = [
        _linear_field_image((0, 0, z), instance=i, shape=(12, 12),
                            spacing=(1.0, 1.0), orientation=orientation)
        for i, z in enumerate((0.0, 2.0, 4.0), start=1)
    ]
    # CT-like modality values: zero HU is gray in common brain windows, whereas
    # air is black. Padding beyond the tilted acquired footprint must not become
    # a conspicuous gray wedge in orthogonal MPR views.
    for image in images:
        image.modality = "CT"
        image.modality_pixels = np.full((12, 12), 40.0, dtype=np.float32)
    prepared = prepare_series_volume(images, decode_missing=False)
    assert prepared.resampled
    assert np.any(prepared.volume == -1024.0)
    assert np.all(np.isin(prepared.volume, [40.0, -1024.0]))
