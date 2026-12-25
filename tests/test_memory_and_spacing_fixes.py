"""Regression tests for the round-#3 fixes (memory peaks + invalid PixelSpacing).

Covers:
  * DICOM SEG payload is built once in its final layout (no 2x multi-segment
    volume), content-identical to the previous moveaxis/astype arrangement.
  * ``release_stacked_slice_pixels`` drops the per-slice buffers a stacked
    volume duplicates, keeps the requested slices, and leaves every released
    slice re-decodable to the same values.
  * Invalid ``PixelSpacing`` (0 / NaN / inf / one zero column) is reported as
    unknown rather than clamped to a tiny number, so millimetre measurements
    are replaced by pixel units instead of silently reading ~0 mm.

Repro/measurement scripts for the numbers quoted here live in the audit
report; see docs/scan_reports/SCAN_ROUND3_FINDINGS.md.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medview.dicom_loader import (  # noqa: E402
    DicomImage,
    ensure_pixels_loaded,
    load_dicom,
    load_dicom_frames,
)
from medview.measurements import _fmt_distance  # noqa: E402
from medview.mpr.volume_geometry import geometry_from_images  # noqa: E402
from medview.segmentation.io.dicom_seg import _segment_pixel_payload  # noqa: E402
from medview.volume_preparation import (  # noqa: E402
    prepare_series_volume,
    release_stacked_slice_pixels,
)


# --------------------------------------------------------------------------- helpers
def _write_slice(path: Path, *, instance: int, spacing, z: float = 0.0,
                 rows: int = 32, cols: int = 32, fill: int = 0) -> Path:
    fm = Dataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientID = "ANON"
    ds.SeriesInstanceUID = "1.2.3.4.5"
    ds.StudyInstanceUID = "1.2.3.4"
    ds.InstanceNumber = instance
    ds.Rows, ds.Columns = rows, cols
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.RescaleSlope = 1
    ds.RescaleIntercept = -1024
    if spacing is not None:
        ds.add_new((0x0028, 0x0030), "DS", spacing)
    arr = np.full((rows, cols), fill + instance, dtype=np.int16)
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=False)
    return path


def _legacy_payload(labels: np.ndarray, present: list[int]) -> np.ndarray:
    """The previous (2x peak) construction, kept as the reference oracle."""
    mask_4d = np.zeros((len(present), *labels.shape), dtype=np.uint8)
    for idx, label_val in enumerate(present):
        mask_4d[idx] = (labels == label_val).astype(np.uint8)
    return np.moveaxis(mask_4d, 0, -1).astype(np.uint8)


# ------------------------------------------------------- DICOM SEG payload (M1)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_seg_payload_matches_legacy_layout(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 6, size=(7, 9, 11), dtype=np.uint16)
    labels[labels == 4] = 0  # a gap in label numbering must not matter
    present = [int(v) for v in np.unique(labels) if int(v) != 0]

    payload = _segment_pixel_payload(labels, present)

    assert payload.dtype == np.uint8
    assert payload.shape == (*labels.shape, len(present))
    assert payload.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(payload, _legacy_payload(labels, present))


def test_seg_payload_single_segment_shape():
    labels = np.zeros((3, 4, 5), dtype=np.uint16)
    labels[1, 2, 3] = 1
    payload = _segment_pixel_payload(labels, [1])
    assert payload.shape == (3, 4, 5, 1)
    assert int(payload.sum()) == 1


def test_seg_payload_holds_one_volume_not_two():
    """Peak residency must be ~1x the payload, not the previous ~2x.

    Measured in a fresh interpreter (other tests would pollute process-wide
    counters) by sampling ``VmRSS`` from a background thread while the payload
    is built, so the *transient* second copy is observed. ``ru_maxrss`` is not
    usable here: a child forked from a memory-heavy pytest process inherits an
    inflated high-water baseline, which silently hid the regression this test
    exists to catch.
    """
    script = textwrap.dedent(
        """
        import sys, threading, time
        sys.path.insert(0, %r)

        def vm_rss_mb():
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
            return 0.0

        import numpy as np
        from medview.segmentation.io.dicom_seg import _segment_pixel_payload

        n, side = 24, 128
        labels = np.zeros((side, side, side), dtype=np.uint16)
        labels[10:60, 10:60, 10:60] = 3
        labels[60:100, 60:100, 60:100] = 7
        present = list(range(1, n + 1))

        peak = {"v": 0.0}
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                value = vm_rss_mb()
                if value > peak["v"]:
                    peak["v"] = value
                time.sleep(0.0002)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        baseline = vm_rss_mb()
        payload = _segment_pixel_payload(labels, present)
        time.sleep(0.01)
        stop.set()
        thread.join(timeout=2.0)

        print(f"{payload.nbytes / 1e6:.1f} {peak['v'] - baseline:.1f}")
        """
    ) % (str(Path(__file__).resolve().parents[1]),)

    res = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=180
    )
    assert res.returncode == 0, (res.stdout, res.stderr)
    payload_mb, growth_mb = (float(v) for v in res.stdout.split())

    # Old code needed ~2x the payload (mask_4d + the moveaxis().astype() copy).
    assert growth_mb < payload_mb * 1.6, (
        f"SEG payload peak regression: resident growth {growth_mb:.1f} MB for a "
        f"{payload_mb:.1f} MB payload (expected ~1x; the old 2x arrangement needs ~2x)"
    )


# ------------------------------------------------- stacked slice buffers (M2)
@pytest.fixture()
def small_series(tmp_path):
    paths = [
        _write_slice(tmp_path / f"s{i}.dcm", instance=i, spacing=["1.0", "1.0"], z=i * 1.0)
        for i in range(1, 5)
    ]
    images = []
    for p in paths:
        images.extend(load_dicom_frames(p, defer_pixels=True))
    return images


def test_release_drops_stacked_slice_buffers(small_series):
    prepared = prepare_series_volume(small_series)
    volume_bytes = prepared.volume.nbytes
    assert all(im.modality_pixels is not None for im in small_series)

    released = release_stacked_slice_pixels(prepared.images)

    assert released == len(small_series)
    for im in small_series:
        assert im.modality_pixels is None
        assert im.pixels_loaded is False
    # The stacked volume is what remains resident.
    assert prepared.volume.nbytes == volume_bytes


def test_release_keeps_requested_slice(small_series):
    prepared = prepare_series_volume(small_series)
    displayed = small_series[2]

    released = release_stacked_slice_pixels(prepared.images, keep=[displayed])

    assert released == len(small_series) - 1
    assert displayed.modality_pixels is not None
    assert displayed.pixels_loaded is True


def test_released_slices_redecode_to_the_same_values(small_series):
    prepared = prepare_series_volume(small_series)
    expected = prepared.volume.copy()

    release_stacked_slice_pixels(prepared.images)

    for z, im in enumerate(small_series):
        ensure_pixels_loaded(im)
        assert im.modality_pixels is not None
        np.testing.assert_array_equal(
            np.asarray(im.modality_pixels, dtype=np.float32), expected[z]
        )


def test_release_covers_resampled_source_stack(tmp_path):
    """A resampled volume keeps its decoded originals in ``source_images``.

    Those duplicate the stacked grid just as much as ``images`` does, so the
    release has to cover the union of both lists (as main_window does).
    """
    zs = [0.0, 1.0, 5.0, 6.0]  # irregular -> forces patient-space resampling
    paths = [
        _write_slice(tmp_path / f"r{i}.dcm", instance=i + 1, spacing=["1.0", "1.0"], z=z)
        for i, z in enumerate(zs)
    ]
    images = []
    for p in paths:
        images.extend(load_dicom_frames(p, defer_pixels=True))

    prepared = prepare_series_volume(images)
    assert prepared.resampled is True
    sources = list(prepared.source_images or [])
    assert sources and all(im.modality_pixels is not None for im in sources)

    targets = {}
    for image in list(prepared.images) + sources:
        if image is not None:
            targets[id(image)] = image
    released = release_stacked_slice_pixels(targets.values())

    assert released == len(targets)
    assert all(im.modality_pixels is None for im in sources)
    # ...and the originals are still recoverable for SEG export.
    ensure_pixels_loaded(sources[0])
    assert sources[0].modality_pixels is not None
    assert sources[0].pixels_loaded is True


def test_release_is_idempotent(small_series):
    prepared = prepare_series_volume(small_series)
    assert release_stacked_slice_pixels(prepared.images) > 0
    assert release_stacked_slice_pixels(prepared.images) == 0


def test_release_tolerates_images_without_buffers():
    blank = DicomImage(
        path=Path("none.dcm"), dataset=None, rows=2, cols=2, bits_allocated=16,
        bits_stored=16, pixel_representation=0, samples_per_pixel=1,
        photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=0.0, window_width=0.0, pixel_spacing=None,
    )
    assert release_stacked_slice_pixels([blank, None]) == 0


# ---------------------------------------------------- invalid PixelSpacing (B1)
@pytest.mark.parametrize(
    "spacing",
    [
        ["0", "0"],
        ["0.7", "0"],
        ["nan", "nan"],
        ["inf", "2.0"],
        None,
    ],
)
def test_loader_reports_invalid_spacing_as_unknown(tmp_path, spacing):
    path = _write_slice(tmp_path / "bad.dcm", instance=1, spacing=spacing)
    image = load_dicom(path)
    assert image.pixel_spacing is None


def test_loader_keeps_valid_spacing(tmp_path):
    path = _write_slice(tmp_path / "ok.dcm", instance=1, spacing=["0.7", "0.8"])
    image = load_dicom(path)
    assert image.pixel_spacing == (0.7, 0.8)


@pytest.mark.parametrize("spacing", [(float("nan"), float("nan")), (0.0, 0.0), (float("inf"), 2.0)])
def test_geometry_flags_invalid_spacing_without_tiny_clamp(spacing):
    ds = Dataset()
    ds.ImagePositionPatient = ["0", "0", "0"]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.Rows, ds.Columns = 4, 4
    image = DicomImage(
        path=Path("bad.dcm"), dataset=ds, rows=4, cols=4, bits_allocated=16,
        bits_stored=16, pixel_representation=0, samples_per_pixel=1,
        photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=0.0, window_width=0.0, pixel_spacing=spacing,
    )

    geometry = geometry_from_images([image])

    assert geometry.pixel_spacing_valid is False
    # The old code clamped to 1e-6, making a 200 px caliper read 0.0002 mm.
    assert geometry.spacing_row == 1.0
    assert geometry.spacing_col == 1.0
    assert any("PixelSpacing is invalid" in w for w in geometry.warnings)


def test_geometry_keeps_valid_spacing_flagged_usable():
    ds = Dataset()
    ds.ImagePositionPatient = ["0", "0", "0"]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.Rows, ds.Columns = 4, 4
    image = DicomImage(
        path=Path("ok.dcm"), dataset=ds, rows=4, cols=4, bits_allocated=16,
        bits_stored=16, pixel_representation=0, samples_per_pixel=1,
        photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=0.0, window_width=0.0, pixel_spacing=(0.7, 0.8),
    )
    geometry = geometry_from_images([image])
    assert geometry.pixel_spacing_valid is True
    assert (geometry.spacing_row, geometry.spacing_col) == (0.7, 0.8)
    assert not any("invalid" in w.lower() for w in geometry.warnings)


def test_measurement_uses_pixels_when_spacing_is_unknown():
    # Unknown spacing (None) must remove mm entirely rather than report 0 mm.
    assert _fmt_distance(200.0, None, None, 200.0, 0.0) == "200.0 px"
    # Sanity: known spacing still reports mm as primary.
    text = _fmt_distance(200.0, 0.7, 0.8, 200.0, 0.0)
    assert "mm" in text and "160.00 mm" in text
