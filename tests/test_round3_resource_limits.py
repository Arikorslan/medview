"""Regression tests for round-#3 resource-limit fixes (S1, M3, M4, B2).

Covers:
  * S1 - declared image size is validated before the decoder allocates from it.
  * M3 - the decoded-slice cache is bounded by bytes as well as entry count.
  * M4 - archive temp dirs are cleaned up rather than leaking forever.
  * B2 - archive extraction failures are reported instead of silently ignored.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medview.dicom_loader import DicomImage, load_dicom, load_dicom_frames  # noqa: E402
from medview.main_window import MainWindow  # noqa: E402
from medview.series_model import (  # noqa: E402
    _ARCHIVE_TMP_PREFIX,
    cleanup_extracted_archives,
    collect_dicom_files,
    sweep_stale_archive_dirs,
)


# ------------------------------------------------------------------------- S1
def _write_dcm(path: Path, *, rows: int, cols: int, frames: int | None = None,
               payload: bytes | None = None, samples: int = 1) -> Path:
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
    ds.Rows, ds.Columns = rows, cols
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = samples
    ds.PhotometricInterpretation = "MONOCHROME2" if samples == 1 else "RGB"
    ds.PixelSpacing = [0.5, 0.5]
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    if frames is not None:
        ds.NumberOfFrames = frames
    ds.PixelData = payload if payload is not None else b"\x00" * 32
    ds.save_as(str(path), enforce_file_format=False)
    return path


def test_rejects_absurd_declared_matrix(tmp_path):
    """A 40000x40000 declaration used to reach the decoder (3.2 GB attempt)."""
    path = _write_dcm(tmp_path / "bomb.dcm", rows=40000, cols=40000)
    with pytest.raises(ValueError) as excinfo:
        load_dicom(path)
    message = str(excinfo.value)
    assert "Unusable image size" in message
    assert "exceeds the supported maximum" in message


def test_rejects_absurd_frame_count(tmp_path):
    """NumberOfFrames multiplies the blast radius, so it is capped too."""
    path = _write_dcm(tmp_path / "many.dcm", rows=512, cols=512, frames=60000)
    with pytest.raises(ValueError) as excinfo:
        load_dicom(path)
    assert "frame(s)" in str(excinfo.value)


def test_rejects_plausible_dims_in_implausibly_small_file(tmp_path):
    """Plausible dimensions must still agree with the file actually on disk."""
    path = _write_dcm(tmp_path / "liar.dcm", rows=4096, cols=4096, payload=b"\x00" * 16)
    with pytest.raises(ValueError) as excinfo:
        load_dicom(path)
    message = str(excinfo.value)
    assert "header declares" in message and "refusing to allocate" in message


def test_accepts_legitimate_single_frame(tmp_path):
    rows = cols = 64
    path = _write_dcm(
        tmp_path / "ok.dcm", rows=rows, cols=cols,
        payload=np.zeros((rows, cols), dtype=np.int16).tobytes(),
    )
    image = load_dicom(path)
    assert (image.rows, image.cols) == (rows, cols)


def test_accepts_legitimate_multiframe_volume(tmp_path):
    frames, rows, cols = 24, 64, 64
    path = _write_dcm(
        tmp_path / "pet.dcm", rows=rows, cols=cols, frames=frames,
        payload=np.zeros((frames, rows, cols), dtype=np.uint16).tobytes(),
    )
    images = load_dicom_frames(path, defer_pixels=True)
    assert len(images) == frames


# ------------------------------------------------------------------------- M3
class _CacheStub:
    """Minimal host for MainWindow._evict_pixel_cache (no QWidget needed)."""

    _cached_pixels_nbytes = staticmethod(MainWindow._cached_pixels_nbytes)

    def __init__(self, max_entries: int, max_bytes: int):
        self._pixel_cache = OrderedDict()
        self._pixel_cache_max = max_entries
        self._pixel_cache_max_bytes = max_bytes

    def _evict_pixel_cache(self):
        return MainWindow._evict_pixel_cache(self)


def _cached(name: str, nbytes: int) -> DicomImage:
    image = DicomImage(
        path=Path(name), dataset=None, rows=1, cols=1, bits_allocated=16,
        bits_stored=16, pixel_representation=0, samples_per_pixel=1,
        photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=0.0, window_width=0.0, pixel_spacing=None,
    )
    image.modality_pixels = np.zeros(max(1, nbytes // 4), dtype=np.float32)
    image.pixels_loaded = True
    return image


def test_cache_evicts_by_entry_count():
    stub = _CacheStub(max_entries=2, max_bytes=10**9)
    for i in range(5):
        stub._pixel_cache[f"k{i}"] = _cached(f"k{i}", 40)
    stub._evict_pixel_cache()
    assert len(stub._pixel_cache) == 2


def test_cache_evicts_by_bytes_not_just_count():
    """Large-matrix slices must be bounded by size even under the entry cap."""
    # 10 slices of 100 bytes; the count cap (128) never triggers, the byte cap must.
    stub = _CacheStub(max_entries=128, max_bytes=250)
    for i in range(10):
        stub._pixel_cache[f"k{i}"] = _cached(f"k{i}", 100)
    stub._evict_pixel_cache()
    total = sum(MainWindow._cached_pixels_nbytes(im) for im in stub._pixel_cache.values())
    assert total <= 250
    assert len(stub._pixel_cache) <= 2


def test_cache_never_evicts_the_newest_entry():
    stub = _CacheStub(max_entries=1, max_bytes=10**9)
    for i in range(4):
        stub._pixel_cache[f"k{i}"] = _cached(f"k{i}", 40)
    stub._evict_pixel_cache()
    assert list(stub._pixel_cache) == ["k3"]


def test_cache_keeps_one_entry_when_it_alone_exceeds_budget():
    stub = _CacheStub(max_entries=128, max_bytes=100)
    stub._pixel_cache["huge"] = _cached("huge", 1000)
    stub._evict_pixel_cache()
    assert list(stub._pixel_cache) == ["huge"]


def test_cache_eviction_releases_pixel_buffers():
    stub = _CacheStub(max_entries=1, max_bytes=10**9)
    first = _cached("a", 40)
    stub._pixel_cache["a"] = first
    stub._pixel_cache["b"] = _cached("b", 40)
    stub._evict_pixel_cache()
    assert first.modality_pixels is None
    assert first.pixels_loaded is False


# --------------------------------------------------------------------- M4/B2
@pytest.fixture()
def sample_zip(tmp_path) -> Path:
    path = tmp_path / "series.zip"
    inner = tmp_path / "inner"
    inner.mkdir()
    _write_dcm(inner / "s1.dcm", rows=8, cols=8)
    with zipfile.ZipFile(path, "w") as zf:
        zf.write(inner / "s1.dcm", arcname="s1.dcm")
    return path


def test_archive_dir_is_cleaned_up_not_leaked(sample_zip):
    before = set(Path(tempfile.gettempdir()).glob(f"{_ARCHIVE_TMP_PREFIX}*"))
    files = collect_dicom_files(sample_zip)
    assert files, "expected the archive contents to be extracted and found"
    leaked = set(Path(tempfile.gettempdir()).glob(f"{_ARCHIVE_TMP_PREFIX}*")) - before
    assert leaked, "expected a temp dir to exist while the images are in use"

    removed = cleanup_extracted_archives()
    assert removed >= 1
    assert not leaked & set(Path(tempfile.gettempdir()).glob(f"{_ARCHIVE_TMP_PREFIX}*"))


def test_cleanup_is_safe_when_called_twice(sample_zip):
    collect_dicom_files(sample_zip)
    cleanup_extracted_archives()
    assert cleanup_extracted_archives() == 0


def test_malicious_zip_is_reported_not_silently_empty(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../../escaped.dcm", b"x" * 16)
    errors: list[tuple[Path, str]] = []

    files = collect_dicom_files(bad, errors=errors)

    assert files == []
    assert len(errors) == 1
    assert "Unsafe ZIP entry" in errors[0][1]
    # The rejected archive left no temp dir behind.
    assert not list(Path(tempfile.gettempdir()).glob(f"{_ARCHIVE_TMP_PREFIX}*"))


def test_corrupt_zip_is_reported(tmp_path):
    bad = tmp_path / "corrupt.zip"
    bad.write_bytes(b"PK\x03\x04 not really a zip")
    errors: list[tuple[Path, str]] = []
    assert collect_dicom_files(bad, errors=errors) == []
    assert errors, "a corrupt archive must produce a reported reason"


def test_sweep_removes_only_stale_archive_dirs():
    root = Path(tempfile.gettempdir())
    fresh = Path(tempfile.mkdtemp(prefix=f"{_ARCHIVE_TMP_PREFIX}sweep_", dir=root))
    stale = Path(tempfile.mkdtemp(prefix=f"{_ARCHIVE_TMP_PREFIX}sweep_", dir=root))
    (stale / "old.dcm").write_bytes(b"x")
    old = time.time() - 48 * 3600
    os.utime(stale, (old, old))
    try:
        sweep_stale_archive_dirs(max_age_hours=24)
        assert not stale.exists(), "stale archive dir should be swept"
        assert fresh.exists(), "a recent dir must be left alone"
    finally:
        import shutil
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.rmtree(stale, ignore_errors=True)
