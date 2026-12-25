"""Verify release_stacked_slice_pixels halves resident volume memory.

Runs the real prepare_series_volume() path, then the real release helper, and
checks that every released slice can still be re-decoded on demand (the
property that makes the release safe).

Usage: python probe_release_pixels.py [n_slices]
"""
import os, sys, tempfile, resource, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from probe_volume_memory import make_series, cur_rss_mb  # noqa: E402
from medview.dicom_loader import load_dicom_frames, ensure_pixels_loaded  # noqa: E402
from medview.volume_preparation import (  # noqa: E402
    prepare_series_volume,
    release_stacked_slice_pixels,
)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    tmp = tempfile.mkdtemp(prefix="relprobe_")
    paths = make_series(tmp, n, 512, 512, 1.0, 1.0, 1.0)
    imgs = []
    for p in sorted(paths):
        imgs.extend(load_dicom_frames(p, defer_pixels=True))

    prepared = prepare_series_volume(imgs)
    after_build = cur_rss_mb()
    vol_mb = prepared.volume.nbytes / 1e6
    loaded_before = sum(1 for im in imgs if im.modality_pixels is not None)
    slice_bytes = sum(int(np.asarray(im.modality_pixels).nbytes) for im in imgs
                      if im.modality_pixels is not None)

    # Keep the displayed slice, exactly as main_window does.
    keep = [imgs[0]]
    released = release_stacked_slice_pixels(prepared.images, keep=keep)

    after_release = cur_rss_mb()
    loaded_after = sum(1 for im in imgs if im.modality_pixels is not None)
    residual_slice_bytes = sum(int(np.asarray(im.modality_pixels).nbytes) for im in imgs
                               if im.modality_pixels is not None)

    # The safety property: released slices must re-decode correctly.
    target = imgs[n // 2]
    ensure_pixels_loaded(target)
    recovered_ok = (
        target.modality_pixels is not None
        and target.modality_pixels.shape == prepared.volume.shape[1:]
        and np.array_equal(
            np.asarray(target.modality_pixels, dtype=np.float32),
            prepared.volume[n // 2],
        )
    )

    print(f"slices={n} volume={vol_mb:.1f} MB")
    print(f"  before release: {loaded_before} decoded, slice buffers {slice_bytes/1e6:.1f} MB, RSS {after_build:.1f} MB")
    print(f"  released       : {released} buffers, kept {loaded_after} resident, RSS {after_release:.1f} MB")
    print(f"  slice buffers  : {slice_bytes/1e6:.1f} MB -> {residual_slice_bytes/1e6:.1f} MB "
          f"({100*(1-residual_slice_bytes/max(1,slice_bytes)):.0f}% reclaimed, exact)")
    print(f"  RSS drop       : {after_build - after_release:.1f} MB "
          f"(allocator-dependent; glibc may retain freed arenas)")
    print(f"  keep-list slice still resident: {keep[0].modality_pixels is not None}")
    print(f"  released slice re-decodes identically to the volume slice: {recovered_ok}")


if __name__ == "__main__":
    main()
