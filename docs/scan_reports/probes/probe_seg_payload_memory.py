"""Compare peak memory of the OLD vs NEW DICOM SEG payload construction.

Run each variant in a fresh subprocess so ru_maxrss is attributable.
Usage: python probe_seg_payload_memory.py {old,new} [n_labels]
"""
import sys, resource
import numpy as np


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    variant = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    z, y, x = 150, 256, 256
    labels = np.zeros((z, y, x), dtype=np.uint16)
    labels[20:100, 40:200, 40:200] = 5
    labels[10:40, 10:90, 10:90] = 2
    present = list(range(1, n + 1))

    base = peak_mb()
    if variant == "old":
        mask_4d = np.zeros((len(present), z, y, x), dtype=np.uint8)
        for idx, lv in enumerate(present):
            mask_4d[idx] = (labels == lv).astype(np.uint8)
        pixel_payload = np.moveaxis(mask_4d, 0, -1).astype(np.uint8)
        live = mask_4d.nbytes + pixel_payload.nbytes
    else:
        pixel_payload = np.zeros((z, y, x, len(present)), dtype=np.uint8)
        for idx, lv in enumerate(present):
            pixel_payload[..., idx] = labels == lv
        live = pixel_payload.nbytes

    print(f"variant={variant:3s} labels={n} volume={z}x{y}x{x} "
          f"payload={pixel_payload.nbytes/1e6:.0f} MB "
          f"live_at_peak={live/1e6:.0f} MB "
          f"process_peak={peak_mb()-base:.0f} MB")


if __name__ == "__main__":
    main()
