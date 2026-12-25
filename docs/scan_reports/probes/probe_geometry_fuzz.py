"""Edge-case fuzz of MedView's geometry layer (clean error vs crash)."""
import os
import sys, pathlib, warnings
import numpy as np
from pydicom.dataset import Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from medview.dicom_loader import DicomImage
from medview.mpr.volume_geometry import geometry_from_images, slice_spacing_report


def img(ipp, iop=(1, 0, 0, 0, 1, 0), ps=(1.0, 1.0), rows=4, cols=4):
    ds = Dataset()
    if ipp is not None:
        ds.ImagePositionPatient = [str(v) for v in ipp]
    ds.ImageOrientationPatient = [str(v) for v in iop]
    ds.PixelSpacing = [str(v) for v in ps]
    ds.Rows, ds.Columns = rows, cols
    return DicomImage(
        path=pathlib.Path(f"{ipp}.dcm"), dataset=ds, rows=rows, cols=cols,
        bits_allocated=16, bits_stored=16, pixel_representation=0, samples_per_pixel=1,
        photometric="MONOCHROME2", slope=1.0, intercept=0.0,
        window_center=0.0, window_width=0.0, pixel_spacing=ps,
    )


cases = {
    "single slice": [img((0, 0, 0))],
    "two identical ipp": [img((0, 0, 0)), img((0, 0, 0))],
    "zero pixel spacing": [img((0, 0, 0), ps=(0, 0)), img((0, 0, 5), ps=(0, 0))],
    "nan spacing": [img((0, 0, 0), ps=(float("nan"), 1)), img((0, 0, 5), ps=(float("nan"), 1))],
    "1x1 matrix": [img((0, 0, 0), rows=1, cols=1), img((0, 0, 5), rows=1, cols=1)],
    "missing ipp": [img(None), img(None)],
    "irregular gaps": [img((0, 0, 0)), img((0, 0, 7.5)), img((0, 0, 10)), img((0, 0, 12.5))],
    "inf spacing": [img((0, 0, 0), ps=(float("inf"), 1)), img((0, 0, 5), ps=(float("inf"), 1))],
    "degenerate iop": [img((0, 0, 0), iop=(0, 0, 0, 0, 0, 0)), img((0, 0, 5), iop=(0, 0, 0, 0, 0, 0))],
    "huge ipp": [img((1e30, 0, 0)), img((1e30, 0, 5))],
}

for name, imgs in cases.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            g = geometry_from_images(imgs)
            rep = slice_spacing_report(imgs)
            sp = getattr(g, "spacing_slice", None)
            flag = ""
            if sp is not None and not np.isfinite(sp):
                flag = "  <-- NON-FINITE SPACING"
            if sp == 0:
                flag = "  <-- ZERO SPACING (div-by-zero downstream)"
            nw = [str(w.message)[:48] for w in caught]
            print(f"{name:20s} -> OK spacing_slice={sp!r:>10} uniform={rep.get('uniform')}"
                  f" warn={len(g.warnings)} npwarn={nw if nw else '-'}{flag}")
        except Exception as e:
            print(f"{name:20s} -> {type(e).__name__}: {str(e)[:70]}")
