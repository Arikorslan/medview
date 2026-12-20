from pathlib import Path

import numpy as np
import pytest


def test_nrrd_magic_loader_accepts_mislabeled_extension(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    from medview.nrrd_series import is_nrrd_file, load_nrrd_series

    data = np.arange(3 * 5 * 6, dtype=np.int16).reshape(3, 5, 6) - 20
    image = sitk.GetImageFromArray(data)
    image.SetSpacing((0.7, 0.8, 2.5))
    image.SetOrigin((-15.0, 22.0, 40.0))
    image.SetDirection((1, 0, 0, 0, 0.98, -0.2, 0, 0.2, 0.98))
    true_path = tmp_path / "scan.nrrd"
    sitk.WriteImage(image, str(true_path))
    mislabeled = tmp_path / "scan.nrrd.png"
    mislabeled.write_bytes(true_path.read_bytes())

    assert is_nrrd_file(mislabeled)
    series = load_nrrd_series(mislabeled)
    assert len(series.images) == 3
    assert series.images[0].modality_pixels.shape == (5, 6)
    assert np.array_equal(series.images[2].modality_pixels, data[2])
    assert series.images[1].frame_meta["image_position_patient"] == pytest.approx(
        (-15.0, 21.5, 42.45), abs=1e-5
    )

    from medview.mpr.volume_geometry import geometry_from_images
    geometry = geometry_from_images(series.images)
    assert geometry.shape == data.shape
    assert geometry.spacing_row == pytest.approx(0.8, abs=3e-4)
    assert geometry.spacing_col == pytest.approx(0.7, abs=3e-4)
    assert geometry.spacing_slice == pytest.approx(2.5, abs=6e-4)
