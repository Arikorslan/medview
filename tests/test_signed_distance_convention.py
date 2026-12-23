"""Signed distance fields use negative-inside, positive-outside physical units."""
import numpy as np

from medview.segmentation.engine3d.signed_distance import build_signed_distance_field
from medview.segmentation.organ_reconstruction import PatientGrid


def test_sdf_sign_is_negative_inside_and_positive_outside():
    mask = np.zeros((11, 13, 15), dtype=np.uint8)
    mask[3:8, 4:9, 5:10] = 1
    grid = PatientGrid(mask.shape, (0.8, 1.1, 2.0), (-12.0, 8.0, 30.0), np.eye(3))
    result = build_signed_distance_field(mask, grid, sigma_mm=0.0)
    pad_z, pad_y, pad_x = result.padding_zyx
    assert result.values_zyx[pad_z + 5, pad_y + 6, pad_x + 7] < 0
    assert result.values_zyx[pad_z + 0, pad_y + 0, pad_x + 0] > 0
    assert result.values_zyx.min() < 0 < result.values_zyx.max()
