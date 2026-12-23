"""Coordinate conversion helpers shared by the GLB pipeline and Three.js UI."""
from __future__ import annotations

import numpy as np
from ..mesh_reconstruction import LPS_TO_GLTF_Y_UP, GLTF_Y_UP_TO_LPS


def lps_to_three_scene(point_lps):
    """Convert physical LPS millimetres to glTF's Y-up scene frame."""
    point = np.asarray(point_lps, dtype=np.float64)
    if point.shape[-1] != 3:
        raise ValueError("Expected LPS points with a final dimension of three")
    return point @ LPS_TO_GLTF_Y_UP.T


def three_scene_to_lps(point_scene):
    """Convert Three.js Y-up coordinates back to patient LPS millimetres."""
    point = np.asarray(point_scene, dtype=np.float64)
    if point.shape[-1] != 3:
        raise ValueError("Expected Three.js points with a final dimension of three")
    return point @ GLTF_Y_UP_TO_LPS.T
