"""Segmentation package.

Shared segmentation engine/data model used by 2D viewer, MPR, 3D workstation.
This package provides the spec-aligned structure; core implementation currently
lives in `medview.segmentation_model` and `medview.widgets.segmentation_dialog`.
"""
from ..segmentation_model import (
    SegmentationModel,
    SegmentDef,
    SegmentStats,
    export_surface_mesh_stl,
    export_surface_mesh_obj,
    export_surface_mesh_ply,
    export_surface_mesh_vtk,
    export_labelmap_nifti_like_npz,
)

__all__ = [
    "SegmentationModel",
    "SegmentDef",
    "SegmentStats",
    "export_surface_mesh_stl",
    "export_surface_mesh_obj",
    "export_surface_mesh_ply",
    "export_surface_mesh_vtk",
    "export_labelmap_nifti_like_npz",
]
