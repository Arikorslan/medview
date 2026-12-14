"""NIfTI/labelmap export placeholder.

True NIfTI requires nibabel/SimpleITK. We export NPZ with geometry metadata.
"""
from ...segmentation_model import export_labelmap_nifti_like_npz
