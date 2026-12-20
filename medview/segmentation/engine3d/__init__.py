"""Renderer-independent experimental segmentation ingestion for 3DSRE.

Derived visualization meshes are not clinically validated medical devices.
"""
from .registry import SegmentationRecord, SegmentationRegistry

__all__ = ["SegmentationRecord", "SegmentationRegistry"]
