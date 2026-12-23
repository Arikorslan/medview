"""Lightweight label-name categorization for the Three.js organ controls."""
from __future__ import annotations

import re

_BONE_TERMS = (
    "bone", "vertebra", "vertebrae", "rib", "sternum", "skull", "clavicle",
    "scapula", "humerus", "femur", "patella", "tibia", "fibula", "radius",
    "ulna", "sacrum", "coccyx", "pelvis", "hip", "acetabulum", "acetabular",
    "ilium", "iliac", "ischium", "pubis", "pubic", "mandible", "teeth", "tooth",
)
_VESSEL_TERMS = (
    "vessel", "artery", "arteries", "vein", "veins", "aorta", "vena", "cava",
    "vascular", "portal_vein", "pulmonary_artery", "carotid", "iliac_artery",
    "splenic_vein", "hepatic_vein",
)


def classify_segment_group(name: str) -> str:
    """Map common TotalSegmentator labels to the requested display groups."""
    text = re.sub(r"[^a-z0-9]+", "_", str(name or "").casefold()).strip("_")
    tokens = set(text.split("_"))
    # Check vascular labels first: e.g. "iliac artery" contains a bone-region
    # adjective but must remain in Vessels.
    if any(term in tokens for term in _VESSEL_TERMS):
        return "Vessels"
    if any(term in tokens for term in _BONE_TERMS):
        return "Bones"
    return "Soft tissue"
