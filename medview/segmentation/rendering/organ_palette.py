"""Anatomy-inspired colours and translucency for 3D segment surfaces.

These are display defaults only. They do not change labels or infer anatomy;
explicit unknown/custom segment colours remain intact.
"""
from __future__ import annotations

import re

# Anatomical names normalized from TotalSegmentator and common user labels.
_NAMED = (
    (("liver",), "#965443", 0.86),
    (("spleen",), "#8d4650", 0.86),
    (("kidney", "renal"), "#a75d56", 0.87),
    (("pancreas",), "#c18d68", 0.84),
    (("gallbladder", "gall_bladder"), "#899465", 0.82),
    (("stomach",), "#b97870", 0.82),
    (("duodenum", "small_bowel", "small_intestine", "jejunum", "ileum"), "#c28e7b", 0.78),
    (("colon", "large_bowel", "large_intestine", "rectum"), "#a96f75", 0.78),
    (("heart", "myocardium"), "#a64f56", 0.84),
    (("lung",), "#9aa8ad", 0.72),
    (("aorta",), "#a3423f", 0.74),
    (("portal_vein",), "#72547f", 0.72),
    (("vena_cava", "cava", "hepatic_vein", "splenic_vein", "renal_vein", "pulmonary_vein", "vein", "venous"), "#526d98", 0.74),
    (("pulmonary_artery", "artery", "arterial"), "#bb4e50", 0.74),
    (("vessel", "vascular"), "#7c7188", 0.72),
    (("adrenal",), "#b87958", 0.82),
)
_BONE_TOKENS = {"bone", "bones", "rib", "ribs", "vertebra", "vertebrae", "sternum", "skull", "clavicle", "scapula", "femur", "tibia", "fibula", "pelvis", "sacrum", "coccyx", "ilium", "ischium", "pubis", "patella", "humerus", "radius", "ulna", "teeth", "tooth"}


def organ_display_style(name: str, fallback: str = "#d88770") -> tuple[str, float]:
    """Return (hex colour, opacity) for familiar anatomy; preserve unknown colour."""
    text = re.sub(r"[^a-z0-9]+", "_", str(name or "").casefold()).strip("_")
    tokens = set(text.split("_"))
    # Bone labels first: e.g. "rib_left" and "vertebrae_L1".
    if tokens & _BONE_TOKENS:
        return "#aaa79f", 0.98
    for aliases, color, opacity in _NAMED:
        if any(alias in text for alias in aliases):
            return color, opacity
    return fallback, 0.86
