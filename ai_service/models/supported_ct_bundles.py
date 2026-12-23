"""Model-specific official-workflow adapters for five single-volume CT bundles.

The runners are available in MedView's normal inference flow. Outputs remain
research-only/unvalidated and require independent review; adapter availability
is not a clinical-performance claim.
"""
from __future__ import annotations

SUPPORTED_CT_BUNDLES = {
    "multi_organ_segmentation": {"max_label": 7, "requires_cuda": True},
    "swin_unetr_btcv_segmentation": {"max_label": 13, "requires_cuda": False},
    "wholeBody_ct_segmentation": {"max_label": 104, "requires_cuda": False},
    "pancreas_ct_dints_segmentation": {"max_label": 2, "requires_cuda": True},
    "pediatric_abdominal_ct_segmentation": {"max_label": 3, "requires_cuda": False},
}
