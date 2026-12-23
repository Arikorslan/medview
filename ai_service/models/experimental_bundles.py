"""Opt-in adapters for the five single-volume MONAI CT bundles.

These adapters execute each bundle's own initialize/run workflow in an isolated
MONAI CLI process. They remain explicitly experimental until hardware/model
acceptance tests are completed on the deployment machine.
"""
from __future__ import annotations

import os
from threading import Lock

EXPERIMENTAL_CT_BUNDLES = {
    "multi_organ_segmentation": {"max_label": 7, "requires_cuda": True},
    "swin_unetr_btcv_segmentation": {"max_label": 13, "requires_cuda": False},
    "wholeBody_ct_segmentation": {"max_label": 104, "requires_cuda": False},
    "pancreas_ct_dints_segmentation": {"max_label": 2, "requires_cuda": True},
    "pediatric_abdominal_ct_segmentation": {"max_label": 3, "requires_cuda": False},
}


_runtime_lock = Lock()
_runtime_enabled = False


def set_experimental_bundle_testing_enabled(enabled: bool) -> bool:
    """Set the service-process opt-in, controlled by the local UI."""
    global _runtime_enabled
    with _runtime_lock:
        _runtime_enabled = bool(enabled)
        return _runtime_enabled


def experimental_bundle_testing_enabled() -> bool:
    """Allow explicit temporary testing via local UI or process environment."""
    env_enabled = os.environ.get("MEDVIEW_AI_ALLOW_UNVERIFIED_BUNDLE_INFERENCE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    with _runtime_lock:
        return env_enabled or _runtime_enabled


def is_experimental_bundle(model_id: str) -> bool:
    return model_id in EXPERIMENTAL_CT_BUNDLES
