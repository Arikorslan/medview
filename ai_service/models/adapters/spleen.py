from __future__ import annotations

from .base import BundleAdapter


class SpleenCTAdapter(BundleAdapter):
    def __init__(self):
        super().__init__(
            model_id="spleen_ct_segmentation",
            bundle_id="spleen_ct_segmentation",
            display_name="Spleen CT Segmentation (MONAI Bundle)",
            default_parameters={},
            # Do not guess clinical taxonomy beyond what is commonly documented for this bundle.
            # The bundle metadata/config remains the source of truth.
            label_map={"1": "spleen"},
        )
