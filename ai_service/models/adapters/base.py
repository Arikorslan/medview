"""Bundle/model adapter interface.

Adapters provide bundle-specific defaults (label maps, parameter hints, validation).
They do NOT invent clinical labels; labels should come from bundle metadata when available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BundleAdapter:
    model_id: str
    bundle_id: str
    display_name: str = ""
    default_parameters: dict[str, Any] = field(default_factory=dict)
    label_map: dict[str, str] = field(default_factory=dict)

    def prepare_parameters(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        out = dict(self.default_parameters)
        if params:
            out.update(params)
        return out

    def validate_geometry(self, geometry: dict[str, Any]) -> None:
        # Basic validation; bundle-specific adapters may extend.
        shape = geometry.get("shape_zyx")
        if not shape or len(shape) != 3:
            raise ValueError("Geometry manifest must include shape_zyx [z,y,x]")
        if any(int(v) <= 0 for v in shape):
            raise ValueError(f"Invalid geometry shape_zyx: {shape}")

    def postprocess_result_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        # Attach known label map if bundle didn't provide one.
        if self.label_map and not meta.get("labels"):
            meta["labels"] = dict(self.label_map)
        return meta
