"""Export colored, individually named GLB components from the 3D preview."""
from __future__ import annotations

from io import BytesIO
from typing import Iterable

from ..colored_glb import color_glb


def assemble_glb(components: Iterable[dict]) -> bytes:
    """Combine components into one GLB while preserving each as a named node.

    Each component mapping requires ``name``, ``payload`` and ``color`` and may
    include ``opacity``. Geometry remains in the source GLB's scene coordinates.
    """
    try:
        import trimesh
    except Exception as exc:  # pragma: no cover - depends on optional 3D extra
        raise RuntimeError("GLB export requires trimesh; install the optional 3D requirements.") from exc

    combined = trimesh.Scene()
    count = 0
    for component in components:
        name = str(component.get("name") or f"Component {count + 1}")
        payload = bytes(component["payload"])
        color = str(component.get("color") or "#d88770")
        opacity = max(0.0, min(1.0, float(component.get("opacity", 1.0))))
        colored_payload = color_glb(payload, color, opacity)
        loaded = trimesh.load(BytesIO(colored_payload), file_type="glb", force="scene", process=False)
        if isinstance(loaded, trimesh.Trimesh):
            loaded = trimesh.Scene(loaded)
        if not isinstance(loaded, trimesh.Scene) or not loaded.geometry:
            raise ValueError(f"Component {name!r} contains no exportable mesh geometry")
        for node_index, node_name in enumerate(loaded.graph.nodes_geometry):
            transform, geometry_name = loaded.graph.get(node_name)
            geometry = loaded.geometry[geometry_name].copy()
            safe_name = f"{name}__{node_index + 1}"
            # Include a stable, human-readable node name so parts can be selected
            # separately in Blender, 3D Slicer, and other GLB scene editors.
            combined.add_geometry(
                geometry,
                node_name=safe_name,
                geom_name=safe_name,
                transform=transform,
            )
            count += 1
    if not count:
        raise ValueError("No component geometry was available to export")
    result = combined.export(file_type="glb")
    if isinstance(result, str):
        result = result.encode("utf-8")
    return bytes(result)
