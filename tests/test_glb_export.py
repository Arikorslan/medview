from io import BytesIO

import trimesh

from medview.segmentation.rendering.glb_export import assemble_glb


def _box_glb(extents):
    return trimesh.Scene(trimesh.creation.box(extents=extents)).export(file_type="glb")


def test_assemble_glb_keeps_components_separable_named_and_materialized():
    payload = assemble_glb([
        {"name": "liver", "payload": _box_glb((2, 3, 4)), "color": "#965443", "opacity": 0.7},
        {"name": "portal vein", "payload": _box_glb((1, 1, 5)), "color": "#72547f", "opacity": 0.6},
    ])
    scene = trimesh.load(BytesIO(payload), file_type="glb", force="scene", process=False)
    names = [str(name) for name in scene.graph.nodes_geometry]
    assert len(names) == 2
    assert any("liver" in name for name in names)
    assert any("portal vein" in name for name in names)
    assert len(scene.geometry) == 2
    assert all(getattr(geometry.visual, "material", None) is not None for geometry in scene.geometry.values())
