"""Batch multi-label import keeps one immutable shared source array."""
from types import SimpleNamespace
import numpy as np

from medview.widgets.threejs_view import ThreeJSViewWidget
from medview.segmentation.threejs_mesh_service import MeshBuildOptions


def test_add_organ_labelmap_queues_every_defined_segment_without_n_copies():
    labels=np.zeros((3,4,5),dtype=np.uint8)
    labels[0,1,1]=1;labels[2,2,3]=2
    original=labels.copy();grid=SimpleNamespace(shape_zyx=labels.shape)
    calls=[]
    host=SimpleNamespace(
        _organ_items={},_organ_versions={},_pending_organs={},_mesh_options=MeshBuildOptions(),
        _active_organ_id=None,_mesh_task=None,
        _discard_pending_transfer=lambda key:None,
        _send_to_page=lambda *args:None,
        _start_next_mesh=lambda:calls.append('start'),
        _color_hex=ThreeJSViewWidget._color_hex,
        _opacity_value=ThreeJSViewWidget._opacity_value,
        statusMessage=SimpleNamespace(emit=lambda *args:None),
    )
    segments=[
        {"label_value":1,"organ_id":"segment-1","name":"Liver","color":"#aa5544"},
        {"label_value":2,"organ_id":"segment-2","name":"Kidney","color":"#4488cc"},
    ]
    ThreeJSViewWidget.add_organ_labelmap(host,labels,grid,segments,input_metadata={"source":"test"})
    assert set(host._organ_items)=={"segment-1","segment-2"}
    a=host._organ_items["segment-1"];b=host._organ_items["segment-2"]
    assert a["kind"]==b["kind"]=="labelmap"
    assert a["mask_zyx"] is b["mask_zyx"]
    assert not a["mask_zyx"].flags.writeable
    assert (a["label_value"],b["label_value"])==(1,2)
    assert a["name"]=="Liver" and b["name"]=="Kidney"
    assert np.array_equal(labels,original)
    assert calls==["start"]
