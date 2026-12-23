from io import BytesIO
import json
import struct
from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
from medview.segmentation.colored_glb import color_glb
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.mesh_reconstruction import MeshBuildOptions,build_organ_glb


def _json(payload):
    length=struct.unpack_from('<I',payload,12)[0]
    return json.loads(payload[20:20+length]),payload[20+length:]


def test_export_material_preserves_geometry_and_adds_color_alpha():
    original=trimesh.creation.box(extents=[11,7,5]);original.apply_translation([22,-18,32])
    payload=original.export(file_type='glb',include_normals=True)
    out=color_glb(payload,'#33aa77',0.6)
    a,abin=_json(payload);b,bbin=_json(out)
    assert abin==bbin
    material=b['materials'][b['meshes'][0]['primitives'][0]['material']]
    assert material['alphaMode']=='BLEND'
    assert material['pbrMetallicRoughness']['baseColorFactor']==pytest.approx([0.0331048,0.4019778,0.184475,0.6],abs=1e-6)
    mesh=trimesh.load(BytesIO(out),file_type='glb',force='mesh',process=False)
    np.testing.assert_allclose(mesh.bounds,original.bounds)
    with pytest.raises(ValueError):color_glb(payload,'bad',1)
    with pytest.raises(ValueError):color_glb(payload,'#112233',float('nan'))


def test_detail_guard_uses_conservative_default_and_keeps_mask(tmp_path):
    mask=np.zeros((38,38,38),np.uint8);mask[6:29,7:30,8:31]=1;mask[33,33,33]=1
    original=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(-21,4,19),np.eye(3))
    options=MeshBuildOptions(smoothing_iterations=22,detail_protection=True,target_face_count=None,preserve_volume=False)
    asset=build_organ_glb(mask,grid,organ_id='a',options=options,cache_dir=tmp_path)
    assert asset.metadata['requested_smoothing_sigma_mm']==pytest.approx(.5*22/30)
    assert asset.metadata['detail_guard_component_count_checked']
    assert abs(asset.metadata['smoothing_volume_change_percent'])<=1.00001
    assert np.array_equal(original,mask)


def test_detail_guard_falls_back_when_small_structure_would_disappear(tmp_path):
    # An isolated voxel is erased by Gaussian sigma 0.5 on a 0.5mm grid.
    mask=np.zeros((35,35,35),np.uint8);mask[4:27,4:27,4:27]=1;mask[31,31,31]=1
    grid=PatientGrid(mask.shape,(.5,.5,.5),(0,0,0),np.eye(3))
    opts=MeshBuildOptions(smoothing_iterations=30,detail_protection=True,target_face_count=None,preserve_volume=False)
    asset=build_organ_glb(mask,grid,organ_id='a',options=opts,cache_dir=tmp_path)
    assert asset.metadata['smoothing_sigma_mm'] < asset.metadata['requested_smoothing_sigma_mm']
    assert asset.metadata['detail_guard_component_count_checked']
    assert abs(asset.metadata['smoothing_volume_change_percent']) <= 1.00001
    assert any('detail guard' in x.lower() for x in asset.metadata['warnings'])


def test_boundary_warning_remains_visible_with_detail_guard(tmp_path):
    mask=np.zeros((20,20,20),np.uint8);mask[8:,4:15,4:15]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    opts=MeshBuildOptions(smoothing_iterations=22,detail_protection=True,target_face_count=None,preserve_volume=False)
    asset=build_organ_glb(mask,grid,organ_id='a',options=opts,cache_dir=tmp_path)
    assert 'z-max' in asset.metadata['source_mask_boundary_faces']
    assert any('artificial caps' in x for x in asset.metadata['warnings'])


