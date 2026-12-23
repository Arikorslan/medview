"""SDF extraction and physical-space quality reports; not clinical acceptance."""
from io import BytesIO
import numpy as np
import pytest
import trimesh
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.engine3d.sdf_surface import SDFProfile, PROFILES, reconstruct_sdf_surface


def test_adaptive_smoothing_scales_with_physical_mask_size_without_mutation():
    from medview.segmentation.engine3d.sdf_surface import adaptive_smoothing_sigma_mm
    small=np.zeros((30,30,30),np.uint8);small[12:18,12:18,12:18]=1
    large=np.zeros_like(small);large[5:25,5:25,5:25]=1
    grid=PatientGrid(small.shape,(.8,.8,.8),(0,0,0),np.eye(3))
    before=small.copy()
    sigma_small=adaptive_smoothing_sigma_mm(small,grid)
    sigma_large=adaptive_smoothing_sigma_mm(large,grid)
    assert .4<=sigma_small<sigma_large<=1.0
    np.testing.assert_array_equal(small,before)


def test_anisotropic_rotated_sphere_extracts_and_retains_patient_position():
    shape=(25,45,45);z,y,x=np.ogrid[:25,:45,:45]
    mask=(((x-22)*.7)**2+((y-22)*.7)**2+((z-12)*2.1)**2<=8**2).astype('uint8')
    before=mask.copy();angle=.4
    d=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    grid=PatientGrid(shape,(.7,.7,2.1),(-99,42,18),d)
    result=reconstruct_sdf_surface(mask,grid,profile=PROFILES['high_quality'])
    report=result.report
    assert report['target_spacing_xyz_mm']==pytest.approx([.7]*3)
    assert report['field_resampling_method']=='native physical EDT sampled trilinearly onto isotropic grid'
    assert result.surface.is_watertight and result.surface.is_winding_consistent
    np.testing.assert_allclose(result.surface.bounds.mean(axis=0),grid.point_lps((22,22,12)),atol=.8)
    assert report['voxel_center_dice']>.9
    assert 0<report['symmetric_nearest_vertex_p95_mm']<3
    assert np.isfinite(result.surface.vertex_normals).all()
    np.testing.assert_array_equal(mask,before)
    assert not report['source_boundary_faces']


def test_sheared_reference_uses_full_affine_and_orthogonal_target():
    shape=(22,24,26);mask=np.zeros(shape,dtype=np.uint8);mask[6:16,6:18,7:19]=1
    basis=np.array([[-.8,.18,.05],[.1,1.1,.23],[0,0,1.7]])
    spacing=np.linalg.norm(basis,axis=0);grid=PatientGrid(shape,tuple(spacing),(47,-50,18),basis/spacing)
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('raw-sdf',0),target_spacing_mm=.6)
    np.testing.assert_allclose(out.reference.bounds.mean(axis=0),grid.point_lps((12.5,11.5,10.5)),atol=1e-5)
    np.testing.assert_allclose(out.surface.bounds.mean(axis=0),grid.point_lps((12.5,11.5,10.5)),atol=.8)
    target=np.array(out.report['target_basis_xyz_mm']);np.testing.assert_allclose(target.T@target,np.eye(3)*.36,atol=1e-10)
    assert out.report['voxel_center_dice']>.90


def test_thin_components_are_reported_and_source_boundary_is_flagged():
    mask=np.zeros((30,30,30),np.uint8);mask[0:18,3:18,3:18]=1;mask[23:27,23,23]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('delicate',0),target_spacing_mm=1)
    assert 'z-min' in out.report['source_boundary_faces']
    assert out.report['source_components_6_connected']==2
    assert out.report['reconstructed_components_6_connected']==2
    assert any('artificial caps' in w for w in out.report['warnings'])
    assert out.report['voxel_center_dice']==pytest.approx(1.0)


def test_smoothing_component_loss_produces_warning():
    mask=np.zeros((30,30,30),np.uint8);mask[5:20,5:20,5:20]=1;mask[24,24,24]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('strong-test',1),target_spacing_mm=1)
    assert out.report['source_components_6_connected']==2
    assert out.report['reconstructed_components_6_connected']==1
    assert any('topology' in w.lower() for w in out.report['warnings'])


def test_glb_roundtrip_and_cooperative_cancellation():
    mask=np.zeros((20,20,20),np.uint8);mask[5:15,5:15,5:15]=1
    grid=PatientGrid(mask.shape,(.7,1.2,1.5),(-10,20,30),np.eye(3))
    stages=[]
    out=reconstruct_sdf_surface(mask,grid,progress=lambda n,total,msg:stages.append(n))
    reloaded=trimesh.load(BytesIO(out.surface.export(file_type='glb',include_normals=True)),file_type='glb',force='mesh')
    np.testing.assert_allclose(reloaded.bounds,out.surface.bounds,atol=1e-5)
    assert sorted(set(stages))==list(range(7)) and stages==sorted(stages)
    with pytest.raises(InterruptedError,match='cancelled'):
        reconstruct_sdf_surface(mask,grid,cancelled=lambda:True)


def test_resource_limit_and_invalid_input_are_reported():
    mask=np.zeros((20,20,20),np.uint8);mask[5:15,5:15,5:15]=1
    grid=PatientGrid(mask.shape,(1,1,2),(0,0,0),np.eye(3))
    with pytest.raises(ValueError,match='limit'):
        reconstruct_sdf_surface(mask,grid,target_spacing_mm=.1,max_voxels=1000)
    with pytest.raises(ValueError,match='memory'):
        reconstruct_sdf_surface(mask,grid,max_working_bytes=100)


def test_named_pair_export_manifest_transform_and_material(tmp_path):
    import json,struct
    from medview.segmentation.engine3d.sdf_export import export_sdf_pair
    from medview.segmentation.mesh_reconstruction import LPS_TO_GLTF_Y_UP
    mask=np.zeros((20,20,20),np.uint8);mask[5:15,5:15,5:15]=1
    grid=PatientGrid(mask.shape,(1,1,1),(23,-31,41),np.eye(3))
    result=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('test',0))
    path=export_sdf_pair(result,tmp_path,name='Liver',provenance={'label_id':5})
    manifest=json.loads(path.read_text());assert manifest['source']['label_id']==5
    assert manifest['validation_status']=='experimental; not clinically validated'
    for key in ('reference','refined'):
        payload=(tmp_path/manifest['files'][key]).read_bytes()
        size=struct.unpack_from('<I',payload,12)[0]; header=json.loads(payload[20:20+size])
        assert any(n.get('name','').startswith('Liver ') for n in header['nodes'])
        assert header.get('materials') and 'NORMAL' in header['meshes'][0]['primitives'][0]['attributes']
        reloaded=trimesh.load(BytesIO(payload),file_type='glb',force='mesh',process=False)
        source=result.reference if key=='reference' else result.surface
        np.testing.assert_allclose(np.asarray(reloaded.vertices)@LPS_TO_GLTF_Y_UP,np.asarray(source.vertices),atol=1e-5)


def test_profiles_show_measurable_effect_on_anisotropic_sphere():
    z,y,x=np.ogrid[:25,:45,:45]
    mask=(((x-22)*.7)**2+((y-22)*.7)**2+((z-12)*2.1)**2<=8**2).astype('uint8')
    grid=PatientGrid(mask.shape,(.7,.7,2.1),(0,0,0),np.eye(3))
    preview=reconstruct_sdf_surface(mask,grid,profile=PROFILES['preview'])
    ultra=reconstruct_sdf_surface(mask,grid,profile=PROFILES['ultra_quality'])
    assert ultra.report['refined']['area_mm2']<preview.report['refined']['area_mm2']
    assert ultra.report['voxel_center_dice']>.9 and preview.report['voxel_center_dice']>.9
    assert ultra.report['sigma_mm']>preview.report['sigma_mm']


def test_auto_spacing_grows_under_resource_limit_with_warning():
    mask=np.zeros((30,30,30),np.uint8);mask[5:25,5:25,5:25]=1
    grid=PatientGrid(mask.shape,(.5,.5,1),(0,0,0),np.eye(3))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('limited',.2),max_working_bytes=600_000,max_voxels=100_000)
    assert out.report['target_spacing_xyz_mm'][0]>.5
    assert out.report['estimated_sdf_peak_bytes']<=600_000
    assert any('resource limit' in w for w in out.report['warnings'])


def test_strong_smoothing_reports_volume_and_feature_risk():
    mask=np.zeros((30,30,30),np.uint8);mask[5:20,5:20,5:20]=1;mask[24,24,24]=1
    original=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('strong-test',2),target_spacing_mm=1)
    assert any('Strong SDF smoothing' in warning for warning in out.report['warnings'])
    assert any('topology' in warning.lower() for warning in out.report['warnings'])
    assert np.isfinite(out.report['refined_vs_source_volume_change_percent'])
    np.testing.assert_array_equal(mask,original)


def test_reflected_affine_keeps_winding_normals_for_separate_components():
    mask=np.zeros((24,26,28),np.uint8);mask[3:9,4:11,5:12]=1;mask[14:20,16:23,17:24]=1
    grid=PatientGrid(mask.shape,(.8,1.1,1.4),(42,-23,11),np.diag([-1.,1,1]))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('reference-test',0),target_spacing_mm=.7)
    for mesh in (out.reference,out.surface):
        assert mesh.is_watertight and mesh.is_winding_consistent
        assert np.all(np.isfinite(mesh.vertex_normals))
        assert np.all(mesh.area_faces>0)
        assert all(piece.volume>0 for piece in mesh.split())
        faces=np.sort(mesh.faces,axis=1)
        assert len(np.unique(faces,axis=0))==len(faces)


def test_component_qa_skip_is_explicit_with_small_memory_budget():
    mask=np.zeros((60,60,60),np.uint8);mask[5:55,5:55,5:55]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    out=reconstruct_sdf_surface(mask,grid,profile=SDFProfile('budget',0),max_working_bytes=300_000)
    assert out.report['component_qa_available'] is False
    assert out.report['source_components_6_connected'] is None
    assert out.report['reconstructed_components_6_connected'] is None
    assert any('component counting was skipped' in w for w in out.report['warnings'])


def test_reference_safety_guards_fail_before_surface_extraction(monkeypatch):
    from medview.segmentation.engine3d import sdf_surface
    mask=np.zeros((24,24,24),np.uint8);mask[2:22,2:22,2:22]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    monkeypatch.setattr(sdf_surface,'_reference',lambda *_:pytest.fail('reference extraction should not run'))
    with pytest.raises(ValueError,match='voxel safety limit'):
        sdf_surface.reconstruct_sdf_surface(mask,grid,max_reference_voxels=100)
    with pytest.raises(ValueError,match='transition safety limit'):
        sdf_surface.reconstruct_sdf_surface(mask,grid,max_reference_transitions=20)


def test_chunked_field_sampling_matches_single_full_volume_resampling():
    from scipy import ndimage
    from medview.segmentation.engine3d.sdf_surface import _sample_reference_grid
    from medview.segmentation.engine3d.signed_distance import build_signed_distance_field
    mask=np.zeros((17,29,31),np.uint8);mask[4:13,8:21,7:25]=1
    grid=PatientGrid(mask.shape,(.9,1.2,1.8),(7,-11,31),np.eye(3))
    field=build_signed_distance_field(mask,grid,sigma_mm=.5)
    direction=np.array([[0,-1,0],[1,0,0],[0,0,1]],float)
    target=PatientGrid((9,400,400),(.7,.8,1.1),(10,-8,34),direction)
    actual=_sample_reference_grid(field,target,target.shape_zyx)
    reverse=np.eye(3)[::-1]; matrix=reverse@np.linalg.solve(field.grid.basis_xyz,target.basis_xyz)@reverse
    shift=reverse@np.linalg.solve(field.grid.basis_xyz,np.asarray(target.origin_xyz)-np.asarray(field.grid.origin_xyz))
    expected=ndimage.affine_transform(field.values_zyx,matrix,offset=shift,output_shape=target.shape_zyx,order=1,mode='constant',cval=1,prefilter=False)<=0
    np.testing.assert_array_equal(actual,expected)


def test_viewer_adapter_rejects_detected_small_component_loss():
    from medview.segmentation.engine3d.sdf_mesh_builder import build_sdf_mesh_assets
    mask=np.zeros((30,30,30),np.uint8);mask[5:20,5:20,5:20]=1;mask[24,24,24]=1
    before=mask.copy();grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    with pytest.raises(ValueError,match='topology or component change'):
        build_sdf_mesh_assets(mask,grid,organ_id='a',name='Organ',profile_name='high_quality',sigma_mm=2)
    np.testing.assert_array_equal(mask,before)


def test_reference_reuse_requires_matching_source_and_geometry():
    from medview.segmentation.engine3d.sdf_mesh_builder import build_sdf_mesh_assets
    mask=np.zeros((18,18,18),np.uint8);mask[5:13,5:13,5:13]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    kw=dict(organ_id='a',name='Organ',profile_name='preview',sigma_mm=0)
    first,raw=build_sdf_mesh_assets(mask,grid,**kw)
    assert not any('reduced from' in warning for warning in first.metadata['sdf_qa']['warnings'])
    second,_=build_sdf_mesh_assets(mask,grid,reference_glb=raw,reference_fingerprint=first.metadata['source_fingerprint'],**kw)
    assert second.metadata['sdf_qa']['reference_reused_from_glb']
    mask[5,5,5]=0
    third,_=build_sdf_mesh_assets(mask,grid,reference_glb=raw,reference_fingerprint=first.metadata['source_fingerprint'],**kw)
    assert third.metadata['source_fingerprint']!=first.metadata['source_fingerprint']
    assert not third.metadata['sdf_qa']['reference_reused_from_glb']
    moved=PatientGrid(mask.shape,(1,1,1),(12,0,0),np.eye(3))
    fourth,_=build_sdf_mesh_assets(mask,moved,reference_glb=raw,reference_fingerprint=third.metadata['source_fingerprint'],**kw)
    assert not fourth.metadata['sdf_qa']['reference_reused_from_glb']
