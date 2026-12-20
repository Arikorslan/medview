from io import BytesIO
import json,struct
import numpy as np
import pytest
import trimesh
from medview.segmentation.organ_reconstruction import PatientGrid
from medview.segmentation.threejs_mesh_service import LPS_TO_GLTF_Y_UP
from medview.segmentation.image_surface_texture import sample_surface_intensity,texture_glb
from medview.segmentation.colored_glb import color_glb


def test_trilinear_full_affine_sampling_and_no_extrapolation():
    z,y,x=np.indices((9,10,11));volume=(2*x+3*y+7*z).astype(np.float32)
    basis=np.array([[0.,-1.1,.12],[.8,0.,.15],[0.,0.,1.7]])
    spacing=np.linalg.norm(basis,axis=0)
    grid=PatientGrid(volume.shape,tuple(spacing),(-22,43,7),basis/spacing)
    xyz=np.array([[2.5,3.25,4.5],[8.,2.,1.],[-.1,2,1],[30,0,0]])
    lps=np.asarray(grid.origin_xyz)+xyz@basis.T
    scene=lps@LPS_TO_GLTF_Y_UP.T
    rgb,report=sample_surface_intensity(scene,volume,grid,center=50,width=101)
    expected=2*xyz[:2,0]+3*xyz[:2,1]+7*xyz[:2,2]
    # DICOM LINEAR: center=50, width=101 -> low=-.5, high=99.5.
    expected_norm=np.rint(np.clip((expected+.5)*2.55,0,255))/255
    np.testing.assert_allclose(rgb[:2,0],.35+.65*expected_norm,atol=1e-6)
    assert np.all(rgb[2:]==1) and report['sampled_vertices']==2 and report['outside_or_invalid_vertices']==2


def test_texture_glb_preserves_geometry_and_export_preserves_colors():
    mesh=trimesh.creation.icosphere(subdivisions=2,radius=4);mesh.apply_translation([10,10,-10])
    glb=mesh.export(file_type='glb',include_normals=True)
    # LPS coords (scene x, -scene z, scene y)
    grid=PatientGrid((24,24,24),(1,1,1),(0,0,0),np.eye(3))
    z,y,x=np.indices(grid.shape_zyx);volume=(x*10+y+z).astype(np.float32)
    output,report=texture_glb(glb,volume,grid,center=120,width=240)
    loaded=trimesh.load(BytesIO(output),file_type='glb',force='mesh',process=False)
    np.testing.assert_allclose(loaded.vertices,mesh.vertices,atol=1e-6)
    np.testing.assert_array_equal(loaded.faces,mesh.faces)
    assert np.ptp(loaded.visual.vertex_colors[:,0])>10 and report['sampled_vertices']==len(mesh.vertices)
    colored=color_glb(output,'#33aa77',.8)
    size=struct.unpack_from('<I',colored,12)[0];header=json.loads(colored[20:20+size])
    assert 'COLOR_0' in header['meshes'][0]['primitives'][0]['attributes']


def test_window_and_invalid_input():
    grid=PatientGrid((3,3,3),(1,1,1),(0,0,0),np.eye(3));p=np.array([[1.,1.,-1.]])
    with pytest.raises(ValueError,match='window'):sample_surface_intensity(p,np.ones((3,3,3)),grid,center=float('nan'),width=2)
    with pytest.raises(ValueError,match='monochrome'):sample_surface_intensity(p,np.ones((3,3,3)),grid,center=1,width=2,photometric='RGB')
    mono,_=sample_surface_intensity(p,np.ones((3,3,3)),grid,center=1,width=4,photometric='MONOCHROME1')
    other,_=sample_surface_intensity(p,np.ones((3,3,3)),grid,center=1,width=4,photometric='MONOCHROME2')
    assert mono[0,0]<other[0,0]


def test_cutaway_contains_real_windowed_image_and_masked_alpha_on_sheared_grid():
    import base64
    from PySide6.QtGui import QImage
    from medview.segmentation.image_cutaway import make_axial_cutaway
    z,y,x=np.indices((7,8,9));volume=(x*20+y+z).astype(np.float32)
    mask=np.zeros(volume.shape,np.uint8);mask[3,2:6,2:7]=1
    basis=np.array([[.8,.1,.2],[0,1.2,.3],[0,0,1.7]])
    spacing=np.linalg.norm(basis,axis=0);grid=PatientGrid(volume.shape,tuple(spacing),(-20,30,40),basis/spacing)
    out=make_axial_cutaway(volume,mask,grid,3,center=80,width=160)
    img=QImage.fromData(base64.b64decode(out['image'].split(',')[1]),'PNG')
    assert (img.width(),img.height())==(9,8)
    assert img.pixelColor(0,0).alpha()==0 and img.pixelColor(2,2).alpha()==255
    assert img.pixelColor(6,2).red()>img.pixelColor(2,2).red()
    scene=np.asarray(out['corners_yup']);lps=scene@LPS_TO_GLTF_Y_UP
    expected=np.asarray(grid.origin_xyz)+np.array([[-.5,-.5,3],[8.5,-.5,3],[8.5,7.5,3],[-.5,7.5,3]])@basis.T
    np.testing.assert_allclose(lps,expected,atol=1e-12)
    normal=np.asarray(out['normal_yup'])@LPS_TO_GLTF_Y_UP
    assert np.dot(normal,basis[:,2])>0 and abs(np.dot(normal,basis[:,0]))<1e-12 and abs(np.dot(normal,basis[:,1]))<1e-12
    with pytest.raises(ValueError,match='outside'):make_axial_cutaway(volume,mask,grid,7,center=80,width=160)


def test_tumor_like_surface_protrusion_and_intensity_are_not_flattened(tmp_path):
    from medview.segmentation.threejs_mesh_service import build_organ_glb,MeshBuildOptions
    z,y,x=np.ogrid[:36,:36,:36]
    body=((x-17)**2+(y-18)**2+(z-18)**2<9**2)
    bulge=((x-26)**2+(y-18)**2+(z-18)**2<5**2)
    mask=(body|bulge).astype(np.uint8);before=mask.copy()
    zz,yy,xx=np.indices(mask.shape);image=np.full(mask.shape,60,np.float32)
    image[(xx-26)**2+(yy-18)**2+(zz-18)**2<6**2]=150
    grid=PatientGrid(mask.shape,(.8,.8,1.4),(-40,20,5),np.eye(3))
    options=MeshBuildOptions(smoothing_iterations=22,target_face_count=None,preserve_volume=False,detail_protection=True)
    asset=build_organ_glb(mask,grid,organ_id='a',options=options,cache_dir=tmp_path)
    raw=trimesh.load(BytesIO(asset.glb_bytes),file_type='glb',force='mesh',process=False)
    textured,report=texture_glb(asset.glb_bytes,image,grid,center=100,width=200)
    final=trimesh.load(BytesIO(textured),file_type='glb',force='mesh',process=False)
    np.testing.assert_allclose(final.bounds,raw.bounds,atol=1e-6)
    np.testing.assert_array_equal(final.faces,raw.faces)
    np.testing.assert_array_equal(mask,before)
    assert final.bounds[1,0]>grid.point_lps((27,18,18))[0]
    assert np.ptp(final.visual.vertex_colors[:,0])>30
    assert report['outside_or_invalid_vertices']==0


def test_cutaway_omits_nonfinite_image_pixels():
    import base64
    from PySide6.QtGui import QImage
    from medview.segmentation.image_cutaway import make_axial_cutaway
    grid=PatientGrid((3,3,3),(1,1,1),(0,0,0),np.eye(3))
    image=np.ones((3,3,3));image[1,1,1]=float('nan');mask=np.ones((3,3,3),np.uint8)
    out=make_axial_cutaway(image,mask,grid,1,center=1,width=2)
    q=QImage.fromData(base64.b64decode(out['image'].split(',')[1]),'PNG')
    assert out['invalid_pixels']==1 and q.pixelColor(1,1).alpha()==0


def test_sdf_surface_texturing_preserves_refined_and_reference_geometry():
    from medview.segmentation.engine3d.sdf_viewer_adapter import build_sdf_viewer_assets
    mask=np.zeros((24,24,24),np.uint8);mask[5:19,5:19,5:19]=1
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    asset,reference=build_sdf_viewer_assets(mask,grid,organ_id='a',name='organ',profile_name='preview')
    zz,yy,xx=np.indices(mask.shape);volume=(xx+2*yy+3*zz).astype(np.float32)
    for payload in (asset.glb_bytes,reference):
        output,_=texture_glb(payload,volume,grid,center=60,width=120)
        before=trimesh.load(BytesIO(payload),file_type='glb',force='mesh',process=False)
        after=trimesh.load(BytesIO(output),file_type='glb',force='mesh',process=False)
        np.testing.assert_allclose(before.vertices,after.vertices,atol=1e-6)
        np.testing.assert_array_equal(before.faces,after.faces)
        assert np.ptp(after.visual.vertex_colors[:,0])>0
