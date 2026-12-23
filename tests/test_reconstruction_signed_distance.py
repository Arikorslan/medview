"""Physical SDF field tests; no viewer integration until pipeline QA gates pass."""
import numpy as np
import pytest
from medview.segmentation.engine3d.signed_distance import build_signed_distance_field
from medview.segmentation.organ_reconstruction import PatientGrid


def test_anisotropic_physical_distance_and_padding_origin():
    mask=np.zeros((9,11,13),dtype=np.uint8);mask[3:6,4:7,5:8]=1
    before=mask.copy();grid=PatientGrid(mask.shape,(.7,1.2,2.5),(40,-23,12),np.eye(3))
    field=build_signed_distance_field(mask,grid,sigma_mm=0)
    p=np.asarray(field.padding_zyx)
    center=np.asarray([4,5,6])+p
    # Outside the cuboid along x: two voxel-centre distances at 0.7 mm.
    # The documented convention is negative-inside, positive-outside.
    assert field.values_zyx[tuple(center+[0,0,3])] == pytest.approx(1.4,abs=1e-6)
    np.testing.assert_allclose(field.grid.point_lps(p[::-1]),grid.point_lps((0,0,0)))
    np.testing.assert_array_equal(mask,before)
    assert field.estimated_peak_bytes>0


def test_rotated_grid_and_smoothed_sphere_preserve_physical_center():
    from skimage.measure import marching_cubes
    angle=.6;direction=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    shape=(31,31,31);z,y,x=np.ogrid[:31,:31,:31];mask=((z-15)**2+(y-15)**2+(x-15)**2<=8**2).astype('uint8')
    grid=PatientGrid(shape,(1,1,1),(-20,30,-40),direction)
    field=build_signed_distance_field(mask,grid,sigma_mm=.5)
    vertices,*_=marching_cubes(field.values_zyx,level=0,allow_degenerate=False)
    center=field.grid.point_lps(vertices.mean(axis=0)[::-1])
    np.testing.assert_allclose(center,grid.point_lps((15,15,15)),atol=.03)


def test_rejects_shear_and_budget_and_unselected_labels():
    mask=np.zeros((8,8,8),np.uint8);mask[2:6,2:6,2:6]=1
    sheared=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.array([[1,.2,0],[0,1,0],[0,0,1]]))
    with pytest.raises(ValueError,match='orthogonal'):
        build_signed_distance_field(mask,sheared)
    grid=PatientGrid(mask.shape,(1,1,1),(0,0,0),np.eye(3))
    with pytest.raises(ValueError,match='memory'):
        build_signed_distance_field(mask,grid,max_working_bytes=1)
    mask[3,3,3]=2
    with pytest.raises(ValueError,match='binary'):
        build_signed_distance_field(mask,grid)


def test_unsmoothed_field_keeps_isolated_and_thin_structures():
    mask=np.zeros((17,18,19),dtype=np.uint8)
    mask[3:14,8,9]=1;mask[4,4,4]=1
    grid=PatientGrid(mask.shape,(.8,.8,1.5),(-5,4,3),np.eye(3))
    field=build_signed_distance_field(mask,grid,sigma_mm=0)
    pad=np.array(field.padding_zyx)
    for coord in ([4,4,4],[9,8,9]):
        assert field.values_zyx[tuple(np.array(coord)+pad)]<0
    with pytest.raises(ValueError,match='memory'):
        build_signed_distance_field(mask,grid,sigma_mm=1e300)
