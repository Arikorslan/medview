"""Geometry gates for the staged SDF reconstruction pipeline."""
import itertools
import numpy as np
import pytest

from medview.segmentation.organ_reconstruction import (
    PatientGrid, grid_from_nifti_metadata, isotropic_grid_for_mask,
    resample_binary_mask,
)


def test_oblique_anisotropic_grid_resampling_preserves_landmark_and_extent():
    angle=np.deg2rad(37)
    direction=np.array([[np.cos(angle),-np.sin(angle),0],
                        [np.sin(angle), np.cos(angle),0], [0,0,1.]])
    grid=PatientGrid((17,28,31),(.7,.7,2.5),(-120,25,60),direction)
    z,y,x=np.ogrid[:17,:28,:31]
    # A sphere in *physical* rather than voxel units.
    mask=(((x-14)*.7)**2+((y-13)*.7)**2+((z-8)*2.5)**2<=6**2).astype(np.uint8)
    snapshot=mask.copy()
    target=isotropic_grid_for_mask(mask,grid,.7,max_voxels=2_000_000)
    out=resample_binary_mask(mask,grid,target)
    np.testing.assert_array_equal(mask,snapshot)
    assert set(np.unique(out)) <= {0,1}
    np.testing.assert_allclose(target.direction_xyz.T@target.direction_xyz,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(target.spacing_xyz,(.7,.7,.7))
    indices=np.argwhere(out).mean(axis=0)[::-1]
    np.testing.assert_allclose(target.point_lps(indices),grid.point_lps((14,13,8)),atol=.4)
    # Target FOV must contain all occupied source voxel edge corners, including
    # the out-of-plane thickness, not just the voxel centres.
    occupied=np.argwhere(mask)
    low=occupied.min(axis=0)[::-1]-.5; high=occupied.max(axis=0)[::-1]+.5
    for point in itertools.product(*zip(low,high)):
        index=np.linalg.solve(target.basis_xyz,grid.point_lps(point)-target.origin_xyz)
        assert np.all(index>=-.5-1e-8) and np.all(index<=np.array(target.shape_zyx[::-1])-.5+1e-8)


def test_sheared_grid_requires_full_affine_and_orthogonal_target():
    affine=np.array([[.8,.22,.03,31.],[.1,1.2,.17,-50.],[0,.04,2.3,17.],[0,0,0,1]])
    grid=grid_from_nifti_metadata({'affine_ras':affine,'spatial_unit_scale_to_mm':1},(13,16,18))
    mask=np.zeros(grid.shape_zyx,dtype=np.uint8);mask[3:10,4:12,5:14]=1
    expected=np.diag([-1,-1,1,1])@affine@np.array([7,9,5,1.])
    np.testing.assert_allclose(grid.point_lps((7,9,5)),expected[:3])
    target=isotropic_grid_for_mask(mask,grid,.6,max_voxels=2_000_000)
    np.testing.assert_allclose(target.direction_xyz.T@target.direction_xyz,np.eye(3),atol=1e-12)
    out=resample_binary_mask(mask,grid,target)
    for index in [(7,9,5),(10,8,6)]:
        physical=grid.point_lps(index)
        target_index=np.rint(np.linalg.solve(target.basis_xyz,physical-target.origin_xyz)).astype(int)
        assert out[tuple(target_index[::-1])]==1


def test_resampling_memory_limit_stops_before_allocation():
    grid=PatientGrid((20,20,20),(1,1,3),(0,0,0),np.eye(3))
    mask=np.zeros(grid.shape_zyx,dtype=np.uint8);mask[2:18,2:18,2:18]=1
    with pytest.raises(ValueError,match='limit'):
        isotropic_grid_for_mask(mask,grid,.1,max_voxels=10_000)
