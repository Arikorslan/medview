"""Prepare unresampled source-grid image data for experimental organ MIP."""
from __future__ import annotations
import math
import numpy as np
from .organ_reconstruction import validate_grid
from .threejs_mesh_service import LPS_TO_GLTF_Y_UP


def prepare_organ_volume(image,mask,grid,*,max_voxels=24_000_000,max_dimension=512,progress=None):
    """Crop around mask; return little-endian float image and uint8 mask bytes.

    No resampling, no component selection and no automatic thresholding. Invalid
    image values are excluded. Host memory and GPU use exceed the payload size.
    """
    validate_grid(grid)
    a=np.asarray(image);m=np.asarray(mask)
    if a.ndim!=3 or a.shape!=grid.shape_zyx or m.shape!=a.shape or a.dtype.kind not in 'uif':
        raise ValueError('Image and segmentation must share a numeric 3D patient grid')
    if progress:progress(0,3,'Finding segmented image region')
    axes=[np.flatnonzero(np.any(m,axis=tuple(j for j in range(3) if j!=i))) for i in range(3)]
    if any(len(axis)==0 for axis in axes):raise ValueError('The segment is empty')
    lo=np.maximum(0,np.array([a[0] for a in axes])-1)
    hi=np.minimum(np.asarray(m.shape),np.array([a[-1]+2 for a in axes]))
    shape=tuple(int(v) for v in hi-lo);count=math.prod(shape)
    if count>int(max_voxels) or max(shape)>int(max_dimension):
        raise ValueError(f'Native-resolution image region {shape} needs {count:,} voxels; limit is {int(max_voxels):,} voxels and {int(max_dimension)} per dimension. No lower-resolution image was substituted.')
    slices=tuple(slice(int(x),int(y)) for x,y in zip(lo,hi))
    if progress:progress(1,3,'Packing unresampled image intensities')
    image_crop=np.array(a[slices],dtype='<f4',order='C',copy=True)
    mask_crop=np.array(m[slices]!=0,dtype=np.uint8,order='C')
    mask_crop *= 255  # R8 is normalized to 0..1 by WebGL samplers
    valid=np.isfinite(image_crop)
    invalid=int(np.count_nonzero((mask_crop!=0)&~valid))
    mask_crop[~valid]=0;image_crop[~valid]=0
    if not np.any(mask_crop):raise ValueError('No finite image values within the selected segment')
    payload=image_crop.tobytes(order='C')+mask_crop.tobytes(order='C')
    # Unit cube [-.5,+.5] corresponds to voxel-boundary crop box. Build
    # an exact affine, preserving direction, obliquity and shear.
    shape_xyz=np.asarray(shape[::-1],dtype=float);lo_xyz=np.asarray(lo[::-1],dtype=float)
    basis=np.asarray(grid.basis_xyz,dtype=float)
    matrix=np.eye(4);matrix[:3,:3]=LPS_TO_GLTF_Y_UP @ basis @ np.diag(shape_xyz)
    matrix[:3,3]=LPS_TO_GLTF_Y_UP @ (np.asarray(grid.origin_xyz)+basis @ (lo_xyz+(shape_xyz-1)/2))
    if progress:progress(3,3,'Native-resolution organ image ready')
    return payload,{'shape_xyz':shape[::-1],'matrix_column_major':matrix.T.reshape(-1).tolist(),
        'voxel_count':count,'invalid_inside_mask':invalid,'bytes':len(payload),
        'crop_start_zyx':tuple(int(v) for v in lo),'sample_format':'little-endian float32 image then uint8 mask',
        'note':'Experimental maximum-intensity projection of source data within the mask; not a lesion segmentation.'}
