"""Build an image-backed axial cutaway in the source image patient grid."""
from __future__ import annotations
import base64
import numpy as np
from PySide6.QtCore import QByteArray,QBuffer,QIODevice
from PySide6.QtGui import QImage
from ..dicom_loader import apply_window_level_array
from .organ_reconstruction import validate_grid
from .threejs_mesh_service import LPS_TO_GLTF_Y_UP


def make_axial_cutaway(volume, mask, grid, z, *, center, width, photometric='MONOCHROME2', progress=None):
    """Return PNG and plane points with source-voxel-centre convention.

    The section contains raw windowed image values only where the supplied
    binary mask intersects the source slice. No interpolation along z occurs.
    """
    validate_grid(grid)
    image=np.asarray(volume);segment=np.asarray(mask)
    if image.ndim!=3 or image.dtype.kind not in 'uif' or image.shape!=grid.shape_zyx or segment.shape!=image.shape:
        raise ValueError('Image and segmentation must share the cutaway patient grid')
    if str(photometric).upper() not in ('MONOCHROME1','MONOCHROME2'):
        raise ValueError('Cutaway requires a monochrome source image')
    z=int(z)
    if z<0 or z>=image.shape[0]:raise ValueError('Cutaway slice is outside image grid')
    if not np.isfinite(center) or not np.isfinite(width) or width<1:raise ValueError('Invalid image window')
    if progress:progress(0,1,'Preparing source-image cutaway')
    arr=image[z];valid=np.isfinite(arr)
    safe=np.where(valid,arr,0) if not np.all(valid) else arr
    gray=apply_window_level_array(safe,center,width,photometric=photometric)
    rgba=np.empty((*gray.shape,4),dtype=np.uint8)
    rgba[:,:,:3]=gray[:,:,None];rgba[:,:,3]=np.where((segment[z]!=0)&valid,255,0).astype(np.uint8)
    h,w=gray.shape
    qimage=QImage(rgba.data,w,h,int(rgba.strides[0]),QImage.Format.Format_RGBA8888).copy()
    data=QByteArray();buffer=QBuffer(data)
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):raise RuntimeError('Could not encode cutaway')
    try:
        if not qimage.save(buffer,'PNG'):raise RuntimeError('Could not encode cutaway PNG')
    finally:buffer.close()
    corners_xyz=np.array([[-.5,-.5,z],[w-.5,-.5,z],[w-.5,h-.5,z],[-.5,h-.5,z]],dtype=float)
    basis=np.asarray(grid.basis_xyz,dtype=np.float64)
    lps=np.asarray(grid.origin_xyz)+corners_xyz@basis.T
    normal=np.cross(basis[:,0],basis[:,1]);normal/=np.linalg.norm(normal)
    if float(normal@basis[:,2])<0:normal=-normal
    if progress:progress(1,1,'Source-image cutaway ready')
    return {'enabled':True,'corners_yup':(lps@LPS_TO_GLTF_Y_UP.T).tolist(),
        'normal_yup':(LPS_TO_GLTF_Y_UP@normal).tolist(),
        'image':'data:image/png;base64,'+base64.b64encode(bytes(data)).decode('ascii'),
        'slice_index':z,'invalid_pixels':int(np.count_nonzero((segment[z]!=0)&~valid))}
