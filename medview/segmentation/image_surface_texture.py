"""Experimental image-intensity modulation of an existing patient-space GLB.

Samples image data at the mesh vertices. It does not detect lesions, infer
internal anatomy or alter geometry. Numeric coordinates remain Y-up millimetres.
"""
from __future__ import annotations
from io import BytesIO
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from ..dicom_loader import apply_window_level_array
from .organ_reconstruction import validate_grid
from .threejs_mesh_service import LPS_TO_GLTF_Y_UP


def sample_surface_intensity(vertices_yup, volume, grid, *, center, width, photometric='MONOCHROME2', progress=None):
    """Trilinearly sample at world-space surface vertices; never extrapolate.

    Returns glTF linear RGB factors and an aggregate report. Invalid/outside
    samples use neutral factor 1, not fabricated source values.
    """
    validate_grid(grid)
    image=np.asarray(volume)
    points=np.asarray(vertices_yup,dtype=np.float64)
    if image.ndim!=3 or image.shape!=tuple(grid.shape_zyx) or image.dtype.kind not in 'uif':
        raise ValueError('Image volume must be numeric and match its patient grid')
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Mesh vertices must be finite XYZ coordinates')
    if not np.isfinite(center) or not np.isfinite(width) or width<1:
        raise ValueError('Image window center/width must be finite and width at least 1')
    if str(photometric).upper() not in ('MONOCHROME1','MONOCHROME2'):
        raise ValueError('Image surface intensity requires monochrome CT/MRI data')
    inv=np.linalg.inv(np.asarray(grid.basis_xyz,dtype=np.float64))
    origin=np.asarray(grid.origin_xyz,dtype=np.float64)
    factors=np.ones(len(points),dtype=np.float32)
    valid_count=0
    shape=np.asarray(image.shape,dtype=float)
    for start in range(0,len(points),65536):
        if progress:progress(start,len(points),'Sampling source image at surface vertices')
        end=min(len(points),start+65536)
        lps=points[start:end] @ LPS_TO_GLTF_Y_UP
        xyz=(lps-origin) @ inv.T
        coords=xyz[:,::-1]
        valid=np.isfinite(coords).all(axis=1)&(coords>=0).all(axis=1)&(coords<=shape-1).all(axis=1)
        selected=np.flatnonzero(valid)
        if not selected.size:continue
        # Explicit output precision avoids integer-volume interpolation rounding.
        values=map_coordinates(image,coords[selected].T,order=1,mode='constant',cval=np.nan,
                               prefilter=False,output=np.float64)
        finite=np.isfinite(values)
        if np.any(finite):
            # Existing DICOM display function uses the same window semantics as slices.
            mapped=apply_window_level_array(values[finite],center,width,photometric=photometric).astype(np.float32)/255.0
            factors[start+selected[finite]]=0.35+0.65*mapped
            valid_count+=int(np.count_nonzero(finite))
    if progress:progress(len(points),len(points),'Image surface samples ready')
    rgb=np.repeat(factors[:,None],3,axis=1)
    return rgb,{'sampled_vertices':valid_count,'total_vertices':len(points),
        'outside_or_invalid_vertices':len(points)-valid_count,
        'window_center':float(center),'window_width':float(width),'photometric':str(photometric),
        'method':'trilinear image sampling at surface vertices, no extrapolation; grayscale modulation 0.35–1.0',
        'warning':'Experimental display mapping, not lesion classification; interpolated surface values can mix tissues and depend on window/level.'}


def texture_glb(payload, volume, grid, *, center, width, photometric='MONOCHROME2', progress=None):
    mesh=trimesh.load(BytesIO(payload),file_type='glb',force='mesh',process=False)
    if mesh.is_empty or not len(mesh.faces):raise ValueError('Surface GLB contains no triangle mesh')
    verts=np.asarray(mesh.vertices,dtype=np.float64)
    rgb,report=sample_surface_intensity(verts,volume,grid,center=center,width=width,photometric=photometric,progress=progress)
    rgba=np.empty((len(rgb),4),np.uint8)
    rgba[:,:3]=np.rint(rgb*255).astype(np.uint8);rgba[:,3]=255
    mesh.visual=trimesh.visual.ColorVisuals(mesh=mesh,vertex_colors=rgba)
    result=mesh.export(file_type='glb',include_normals=True)
    if not isinstance(result,bytes) or not result.startswith(b'glTF'):raise ValueError('Could not encode image-modulated GLB')
    return result,report
