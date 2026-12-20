"""Publish experimental SDF and original-reference GLBs with a final manifest.

The GLB uses the MedView fixed LPS-to-glTF Y-up transform but retains mm-valued
coordinates. Generic glTF tools often interpret units as metres. This exporter
is not connected to the interactive viewer and does not establish accuracy.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import tempfile
import uuid
import numpy as np
import trimesh
from .sdf_surface import SDFSurfaceResult
from ..threejs_mesh_service import LPS_TO_GLTF_Y_UP


def _glb(mesh: trimesh.Trimesh, name: str, rgba):
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Cannot export an empty or non-finite surface')
    transformed=mesh.copy()
    transformed.vertices=np.asarray(mesh.vertices) @ LPS_TO_GLTF_Y_UP.T
    material=trimesh.visual.material.PBRMaterial(name=f'{name} material',
        baseColorFactor=np.asarray(rgba,dtype=np.uint8),metallicFactor=0.0,roughnessFactor=0.65)
    transformed.visual=trimesh.visual.TextureVisuals(material=material)
    scene=trimesh.Scene()
    scene.add_geometry(transformed,geom_name=name,node_name=name)
    payload=scene.export(file_type='glb',include_normals=True)
    if not isinstance(payload,bytes) or not payload.startswith(b'glTF'):
        raise RuntimeError('GLB export failed')
    return payload


def export_sdf_pair(result: SDFSurfaceResult, directory: str | Path, *,
                    name: str, rgba=(196,125,112,255), provenance=None) -> Path:
    """Write two named GLBs, then commit a JSON manifest last and return its path.

    Files use unique names, avoiding overwriting a previous successful export.
    An interrupted write may leave orphan GLBs, but never a manifest advertising
    a completed pair until both files are present. Caller owns source provenance.
    """
    name=str(name).strip()
    if not name:
        raise ValueError('An anatomical name is required')
    color=np.asarray(rgba)
    if color.shape!=(4,) or color.dtype.kind not in 'iuf' or not np.isfinite(color).all() or np.any(color<0) or np.any(color>255):
        raise ValueError('RGBA must contain four finite byte values')
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    slug=re.sub(r'[^a-zA-Z0-9_-]+','-',name).strip('-')[:60] or 'organ'
    stem=f'{slug}-{uuid.uuid4().hex[:12]}'
    names={'reference':stem+'-reference.glb','refined':stem+'-sdf.glb'}
    manifest_path=root/(stem+'-manifest.json')
    manifest={'schema':'medview.sdf-surface-pair.v1','name':name,
        'source':dict(provenance or {}),'coordinate_system_source':'LPS mm',
        'coordinate_system_glb':'Y-up mm (+X Left, +Y Superior, +Z Anterior)',
        'lps_to_gltf_y_up':LPS_TO_GLTF_Y_UP.tolist(),
        'unit_warning':'Coordinates are in millimetres; generic glTF tools may interpret them as metres.',
        'files':names,'validation_status':'experimental; not clinically validated',
        'quality_report':result.report}
    # Generate and validate all bytes before publishing anything. json.dumps also
    # validates that report and provenance can be serialized without NaN/Inf.
    reference=_glb(result.reference,name+' reference',color)
    refined=_glb(result.surface,name+' SDF',color)
    text=json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+'\n'
    with tempfile.TemporaryDirectory(prefix='.sdf-export-',dir=root) as temp:
        stage=Path(temp)
        (stage/names['reference']).write_bytes(reference)
        (stage/names['refined']).write_bytes(refined)
        (stage/manifest_path.name).write_text(text,encoding='utf-8')
        os.replace(stage/names['reference'],root/names['reference'])
        os.replace(stage/names['refined'],root/names['refined'])
        os.replace(stage/manifest_path.name,manifest_path)
    return manifest_path
