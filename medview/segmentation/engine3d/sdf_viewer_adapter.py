"""Bridge SDF reconstruction to the existing Three.js GLB asset contract."""
from __future__ import annotations
import hashlib
import gc
from dataclasses import replace
from io import BytesIO
import math
import numpy as np
import trimesh
from .sdf_surface import PROFILES, reconstruct_sdf_surface
from .sdf_export import _glb
from ..threejs_mesh_service import OrganMeshAsset, LPS_TO_GLTF_Y_UP


def _source_fingerprint(mask, grid, progress=None):
    """Hash voxel bytes and the complete patient-space grid in bounded slabs."""
    source=np.asarray(mask)
    digest=hashlib.sha256()
    digest.update(b'medview-sdf-reference-v1\0')
    digest.update(str(source.dtype).encode('ascii'))
    digest.update(np.asarray(source.shape,dtype=np.int64).tobytes())
    digest.update(np.asarray(grid.spacing_xyz,dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.origin_xyz,dtype=np.float64).tobytes())
    digest.update(np.asarray(grid.direction_xyz,dtype=np.float64).tobytes())
    for z in range(0,source.shape[0],8):
        chunk=np.ascontiguousarray(source[z:z+8])
        digest.update(memoryview(chunk).cast('B'))
        if progress: progress(0,8,'Checking original-mask snapshot and geometry')
    return digest.hexdigest()


def build_sdf_viewer_assets(mask, grid, *, organ_id, name, profile_name, input_metadata=None, progress=None, sigma_mm=None, reference_glb=None, reference_fingerprint=None, compute_backend='cpu'):
    """Run in a worker. Return refined OrganMeshAsset and original GLB bytes."""
    if profile_name not in PROFILES:
        raise ValueError('Unknown SDF reconstruction profile')
    # A writable caller buffer is not a stable reconstruction input. Snapshot
    # it in this worker so edits do not change the mask during reconstruction.
    source=np.asarray(mask)
    if source.ndim != 3 or tuple(source.shape) != tuple(grid.shape_zyx):
        raise ValueError('Mask shape must match the patient grid')
    if source.dtype.kind not in 'buif':
        raise ValueError('Mask must contain finite numeric data')
    if progress: progress(0,8,'Preparing original-mask snapshot')
    if source.flags.writeable:
        source=np.array(source,copy=True,order='C')
        source.setflags(write=False)
    fingerprint=_source_fingerprint(source,grid,progress=progress)
    if reference_fingerprint != fingerprint:
        reference_glb=None
    profile=PROFILES[profile_name]
    if sigma_mm is not None:
        sigma=float(sigma_mm)
        if not math.isfinite(sigma) or not 0 <= sigma <= 3:
            raise ValueError('SDF smoothing must be between 0 and 3 mm')
        profile=replace(profile, sigma_mm=sigma)
    def report(value, total, message):
        if progress: progress(value, 8, message)
    reference = None
    if reference_glb is not None:
        if progress: progress(0,8,'Loading the existing original-mask reference')
        reference=trimesh.load(BytesIO(reference_glb),file_type='glb',force='mesh',process=False)
        # Undo the fixed LPS -> Y-up rotation; GLB positions are float32, so
        # reuse can incur float32 round-off (normally far below voxel spacing).
        reference.vertices=np.asarray(reference.vertices,dtype=np.float64) @ LPS_TO_GLTF_Y_UP
    if compute_backend == 'cuda':
        from .cuda_compute import CUDACompute
        if progress: progress(0,8,'Checking NVIDIA CUDA compute availability')
        cuda=CUDACompute.detect()
        # Never silently coarsen a CUDA request: either use the finest native
        # spacing or retain the previous surface with a resource error.
        result=reconstruct_sdf_surface(source,grid,profile=profile,progress=report,
            target_spacing_mm=min(grid.spacing_xyz),max_working_bytes=128_000_000,
            max_voxels=24_000_000,reference_mesh=reference,cuda_compute=cuda)
    elif compute_backend == 'cpu':
        result=reconstruct_sdf_surface(source,grid,profile=profile,progress=report,
            max_working_bytes=48_000_000, max_voxels=1_000_000, reference_mesh=reference)
    else:
        raise ValueError('Unknown SDF compute backend')
    qa=result.report
    # Euler changes can be introduced by mesh-space Taubin smoothing even when
    # the sampled mask still preserves its components. Retry once without mesh
    # smoothing, then with zero SDF sigma before rejecting. Never substitute the
    # candidate: the caller keeps the currently displayed surface on failure.
    def unsafe(report):
        components_changed = (report['component_qa_available'] and
            report['source_components_6_connected'] != report['reconstructed_components_6_connected'])
        return components_changed or report['reference']['euler_number'] != report['refined']['euler_number']
    def reconstruct(profile_override):
        common=dict(profile=profile_override, progress=report, reference_mesh=reference)
        if compute_backend == 'cuda':
            return reconstruct_sdf_surface(source,grid,target_spacing_mm=min(grid.spacing_xyz),
                max_working_bytes=128_000_000,max_voxels=24_000_000,cuda_compute=cuda,**common)
        return reconstruct_sdf_surface(source,grid,max_working_bytes=48_000_000,
            max_voxels=1_000_000,**common)
    has_component_change = (qa['component_qa_available'] and
        qa['source_components_6_connected'] != qa['reconstructed_components_6_connected'])
    if unsafe(qa) and not has_component_change and profile.mesh_iterations:
        profile=replace(profile,mesh_iterations=0)
        if progress: progress(1,8,'Retrying without mesh-space smoothing to preserve topology')
        result=reconstruct(profile)
        qa=result.report
    has_component_change = (qa['component_qa_available'] and
        qa['source_components_6_connected'] != qa['reconstructed_components_6_connected'])
    if unsafe(qa) and not has_component_change and profile.sigma_mm > 0:
        profile=replace(profile,sigma_mm=0.0,mesh_iterations=0)
        if progress: progress(1,8,'Retrying with zero SDF smoothing to preserve topology')
        result=reconstruct(profile)
        qa=result.report
    if unsafe(qa):
        raise ValueError('SDF update rejected: detected topology or component change even at zero smoothing; the previous surface was retained. This mask cannot be safely reconstructed by the current SDF grid; adjust resolution or use the original surface.')
    if profile.sigma_mm != PROFILES[profile_name].sigma_mm:
        result.report['warnings'].append('Requested smoothing was automatically reduced to zero to preserve topology; the accepted surface is unsmoothed.')
    if progress: progress(6,8,'Exporting refined display surface')
    glb=_glb(result.surface,str(name)+' SDF',(196,125,112,255))
    if progress: progress(7,8,'Exporting unsmoothed reference surface')
    original=reference_glb if reference_glb is not None else _glb(result.reference,str(name)+' reference',(196,125,112,255))
    if progress: progress(8,8,'SDF surface and reference ready')
    report_data=result.report
    provenance=dict(input_metadata or {})
    warnings=list(report_data['warnings'])
    for key in ('qform_sform_warning','orientation_warning','spatial_unit_warning'):
        if provenance.get(key): warnings.append(str(provenance[key]))
    metadata={'schema':'medview.threejs.sdf-preview.v1','pipeline_profile':profile_name,
        'comparison_mode':'refined','sdf_qa':report_data,'warnings':warnings,
        'source_fingerprint':fingerprint,'compute_backend':compute_backend,
        'input':provenance,'source_voxel_count':report_data['source_voxel_count'],
        'mesh_vertex_count':len(result.surface.vertices),'mesh_face_count':len(result.surface.faces),
        'watertight':bool(result.surface.is_watertight),'cache_hit':False,
        'bounds_lps_mm':result.surface.bounds.tolist()}
    asset=OrganMeshAsset(organ_id=str(organ_id),name=str(name),glb_bytes=glb,
        cache_key=hashlib.sha256(glb).hexdigest(),vertex_count=len(result.surface.vertices),
        face_count=len(result.surface.faces),source_voxel_count=report_data['source_voxel_count'],
        watertight=bool(result.surface.is_watertight),bounds_lps_mm=tuple(map(tuple,result.surface.bounds)),
        source_grid=grid,metadata=metadata,cache_hit=False)
    # Trimesh caches can form reference cycles. Release derived arrays before
    # returning to the GUI so repeated slider changes do not keep old meshes
    # alive until Python happens to run cyclic GC.
    del result, reference, source
    gc.collect()
    return asset,original
