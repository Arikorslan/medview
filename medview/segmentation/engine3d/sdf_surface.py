"""Experimental SDF-to-surface reconstruction, independent of the viewer.

All outputs are derived display geometry in LPS millimetres. This module does not
change the currently shipped GLB rendering path. Smoothing does not restore
missing anatomy, and numerical comparisons are not clinical validation.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
from typing import Callable
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh

from .signed_distance import build_signed_distance_field
from ..organ_reconstruction import PatientGrid, isotropic_grid_for_mask, resample_binary_mask


@dataclass(frozen=True, slots=True)
class SDFProfile:
    name: str
    sigma_mm: float
    max_upsampling_factor: float = 3.0
    mesh_iterations: int = 0


PROFILES = {
    'preview': SDFProfile('preview', 0.2),
    'high_quality': SDFProfile('high_quality', 1.0, max_upsampling_factor=7.0, mesh_iterations=12),
    'ultra_quality': SDFProfile('ultra_quality', 1.2, max_upsampling_factor=8.0, mesh_iterations=14),
}


def adaptive_smoothing_sigma_mm(mask_zyx, grid, *, max_sigma_mm=1.0, min_sigma_mm=0.4):
    """Choose physical smoothing from mask volume, bounded for display use.

    This volume-equivalent diameter heuristic grants large organs enough
    smoothing to suppress voxel-scale steps while reducing blur for small
    structures. It is not an anatomical feature-size estimator.
    """
    mask=np.asarray(mask_zyx)
    if mask.ndim != 3 or tuple(mask.shape) != tuple(grid.shape_zyx):
        raise ValueError('Mask shape must match grid for adaptive smoothing')
    count=int(np.count_nonzero(mask))
    if count<=0:
        raise ValueError('Cannot estimate smoothing for an empty mask')
    volume=count*float(grid.voxel_volume_mm3)
    diameter=2.0*(3.0*volume/(4.0*math.pi))**(1.0/3.0)
    return float(min(float(max_sigma_mm),max(float(min_sigma_mm),0.1*diameter)))


@dataclass(slots=True)
class SDFSurfaceResult:
    reference: trimesh.Trimesh
    surface: trimesh.Trimesh
    report: dict


def _extract(volume, grid: PatientGrid, level: float) -> trimesh.Trimesh:
    vertices, faces, _, _ = marching_cubes(
        np.ascontiguousarray(volume, dtype=np.float32), level=level,
        step_size=1, allow_degenerate=False, method='lewiner')
    physical = vertices[:, ::-1].astype(np.float64) @ grid.basis_xyz.T + np.asarray(grid.origin_xyz)
    # Lewiner already produces indexed, non-degenerate faces; a second global
    # Trimesh process/validation pass can allocate hundreds of MB for a large
    # reference surface. Retain connectivity and validate indices directly.
    mesh = trimesh.Trimesh(vertices=physical, faces=faces, process=False)
    if (mesh.is_empty or len(mesh.faces) < 4 or not np.isfinite(mesh.vertices).all()
            or int(np.min(mesh.faces)) < 0 or int(np.max(mesh.faces)) >= len(mesh.vertices)):
        raise ValueError('Extraction did not produce a finite surface with valid indices')
    # Lewiner uses one orientation convention for every component. The zyx to
    # xyz permutation and source affine may reflect handedness, so flip all
    # faces if needed, preserving the connectivity and relative orientation.
    if float(mesh.volume) < 0:
        mesh.invert()
    if not np.isfinite(mesh.vertex_normals).all():
        raise ValueError('Surface has invalid normals')
    return mesh


def _cropped_mask(mask: np.ndarray, grid: PatientGrid, margin_mm: float, max_reference_voxels: int | None = None):
    axes = [np.flatnonzero(np.any(mask, axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    # Include exterior source voxels for a meaningful Dice comparison; a tight
    # foreground-only crop would ignore false positives outside its bounding box.
    inverse = np.linalg.inv(grid.basis_xyz)
    with np.errstate(over='ignore', invalid='ignore'):
        margin_float = margin_mm * np.linalg.norm(inverse, axis=1)
    margin_xyz = np.ceil(np.minimum(margin_float, np.asarray(mask.shape[::-1]))).astype(int) + 1
    margin = margin_xyz[::-1]
    low = np.maximum(0, np.asarray([x[0] for x in axes], dtype=int) - margin)
    high = np.minimum(np.asarray(mask.shape), np.asarray([x[-1]+1 for x in axes], dtype=int) + margin)
    crop_voxels = int(np.prod((high - low).astype(object)))
    if max_reference_voxels is not None and (max_reference_voxels <= 0 or crop_voxels > int(max_reference_voxels)):
        raise ValueError(f'Reference region has {crop_voxels:,} voxels, exceeding the {int(max_reference_voxels):,} voxel safety limit; choose a smaller region.')
    cropped = np.ascontiguousarray(mask[tuple(slice(int(a),int(b)) for a,b in zip(low,high))], dtype=np.uint8)
    origin = grid.point_lps(low[::-1])
    return cropped, PatientGrid(cropped.shape, grid.spacing_xyz, tuple(origin), grid.direction_xyz)


def _reference(mask: np.ndarray, grid: PatientGrid):
    padded = np.pad(mask, 1, constant_values=0)
    origin = grid.point_lps((-1,-1,-1))
    return _extract(padded, PatientGrid(padded.shape, grid.spacing_xyz, tuple(origin), grid.direction_xyz), .5)


def _reference_transition_count(mask: np.ndarray, *, limit: int, progress=None) -> int:
    """Bounded-chunk count of axis-aligned binary transitions, including edges.

    This is a complexity guard, not an exact triangle-count or memory bound.
    """
    if limit <= 0:
        raise ValueError('Reference complexity limit must be positive')
    count = sum(int(np.count_nonzero(x)) for x in
        (mask[0], mask[-1], mask[:,0], mask[:,-1], mask[:,:,0], mask[:,:,-1]))
    for z0 in range(0, mask.shape[0], 16):
        z1 = min(mask.shape[0], z0 + 16)
        chunk = mask[z0:z1]
        count += int(np.count_nonzero(chunk[:, :, 1:] != chunk[:, :, :-1]))
        count += int(np.count_nonzero(chunk[:, 1:, :] != chunk[:, :-1, :]))
        end = min(z1, mask.shape[0] - 1)
        if end > z0:
            count += int(np.count_nonzero(mask[z0+1:end+1] != mask[z0:end]))
        if count > limit:
            raise ValueError(f'Reference surface exceeds the {limit:,} transition safety limit; choose a smaller or less complex region.')
        if progress:
            progress()
    return count


def _sample_reference_grid(field, reference_grid: PatientGrid, shape, *, progress=None):
    """Evaluate field at source voxel centres in bounded z slabs."""
    basis = np.linalg.solve(field.grid.basis_xyz, reference_grid.basis_xyz)
    offset = np.linalg.solve(field.grid.basis_xyz, np.asarray(reference_grid.origin_xyz)-np.asarray(field.grid.origin_xyz))
    reverse = np.array([[0,0,1],[0,1,0],[1,0,0]], dtype=float)
    matrix = reverse @ basis @ reverse
    shift = reverse @ offset
    sampled_mask = np.empty(shape, dtype=bool)
    slab_depth = max(1, 1_000_000 // max(1, int(shape[1]) * int(shape[2])))
    for start in range(0, int(shape[0]), slab_depth):
        stop = min(int(shape[0]), start + slab_depth)
        slab_offset = shift + matrix @ np.array([start, 0, 0], dtype=float)
        sampled = ndimage.affine_transform(field.values_zyx, matrix, offset=slab_offset,
            output_shape=(stop-start, int(shape[1]), int(shape[2])), order=1,
            mode='constant', cval=1.0, prefilter=False)
        sampled_mask[start:stop] = sampled <= 0
        if progress:
            progress()
    return sampled_mask


def _mesh_report(mesh):
    return {'vertices': int(len(mesh.vertices)), 'faces': int(len(mesh.faces)),
        'watertight': bool(mesh.is_watertight), 'winding_consistent': bool(mesh.is_winding_consistent),
        'euler_number': int(mesh.euler_number), 'bounds_lps_mm': mesh.bounds.tolist(),
        'area_mm2': float(mesh.area),
        'volume_mm3': abs(float(mesh.volume)) if mesh.is_watertight and mesh.is_winding_consistent else None}


def reconstruct_sdf_surface(mask_zyx: np.ndarray, grid: PatientGrid, *,
                            profile: SDFProfile = PROFILES['high_quality'],
                            target_spacing_mm: float | None = None,
                            max_voxels: int = 32_000_000,
                            max_working_bytes: int = 1_000_000_000,
                            max_reference_voxels: int = 20_000_000,
                            max_reference_transitions: int = 300_000,
                            reference_mesh: trimesh.Trimesh | None = None,
                            cuda_compute=None,
                            progress: Callable[[int, int, str], None] | None = None,
                            cancelled: Callable[[], bool] | None = None) -> SDFSurfaceResult:
    """Build raw and refined meshes and measured QA; synchronous, use a worker.

    Cancellation is cooperative *between* stages, not during SciPy calls.
    The memory guard estimates the SDF field, not total process usage.
    """
    from .signed_distance import build_signed_distance_field
    start=time.monotonic()
    def stage(step, message):
        if cancelled and cancelled():
            raise InterruptedError('SDF reconstruction cancelled')
        if progress: progress(step, 6, message)
    stage(0,'Validating source mask and geometry')
    source=np.asarray(mask_zyx)
    if source.shape != grid.shape_zyx or source.ndim != 3:
        raise ValueError('Mask shape must match patient grid')
    if source.dtype.kind not in 'buif':
        raise ValueError('Mask must be finite numeric data')
    # Bounded validation avoids several CT-sized temporary Boolean arrays.
    flat = source.reshape(-1)
    for offset in range(0, flat.size, 2_000_000):
        chunk = flat[offset:offset + 2_000_000]
        if source.dtype.kind == 'f' and not np.isfinite(chunk).all():
            raise ValueError('Mask must be finite numeric data')
        if not np.all((chunk == 0) | (chunk == 1)):
            raise ValueError('Provide a nonempty, non-full binary mask')
    foreground = int(np.count_nonzero(source))
    if foreground == 0 or foreground == source.size:
        raise ValueError('Provide a nonempty, non-full binary mask')
    if not np.isfinite(profile.sigma_mm) or profile.sigma_mm < 0:
        raise ValueError('Invalid SDF sigma')
    if not isinstance(profile.mesh_iterations, int) or not 0 <= profile.mesh_iterations <= 20:
        raise ValueError('Mesh smoothing iterations must be between 0 and 20')
    if not np.isfinite(profile.max_upsampling_factor) or profile.max_upsampling_factor < 1:
        raise ValueError('Invalid maximum upsampling factor')
    boundary=[name for name, plane in [('z-min',source[0]),('z-max',source[-1]),
        ('y-min',source[:,0]),('y-max',source[:,-1]),('x-min',source[:,:,0]),('x-max',source[:,:,-1])] if np.any(plane)]
    requested_spacing = float(target_spacing_mm) if target_spacing_mm is not None else max(
        min(grid.spacing_xyz),max(grid.spacing_xyz)/profile.max_upsampling_factor)
    if not np.isfinite(requested_spacing) or requested_spacing<=0:
        raise ValueError('Target spacing must be positive and finite')
    crop, crop_grid = _cropped_mask(source,grid,4*profile.sigma_mm + 2*requested_spacing,
                                   max_reference_voxels=max_reference_voxels)
    if cuda_compute is not None:
        # Full source-grid component checking is required in CUDA mode.
        cuda_compute.ensure_budget(int(crop.size)*48, 'CUDA component checking')
    stage(1,'Checking original-mask reference complexity')
    transitions = _reference_transition_count(crop, limit=max_reference_transitions,
        progress=lambda:stage(1, 'Checking original-mask reference complexity'))
    stage(1,'Preparing original-mask reference surface')
    if reference_mesh is None:
        reference=_reference(crop,crop_grid)
    else:
        if (reference_mesh.is_empty or not np.isfinite(reference_mesh.vertices).all()
                or not len(reference_mesh.faces)):
            raise ValueError('Cached reference surface is invalid')
        reference=reference_mesh
    stage(2,'Resampling to an orthogonal isotropic grid')
    # The target grid is orthogonal even for sheared input. Do not silently
    # approximate the physical distance metric using shear column lengths.
    spacing=requested_spacing
    native_grid_sdf=False
    # Adapt only an automatically chosen spacing. Explicit user overrides fail
    # rather than silently changing their requested resolution.
    for attempt in range(50):
        try:
            target=isotropic_grid_for_mask(crop,crop_grid,spacing,max_voxels=max_voxels)
            pad=max(2,int(np.ceil(4*profile.sigma_mm/spacing))+2)
            padded_voxels=int(np.prod(np.asarray(target.shape_zyx,dtype=object)+2*pad))
            if cuda_compute is None:
                # CPU path builds the physical EDT on the cropped native grid,
                # then linearly samples that scalar field onto the isotropic
                # surface grid. The EDT implementation computes inside/outside
                # sequentially; budget 32 bytes/native voxel plus 12 bytes/target
                # voxel for the output and interpolation workspace. Do not
                # pretend an isotropic binary-mask EDT is required as well.
                if np.allclose(crop_grid.direction_xyz.T @ crop_grid.direction_xyz,np.eye(3),atol=1e-6,rtol=0):
                    source_padding=np.maximum(2,np.ceil(4*profile.sigma_mm/np.asarray(crop_grid.spacing_xyz[::-1])).astype(np.int64)+2)
                    source_padded=np.asarray(crop.shape,dtype=np.int64)+2*source_padding
                    source_estimated=int(np.prod(source_padded,dtype=object))*32
                    native_estimated=source_estimated+int(np.prod(target.shape_zyx,dtype=object))*12
                    if native_estimated<=max_working_bytes:
                        estimated=native_estimated
                        native_grid_sdf=True
                    else:
                        # If the native-grid EDT cannot fit the caller's budget,
                        # preserve the bounded legacy isotropic EDT fallback.
                        estimated=padded_voxels*64
                        native_grid_sdf=False
                else:
                    # Sheared inputs cannot use an axis-spacing EDT; retain the
                    # established orthogonal-grid binary-resampling route.
                    estimated=padded_voxels*64
                    native_grid_sdf=False
                if estimated > max_working_bytes:
                    raise ValueError('SDF working-memory estimate exceeds the configured limit')
            else:
                if padded_voxels*4 > max_working_bytes:
                    raise ValueError('CUDA SDF host output exceeds the configured host memory limit')
                cuda_compute.ensure_budget(padded_voxels*96, 'CUDA SDF')
            break
        except ValueError as exc:
            if target_spacing_mm is not None or ('limit' not in str(exc) and 'memory' not in str(exc)):
                raise
            spacing *= 1.15
    else:
        raise ValueError('Could not find an isotropic grid within the configured memory limits')
    stage(3,'Computing physical signed distance field')
    if cuda_compute is None and native_grid_sdf:
        # Important: calculate signed distances on the original physical grid
        # BEFORE isotropic resampling. Binary nearest-neighbour upsampling makes
        # voxel stair-steps part of the field and is the source of the layered
        # appearance. Interpolate the continuous distance field instead.
        native_field=build_signed_distance_field(crop,crop_grid,
            sigma_mm=profile.sigma_mm,max_working_bytes=max_working_bytes)
        source_basis=np.asarray(native_field.grid.basis_xyz,dtype=np.float64)
        inverse=np.linalg.inv(source_basis)
        matrix_xyz=inverse @ np.asarray(target.basis_xyz,dtype=np.float64)
        offset_xyz=inverse @ (np.asarray(target.origin_xyz,dtype=np.float64)-np.asarray(native_field.grid.origin_xyz,dtype=np.float64))
        permutation=np.asarray([[0,0,1],[0,1,0],[1,0,0]],dtype=np.float64)
        matrix_zyx=permutation @ matrix_xyz @ permutation
        offset_zyx=permutation @ offset_xyz
        sampled_values=ndimage.affine_transform(
            native_field.values_zyx,matrix_zyx,offset=offset_zyx,
            output_shape=target.shape_zyx,output=np.float32,order=1,
            mode='constant',cval=float(max(grid.spacing_xyz)*4),prefilter=False)
        if not (float(sampled_values.min())<0<float(sampled_values.max())):
            raise ValueError('Interpolated signed-distance field has no zero crossing; use a finer target spacing')
        field=type(native_field)(sampled_values,target,(0,0,0),profile.sigma_mm,
            int(native_field.estimated_peak_bytes)+int(sampled_values.size)*12)
        del native_field
    else:
        sampled=resample_binary_mask(crop,crop_grid,target)
        if not np.any(sampled) or np.all(sampled):
            raise ValueError('Resampling produced an empty or full target; use a finer target spacing')
        if cuda_compute is None:
            field=build_signed_distance_field(sampled,target,sigma_mm=profile.sigma_mm,max_working_bytes=max_working_bytes)
        else:
            field=cuda_compute.signed_distance(sampled,target,profile.sigma_mm,max_host_bytes=max_working_bytes)
    stage(4,'Extracting zero-level surface')
    surface=_extract(field.values_zyx,field.grid,0.0)
    if profile.mesh_iterations:
        trimesh.smoothing.filter_taubin(surface, lamb=0.5, nu=0.53, iterations=profile.mesh_iterations)
        trimesh.repair.fix_normals(surface, multibody=True)
        if not np.isfinite(surface.vertices).all() or not np.isfinite(surface.vertex_normals).all():
            raise ValueError('Mesh smoothing produced invalid geometry')
    stage(5,'Comparing against the source mask and reference surface')
    reconstructed=_sample_reference_grid(field,crop_grid,crop.shape,
        progress=lambda:stage(5, 'Comparing source-grid samples'))
    expected=crop.astype(bool,copy=False)
    intersection=int(np.count_nonzero(reconstructed & expected))
    total=int(np.count_nonzero(reconstructed))+int(np.count_nonzero(expected))
    # Labelling a large source crop requires a full int32 array per pass.
    # Do not allocate it unboundedly; topology QA remains explicitly incomplete.
    component_qa_available = cuda_compute is not None or expected.size <= min(12_000_000, max_working_bytes // 4)
    if cuda_compute is not None:
        stage(5,'Counting all source-grid components on CUDA')
        original_components,reconstructed_components=cuda_compute.component_counts(expected,reconstructed,
            progress=lambda _i:stage(5,'Counting all source-grid components on CUDA'))
    elif component_qa_available:
        original_components=int(ndimage.label(expected)[1])
        reconstructed_components=int(ndimage.label(reconstructed)[1])
    else:
        original_components = reconstructed_components = None
    # Vertex-to-vertex distance (not exact triangle distance / Hausdorff).
    d1=cKDTree(np.asarray(reference.vertices)).query(np.asarray(surface.vertices),workers=1)[0]
    d2=cKDTree(np.asarray(surface.vertices)).query(np.asarray(reference.vertices),workers=1)[0]
    raw=_mesh_report(reference); refined=_mesh_report(surface)
    warnings=[]
    if spacing > requested_spacing * 1.000001:
        warnings.append(f'Adaptive target spacing increased from {requested_spacing:.3f} to {spacing:.3f} mm to meet the configured resource limit.')
    if cuda_compute is not None:
        warnings.append('CUDA preview is experimental; final surface extraction and mesh QA run on CPU. Compare against source slices.')
    if boundary: warnings.append('Source mask touches image boundary ('+', '.join(boundary)+'); surface may include artificial caps.')
    if not component_qa_available:
        warnings.append('Source-grid component counting was skipped to limit memory; small-component preservation has not been verified.')
    if (component_qa_available and original_components != reconstructed_components) or raw['euler_number'] != refined['euler_number']:
        warnings.append('Components or topology differ from the reference; inspect small structures and source slices.')
    if profile.sigma_mm or profile.mesh_iterations: warnings.append('Smoothing can change anatomical boundaries; compare with the original mask.')
    if profile.sigma_mm > 0.8: warnings.append('Strong SDF smoothing exceeds the guide’s conservative starting range and may erase or merge small structures. Use caution and inspect the original mask.')
    if profile.mesh_iterations: warnings.append('Mask-centre Dice and component counts describe the SDF field before mesh smoothing.')
    source_volume=float(foreground*grid.voxel_volume_mm3)
    refined_volume_change=(100.0*(refined['volume_mm3']-source_volume)/source_volume
                           if refined['volume_mm3'] is not None and source_volume > 0 else None)
    report={'profile':profile.name,'sigma_mm':profile.sigma_mm,'mesh_smoothing_iterations':profile.mesh_iterations,
        'refined_vs_source_volume_change_percent':refined_volume_change,
        'source_spacing_xyz_mm':list(grid.spacing_xyz),'target_spacing_xyz_mm':list(target.spacing_xyz),
        'source_origin_lps_mm':list(grid.origin_xyz),'source_basis_xyz_mm':grid.basis_xyz.tolist(),
        'target_origin_lps_mm':list(target.origin_xyz),'target_basis_xyz_mm':target.basis_xyz.tolist(),
        'coordinate_system':'LPS mm','field_resampling_method':('native physical EDT sampled trilinearly onto isotropic grid' if native_grid_sdf else ('CUDA isotropic-mask EDT' if cuda_compute is not None else 'bounded isotropic-mask EDT fallback')),'source_voxel_count':foreground,
        'source_mask_volume_mm3':source_volume,
        'source_boundary_faces':boundary,'estimated_sdf_peak_bytes':field.estimated_peak_bytes,
        'reference_crop_voxels':int(crop.size),'reference_axis_transitions':transitions,
        'reference_reused_from_glb':reference_mesh is not None,
        'reference':raw,'refined':refined,'voxel_center_dice':2*intersection/total if total else None,
        'component_qa_available':component_qa_available,
        'compute_backend':'cuda' if cuda_compute is not None else 'cpu',
        'component_qa_backend':('cuda' if cuda_compute is not None else ('cpu' if component_qa_available else 'skipped')),
        'sdf_memory_estimate_domain':'gpu' if cuda_compute is not None else 'cpu',
        'cuda_device_name':cuda_compute.info.name if cuda_compute is not None else None,
        'source_components_6_connected':original_components,
        'reconstructed_components_6_connected':reconstructed_components,
        'symmetric_nearest_vertex_p95_mm':float(max(np.percentile(d1,95),np.percentile(d2,95))),
        'vertex_distance_note':'Symmetric nearest-vertex approximation, not exact surface Hausdorff distance.',
        'warnings':warnings,'duration_seconds':float(time.monotonic()-start)}
    stage(6,'SDF surface and QA ready')
    return SDFSurfaceResult(reference,surface,report)
