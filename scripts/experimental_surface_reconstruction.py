"""Controlled SDF-to-mesh experiments; production pipeline remains unchanged.

Run from the project root with PYTHONPATH=.: python scripts/experimental_surface_reconstruction.py
The defaults are the already-supplied NumPy binary mask and its exported LPS geometry.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from medview.segmentation.organ_reconstruction import PatientGrid, isotropic_grid_for_mask
from medview.segmentation.engine3d.signed_distance import build_signed_distance_field, SignedDistanceField
from medview.segmentation.engine3d.sdf_surface import (
    SDFProfile, _cropped_mask, _reference, _sample_reference_grid, _mesh_report,
)
from medview.segmentation.engine3d.sdf_export import _glb


def sample_native_field(native, target, order: int):
    """Continuous affine interpolation of an SDF onto the target physical grid."""
    inv = np.linalg.inv(native.grid.basis_xyz)
    mat_xyz = inv @ target.basis_xyz
    off_xyz = inv @ (np.asarray(target.origin_xyz) - np.asarray(native.grid.origin_xyz))
    rev = np.array([[0,0,1],[0,1,0],[1,0,0]], dtype=np.float64)
    mat_zyx = rev @ mat_xyz @ rev
    off_zyx = rev @ off_xyz
    return ndimage.affine_transform(
        native.values_zyx, mat_zyx, offset=off_zyx,
        output_shape=target.shape_zyx, output=np.float32, order=order,
        mode="constant", cval=float(max(target.spacing_xyz)*4),
        prefilter=(order > 1),
    )


def mesh_from_lewiner(field, grid):
    v, f, _, _ = marching_cubes(np.ascontiguousarray(field, dtype=np.float32),
        level=0.0, step_size=1, allow_degenerate=False, method="lewiner")
    p = v[:, ::-1].astype(np.float64) @ grid.basis_xyz.T + np.asarray(grid.origin_xyz)
    mesh = trimesh.Trimesh(vertices=p, faces=f, process=False)
    if mesh.volume < 0: mesh.invert()
    return mesh


def polydata_from_mesh(mesh):
    points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(np.asarray(mesh.vertices,dtype=np.float64),deep=True))
    cells = vtk.vtkCellArray()
    faces = np.asarray(mesh.faces,dtype=np.int64)
    cells.SetCells(len(faces), numpy_to_vtk(np.column_stack((np.full(len(faces),3,dtype=np.int64),faces)).ravel(),deep=True,array_type=vtk.VTK_ID_TYPE))
    pd=vtk.vtkPolyData(); pd.SetPoints(points); pd.SetPolys(cells); return pd


def mesh_from_flying_edges(field, grid):
    image=vtk.vtkImageData(); image.SetDimensions(*grid.shape_zyx[::-1])
    image.SetOrigin(*grid.origin_xyz); image.SetSpacing(*grid.spacing_xyz)
    direction=vtk.vtkMatrix3x3()
    for r in range(3):
        for c in range(3): direction.SetElement(r,c,float(grid.direction_xyz[r,c]))
    image.SetDirectionMatrix(direction)
    scalars=numpy_to_vtk(np.ascontiguousarray(field,dtype=np.float32).ravel(order="C"),deep=True,array_type=vtk.VTK_FLOAT)
    scalars.SetName("SDF"); image.GetPointData().SetScalars(scalars)
    fe=vtk.vtkFlyingEdges3D(); fe.SetInputData(image); fe.SetNumberOfContours(1); fe.SetValue(0,0.0)
    fe.ComputeNormalsOff(); fe.ComputeGradientsOff(); fe.ComputeScalarsOff(); fe.Update()
    pd=fe.GetOutput(); pts=vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64,copy=True)
    raw=vtk_to_numpy(pd.GetPolys().GetData()).reshape(-1,4)
    if not np.all(raw[:,0]==3): raise RuntimeError("Flying Edges emitted non-triangle cells")
    mesh=trimesh.Trimesh(vertices=pts,faces=raw[:,1:].astype(np.int64),process=False)
    if mesh.volume<0: mesh.invert()
    return mesh


def smooth_copy(mesh, passes=10):
    out=mesh.copy()
    if passes:
        trimesh.smoothing.filter_taubin(out,lamb=0.5,nu=0.53,iterations=passes)
        trimesh.repair.fix_normals(out,multibody=True)
    return out


def project_points_to_sdf(points, values, grid, iterations=4):
    """Newton-project points onto the trilinear zero set of the shared SDF."""
    pts=np.asarray(points,dtype=np.float64).copy(); origin=np.asarray(grid.origin_xyz)
    inv=np.linalg.inv(grid.basis_xyz); spacing=np.asarray(grid.spacing_xyz)
    # Physical gradients along image axes, transformed into world LPS vectors.
    gz,gy,gx=np.gradient(values.astype(np.float32,copy=False),*spacing[::-1],edge_order=1)
    for _ in range(iterations):
        ix=(inv@(pts-origin).T).T
        coords=ix[:,::-1].T
        f=ndimage.map_coordinates(values,coords,order=1,mode='nearest',prefilter=False)
        components=np.stack([ndimage.map_coordinates(g,coords,order=1,mode='nearest',prefilter=False) for g in (gx,gy,gz)],axis=1)
        grad=components@grid.direction_xyz.T
        denom=np.maximum(1e-12,np.sum(grad*grad,axis=1))
        delta=(f/denom)[:,None]*grad
        max_step=float(min(spacing)*.5)
        lengths=np.linalg.norm(delta,axis=1); scale=np.minimum(1.0,max_step/np.maximum(lengths,1e-12))
        pts-=delta*scale[:,None]
    return pts


def local_curvature_refine(mesh, values, grid, percentile=90.0):
    """Split only high-dihedral edges, and project new vertices to the same SDF."""
    edges=np.asarray(mesh.face_adjacency_edges,dtype=np.int64)
    angles=np.asarray(mesh.face_adjacency_angles,dtype=np.float64)
    if not len(edges): return mesh.copy(),0
    threshold=float(np.percentile(angles,percentile))
    selected=edges[angles>=threshold]
    edge_to_mid={}
    old=np.asarray(mesh.vertices,dtype=np.float64)
    mids=(old[selected[:,0]]+old[selected[:,1]])*.5
    mids=project_points_to_sdf(mids,values,grid)
    vertices=np.vstack((old,mids))
    for i,e in enumerate(selected): edge_to_mid[tuple(sorted(map(int,e)))]=len(old)+i
    new_faces=[]
    for face in np.asarray(mesh.faces,dtype=np.int64):
        a,b,c=map(int,face)
        mab=edge_to_mid.get(tuple(sorted((a,b)))); mbc=edge_to_mid.get(tuple(sorted((b,c)))); mca=edge_to_mid.get(tuple(sorted((c,a))))
        flags=(mab is not None,mbc is not None,mca is not None); n=sum(flags)
        if n==0: new_faces.append((a,b,c))
        elif n==1:
            if flags[0]: new_faces.extend(((a,mab,c),(mab,b,c)))
            elif flags[1]: new_faces.extend(((b,mbc,a),(mbc,c,a)))
            else: new_faces.extend(((c,mca,b),(mca,a,b)))
        elif n==2:
            if flags[0] and flags[1]: new_faces.extend(((b,mbc,mab),(a,mab,c),(mab,mbc,c)))
            elif flags[0] and flags[2]: new_faces.extend(((a,mab,mca),(mab,b,c),(mab,c,mca)))
            else: new_faces.extend(((c,mca,mbc),(a,b,mbc),(a,mbc,mca)))
        else:
            new_faces.extend(((a,mab,mca),(mab,b,mbc),(mca,mbc,c),(mab,mbc,mca)))
    refined=trimesh.Trimesh(vertices=vertices,faces=np.asarray(new_faces,dtype=np.int64),process=False)
    if refined.volume<0: refined.invert()
    return refined,int(len(selected))


def edge_topology(mesh):
    poly=polydata_from_mesh(mesh)
    counts={}
    for key, enable in (("boundary_edges","BoundaryEdgesOn"),("nonmanifold_edges","NonManifoldEdgesOn")):
        f=vtk.vtkFeatureEdges(); f.SetInputData(poly); f.FeatureEdgesOff(); f.ManifoldEdgesOff(); f.BoundaryEdgesOff(); f.NonManifoldEdgesOff()
        getattr(f,enable)(); f.Update(); counts[key]=int(f.GetOutput().GetNumberOfCells())
    return counts


def _surface_sample_polydata(mesh, count=50000, seed=17):
    pts,_=trimesh.sample.sample_surface(mesh,count,seed=seed)
    poly=vtk.vtkPolyData(); vp=vtk.vtkPoints(); vp.SetData(numpy_to_vtk(np.asarray(pts,dtype=np.float64),deep=True))
    poly.SetPoints(vp); glyph=vtk.vtkVertexGlyphFilter(); glyph.SetInputData(poly); glyph.Update()
    return glyph.GetOutput()


def directed_point_to_surface(points_poly,surface_poly):
    filt=vtk.vtkDistancePolyDataFilter(); filt.SetInputData(0,points_poly); filt.SetInputData(1,surface_poly)
    filt.SignedDistanceOff(); filt.ComputeSecondDistanceOff(); filt.Update()
    arr=filt.GetOutput(0).GetPointData().GetArray("Distance")
    if arr is None: raise RuntimeError("VTK did not return point-to-triangle distances")
    return vtk_to_numpy(arr).astype(float)


def symmetric_surface_distances(a,b):
    # Area-uniform deterministic Monte Carlo sampling; point-to-triangle distances
    # are exact for each sample, while the surface-wide percentiles are estimates.
    asamp=_surface_sample_polydata(a); bsamp=_surface_sample_polydata(b,seed=29)
    pa,pb=polydata_from_mesh(a),polydata_from_mesh(b)
    d1=directed_point_to_surface(asamp,pb); d2=directed_point_to_surface(bsamp,pa)
    both=np.concatenate((d1,d2))
    return {"average_symmetric_surface_distance_mm":float((d1.mean()+d2.mean())/2),
            "hd95_symmetric_mm":float(max(np.percentile(d1,95),np.percentile(d2,95))),
            "sampled_hausdorff_max_mm":float(max(d1.max(),d2.max())),
            "directed_mean_mm": [float(d1.mean()),float(d2.mean())],
            "directed_p95_mm": [float(np.percentile(d1,95)),float(np.percentile(d2,95))],
            "sampling_note":"Deterministic 50k points sampled uniformly by triangle area per mesh; nearest-triangle distances are exact at samples, HD95 and max are Monte Carlo surface estimates."}


def metrics(mesh, source_mask, source_grid, source_surface, sampled_field, target_grid):
    reconstructed=_sample_reference_grid(SignedDistanceField(sampled_field,target_grid,(0,0,0),0.8,0),source_grid,source_mask.shape)
    expected=source_mask.astype(bool,copy=False); inter=int(np.count_nonzero(reconstructed & expected)); denom=int(reconstructed.sum()+expected.sum())
    source_volume=float(expected.sum()*source_grid.voxel_volume_mm3)
    topo=edge_topology(mesh); comps=len(mesh.split(only_watertight=False))
    dih=np.degrees(np.asarray(mesh.face_adjacency_angles,dtype=np.float64))
    roughness={"mean_dihedral_deg":float(dih.mean()) if len(dih) else 0.0,
        "rms_dihedral_deg":float(np.sqrt(np.mean(dih*dih))) if len(dih) else 0.0,
        "p95_dihedral_deg":float(np.percentile(dih,95)) if len(dih) else 0.0,
        "edges_over_15deg_percent":float(100*np.mean(dih>15)) if len(dih) else 0.0}
    return {"dice":float(2*inter/denom) if denom else None, **roughness,
        **symmetric_surface_distances(mesh,source_surface),
        "relative_volume_difference_percent":float(100*(abs(float(mesh.volume))-source_volume)/source_volume),
        "surface_area_mm2":float(mesh.area),"mesh_volume_mm3":abs(float(mesh.volume)),
        "source_voxel_volume_mm3":source_volume,"connected_components":int(comps),
        "watertight":bool(mesh.is_watertight),"euler_number":int(mesh.euler_number),**topo,
        "vertices":int(len(mesh.vertices)),"triangles":int(len(mesh.faces)),
        "bounds_lps_mm":mesh.bounds.tolist(),
    }


def write_glb(mesh,path,name):
    Path(path).write_bytes(_glb(mesh,name,(196,76,202,255)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mask',default='/home/user/google_drive/masknew.npy.png')
    ap.add_argument('--out',default='/home/user/surface_experiments')
    ap.add_argument('--sigma-mm',type=float,default=.8)
    ap.add_argument('--target-spacing-mm',type=float,default=.586)
    ap.add_argument('--adaptive',action='store_true',help='also run curvature-guided local refinement in a separate, higher-memory experiment')
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    mask=np.asarray(np.load(args.mask)>0,dtype=np.uint8)
    grid=PatientGrid(tuple(mask.shape),(.586,.586,.8),(-149.707,-149.707,-1269.0),np.eye(3))
    crop,crop_grid=_cropped_mask(mask,grid,4*args.sigma_mm+2*args.target_spacing_mm)
    target=isotropic_grid_for_mask(crop,crop_grid,args.target_spacing_mm,max_voxels=16_000_000)
    native=build_signed_distance_field(crop,crop_grid,sigma_mm=args.sigma_mm,max_working_bytes=512_000_000)
    linear=sample_native_field(native,target,1)
    cubic=sample_native_field(native,target,3)
    def boundary_audit(field):
        planes=(field[0].ravel(),field[-1].ravel(),field[:,0].ravel(),field[:,-1].ravel(),field[:,:,0].ravel(),field[:,:,-1].ravel())
        vals=np.concatenate(planes)
        return {"min_mm":float(vals.min()),"max_mm":float(vals.max()),"zero_or_negative_samples":int(np.count_nonzero(vals<=0))}
    field_report={"source_shape_zyx":list(mask.shape),"source_spacing_xyz_mm":list(grid.spacing_xyz),
        "source_origin_lps_mm":list(grid.origin_xyz),"source_direction_xyz":grid.direction_xyz.tolist(),
        "source_voxels":int(mask.sum()),"crop_shape_zyx":list(crop.shape),"target_shape_zyx":list(target.shape_zyx),
        "target_spacing_xyz_mm":list(target.spacing_xyz),"target_origin_lps_mm":list(target.origin_xyz),
        "sigma_mm":args.sigma_mm,"native_sdf_bytes_estimate":int(native.estimated_peak_bytes),
        "linear_sdf_minmax_mm":[float(linear.min()),float(linear.max())],
        "cubic_sdf_minmax_mm":[float(cubic.min()),float(cubic.max())],
        "cubic_nonfinite_count":int((~np.isfinite(cubic)).sum()),
        "linear_boundary":boundary_audit(linear),"cubic_boundary":boundary_audit(cubic),
        "cubic_sign_difference_voxels":int(np.count_nonzero((linear<=0)!=(cubic<=0))),
        "interpolation":"linear order=1, or cubic spline order=3 with prefilter; both use identical native smoothed SDF and affine grid mapping"}
    ref=_reference(crop,crop_grid)
    variants={}; variant_fields={}
    baseline_raw=mesh_from_lewiner(linear,target)
    variants["lewiner_linear"]=smooth_copy(baseline_raw,10); variant_fields["lewiner_linear"]=linear
    if args.adaptive:
        # Isolated run: local curvature splits and SDF-projected midpoints, then
        # the same 10 Taubin passes, with no other candidate meshes in memory.
        adaptive,split_edges=local_curvature_refine(baseline_raw,linear,target,percentile=90.0)
        variants["adaptive_curvature_refine_projected"]=smooth_copy(adaptive,10)
        variant_fields["adaptive_curvature_refine_projected"]=linear
        field_report["adaptive_selected_edges"] = split_edges
    else:
        variants["lewiner_cubic"]=smooth_copy(mesh_from_lewiner(cubic,target),10); variant_fields["lewiner_cubic"]=cubic
        variants["flying_edges_linear"]=smooth_copy(mesh_from_flying_edges(linear,target),10); variant_fields["flying_edges_linear"]=linear
    report={"field_audit":field_report,"variants":{}}
    for key,mesh in variants.items():
        glb=out/f"{key}.glb"; write_glb(mesh,glb,key)
        report["variants"][key]=metrics(mesh,crop,crop_grid,ref,variant_fields[key],target)
        report["variants"][key]["glb_path"]=str(glb)
    # Baseline is the production linear/Lewiner route with 10 Taubin passes.
    report["baseline_name"]="lewiner_linear"
    report["pairwise_to_baseline"]={key:symmetric_surface_distances(mesh,variants["lewiner_linear"])
        for key,mesh in variants.items() if key!="lewiner_linear"}
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
