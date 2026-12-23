# Exact-mask SDF reconstruction diagnostic

## Inputs and geometry

- Existing mask: `/home/user/google_drive/masknew.npy.png` (NumPy binary mask; no new segmentation run)
- Shape: `(376, 512, 512)` in ZYX array order
- Physical space: LPS; XYZ spacing `(0.586, 0.586, 0.800) mm`; origin `(-149.707, -149.707, -1269.0) mm`; identity direction
- Source foreground count: 1,447,478 voxels

## Code-path audit

1. `build_signed_distance_field` receives the source mask and `PatientGrid`; it validates shape/binary values and an orthogonal direction matrix.
2. EDT sampling is `grid.spacing_xyz[::-1]`, i.e. ZYX physical spacing. The convention is negative inside and positive outside.
3. The field is smoothed with a physical Gaussian (`sigma_mm / spacing_zyx`) before resampling.
4. The native physical SDF is sampled continuously onto the isotropic target with `ndimage.affine_transform(order=1)`. Current exact-mask report confirms `native physical EDT sampled trilinearly onto isotropic grid`; the binary-resampling fallback was not used.
5. Lewiner Marching Cubes extracts level `0.0`, `step_size=1`, with vertices transformed through the grid basis and LPS origin.
6. The resulting mesh receives 10 Taubin passes for the high-quality profile. Smooth normals/material are present in the GLB; independent VTK Phong rendering still displays residual bands, so Three.js shading is not the primary cause.

## Same-mask visual stages

`/home/user/exact_mask_reconstruction_stages.png` contains four same-camera views:

1. Original binary mask surface
2. Nearest-neighbour resampled binary surface
3. SDF at 0.8 mm before mesh smoothing
4. Final SDF plus 10 Taubin passes

The raw and binary-resampled surfaces show pronounced voxel terraces. The SDF surface removes most of the block-like steps, but visible bands remain. The 10 Taubin passes make only a small visible change. This points to residual variation in the source mask boundary and/or the modest SDF bandwidth, not a binary-resampling or coordinate-axis bug in the current exact-mask path.

## SDF sigma experiment (same mask; CPU; native 0.586 mm isotropic grid)

| Sigma | Target spacing | Source-grid Dice | Approx. symmetric nearest-vertex p95 | Relative mesh volume change |
|---:|---:|---:|---:|---:|
| 0.6 mm | 0.586 mm | 0.99333 | 0.551 mm | -0.115% |
| 0.8 mm | 0.586 mm | 0.99046 | 0.665 mm | -0.179% |
| 1.0 mm | 0.586 mm | 0.98917 | 0.733 mm | -0.257% |

The 1.0 mm render softens the bands somewhat but does not remove them. These overlap/distance values are geometric QA only, not clinical/anatomical validation.

The 0.8 mm field estimated 367,944,732 bytes under the configured 512 MB CPU working budget. The EDT implementation was adjusted to avoid holding both float64 distance arrays simultaneously, allowing the exact-mask path to keep the 0.586 mm target rather than adapting to 0.674 mm.

## Artifacts

- Current high-quality GLB: `/home/user/exact_mask_conservative_sdf.glb` (0.8 mm)
- Sigma variants: `/home/user/exact_mask_sdf_0p6.glb`, `/home/user/exact_mask_sdf_1p0.glb`
- Same-mask stage comparison image: `/home/user/exact_mask_reconstruction_stages.png`
- Refreshed source archive: `/home/user/medview_full_source.zip`

Focused tests: 41 passed; `compileall` succeeded. Source segmentation labels were not modified.