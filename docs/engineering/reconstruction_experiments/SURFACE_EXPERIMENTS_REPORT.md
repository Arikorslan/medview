# Residual terracing experiment report

## Decision

**No alternative is promoted to production. Keep the current Lewiner + linear-interpolation pipeline as the baseline.** Flying Edges is geometrically equivalent on this field; cubic interpolation makes very small distance improvements but slightly increases the mesh dihedral roughness; curvature-guided local refinement adds 30% triangles while providing no meaningful reduction in terracing. The visual comparison still shows residual bands for every candidate. Acceptance criterion 1 (measurable reduction in terracing without relying on more smoothing) has not been demonstrated by these alternatives. The existing production code was not replaced.

## Input and controls

All runs used the exact existing binary mask `/home/user/google_drive/masknew.npy.png`; no inference was rerun and no labels were changed.

- Array shape/order: `(376, 512, 512)` ZYX
- Source physical geometry: LPS; XYZ spacing `(0.586, 0.586, 0.800) mm`; origin `(-149.707, -149.707, -1269.0) mm`; identity direction
- Foreground: 1,447,478 voxels
- Baseline target grid: `0.586 mm` isotropic; cropped target dimensions `(151, 205, 247)` ZYX; target LPS origin `(-95.209, -78.801, -1058.493) mm`
- Shared SDF sigma: `0.8 mm`; shared zero isovalue; Lewiner step size 1; 10 Taubin passes where specified
- Source masks, origin/direction, target origin, target spacing, and extraction isovalue were held fixed across interpolation/extractor comparisons.

## Phase 1 — SDF audit

- EDT samples distances using `spacing_xyz[::-1]`, matching NumPy ZYX order; signs are negative inside and positive outside.
- Native physical SDF is stored in float32 after sequential float64 EDT calculations; current estimated peak budget for the field is about 276 MB, plus interpolation output/workspace. The earlier 0.674 mm fallback is no longer needed for this case.
- The production field uses the native physical SDF, Gaussian smoothing before resampling, then continuous affine interpolation with `order=1`. The binary-resampling fallback was not used.
- Cubic interpolation was tested on the same already-smoothed native SDF with `order=3` and spline prefiltering. No non-finite values occurred. Cubic and linear signs differed at 1,144 of 7,645,885 target samples (~0.015%); topology remained unchanged.
- Linear/cubic target-grid boundary values were strictly positive (minimum about `0.3786 mm`), with zero non-positive boundary samples. Thus the positive constant boundary fill did not touch the zero-level surface in this crop.
- Surface extraction uses the zero-level SDF, step size 1, and the full grid basis/origin. LPS geometry and the ZYX-to-XYZ conversion are consistent.

## Quantitative results

Distances below compare each candidate to the original binary-mask reference surface. HD95/ASSD use deterministic, area-uniform 50,000-point samples per surface and exact point-to-triangle queries; they are Monte Carlo estimates of surface-wide percentiles, not exhaustive Hausdorff calculations. `Relative volume` is relative to source voxel volume.

| Candidate | Dice | ASSD mm | HD95 mm | Rel. volume | Area mm² | Components | Boundary / non-manifold edges | Vertices / triangles | Mean / p95 dihedral |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: Lewiner + linear | 0.990455 | 0.173586 | 0.530538 | -0.17885% | 38,100.859 | 1 | 0 / 0 | 155,062 / 310,120 | 3.493° / 10.729° |
| Cubic + Lewiner | 0.990525 | 0.170096 | 0.521694 | -0.16887% | 38,171.993 | 1 | 0 / 0 | 155,128 / 310,252 | 3.633° / 11.227° |
| Flying Edges + linear | 0.990455 | 0.173772 | 0.530543 | -0.17885% | 38,100.859 | 1 | 0 / 0 | 155,062 / 310,120 | 3.493° / 10.729° |
| Local curvature refinement + SDF-projected new vertices | 0.990455 | 0.174010 | 0.529449 | -0.17984% | 38,107.751 | 1 | 0 / 0 | 201,580 / 403,156 | 4.377° / 13.079° |

All meshes were watertight, Euler number 2, and had no boundary or non-manifold edges. Thin-lesion preservation cannot be certified from these global metrics; this mask has one connected component and no separately labeled lesion set for a lesion-level test.

### Pairwise extraction differences

- **Flying Edges vs Lewiner on the identical linear SDF:** pairwise sampled HD95 `0.000023 mm`, average symmetric distance `0.000006 mm`, same vertex/triangle counts, area difference under `0.001 mm²`. This is effectively the same surface; Flying Edges does not remove terraces.
- **Cubic vs linear interpolation:** pairwise sampled HD95 `0.0161 mm`; metrics against the mask improve slightly, but mean and p95 dihedral angles increase. The visual image does not show a meaningful terrace reduction, so cubic is not selected.
- **Adaptive refinement:** split 46,518 high-dihedral edges and projected the new midpoints to the same SDF. It raised triangle count by ~30%; HD95 improved by only `0.0011 mm`, ASSD worsened slightly, Dice was unchanged, and dihedral roughness increased. This is tessellation growth, not a demonstrated continuity improvement; reject it.

### Smoothing-bias control

On the same mask and target spacing, the SDF sigma sweep gave:

| Sigma | Dice | Approx. nearest-vertex p95 to original surface | Relative volume |
|---:|---:|---:|---:|
| 0.6 mm | 0.993327 | 0.551 mm | -0.115% |
| 0.8 mm | 0.990455 | 0.665 mm | -0.179% |
| 1.0 mm | 0.989171 | 0.733 mm | -0.257% |

The 1.0 mm view softens the bands somewhat but does not eliminate them and moves the surface farther from the original. These are display-geometric checks, not evidence of anatomical or clinical validity.

## Phase 3 — refinement and visual review

`visual_comparison.png` uses a shared camera, camera orientation, zoom, lighting, material and render resolution for baseline, cubic, Flying Edges and local-refinement GLBs. The algorithm variants remain visibly very similar; local refinement does not smooth the bands. `sigma_comparison.png` uses identical rendering settings for the 0.6, 0.8 and 1.0 mm variants.

The raw-mask/resampled-binary/SDF/final stage image is `/home/user/exact_mask_reconstruction_stages.png`. It shows that the binary surfaces are strongly terraced and continuous SDF reconstruction reduces those steps, but residual slice-scale bands remain. The remaining bands are not caused by choosing Lewiner rather than Flying Edges, nor by accidentally resizing the binary mask in the tested baseline path.

## Artifacts

- Full metrics: `report.json` and `../surface_experiments_adaptive/report.json`
- Same-camera algorithm comparison: `visual_comparison.png`
- Same-camera SDF sigma comparison: `sigma_comparison.png`
- GLBs: `lewiner_linear.glb`, `lewiner_cubic.glb`, `flying_edges_linear.glb`, and `../surface_experiments_adaptive/adaptive_curvature_refine_projected.glb`
- Reproducible experimental script: `/home/user/medview/scripts/experimental_surface_reconstruction.py`
- Production implementation remains unchanged; variants are experimental outputs only.

## Validation limit

The numerical and visual comparisons are reproducible engineering checks against the supplied mask. They do not establish clinical accuracy, and no candidate met the requirement to measurably remove residual terracing while demonstrating thin-structure preservation. Keep the baseline pending a better validated reconstruction method or an approved structure-specific review.