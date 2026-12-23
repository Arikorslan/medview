# Matched-mask isotropic SDF spacing sweep

**Status:** exploratory, one anonymized brain-extraction mask; not clinical validation. See [`MESH_MATCHED_CT_MASK_BENCHMARK.md`](MESH_MATCHED_CT_MASK_BENCHMARK.md) for dataset provenance, affine checks, reader overlap, licensing, and native-grid surface comparison.

## Setup

The input was manual reader 2's binary brain-extraction mask, aligned to the anonymized CT with source spacing approximately `0.4492 × 0.4492 × 2.5 mm`. The active SDF surface pipeline resampled each cropped mask to an explicitly selected orthogonal isotropic spacing, computed a physical-distance field, and sampled the result back on the source grid for mask Dice. SDF mesh smoothing was `0` or `0.35 mm`; no mesh-space Taubin iterations were used. Each timing is a single CPU run in this workspace. Peak memory is the code's conservative SDF working-set estimate, not measured process RSS.

| Target grid | Sigma | Time | Voxel-centre Dice | Approx. symmetric vertex p95 | Mesh volume change vs mask | SDF estimated bytes | Triangles | Source/rebuilt components |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.833 mm | 0.00 mm | 4.24 s | 0.996228 | 0.712 mm | −0.0178% | 333,025,280 | 282,532 | 1 / 1 |
| 0.833 mm | 0.35 mm | 4.50 s | 0.996436 | 0.680 mm | −0.0237% | 356,759,040 | 282,490 | 1 / 1 |
| 1.00 mm | 0.00 mm | 3.86 s | 0.995690 | 0.752 mm | −0.0474% | 196,819,200 | 196,288 | 1 / 1 |
| 1.00 mm | 0.35 mm | 4.16 s | 0.995764 | 0.743 mm | −0.0490% | 213,610,752 | 196,284 | 1 / 1 |
| 1.25 mm | 0.00 mm | 2.79 s | 0.995104 | 0.851 mm | −0.0036% | 103,216,896 | 125,304 | 1 / 1 |

All output meshes were watertight and winding-consistent. Approximate symmetric nearest-vertex distances are not exact point-to-triangle Hausdorff distances. Higher target spacing reduces memory and triangle count, but this one case also shows a modest Dice/surface-distance trade-off. Adding `0.35 mm` sigma changed the measures only modestly; it did not establish a general quality advantage.

The unsmoothed reference mesh had Euler number `−34`. Refined Euler numbers varied with target spacing/sigma (`−16` at 0.833/0, `0` at 0.833/0.35, `−4` at 1.0/0, `−2` at 1.0/0.35, and `0` at 1.25/0), while the 6-connected component count remained 1. Thus component count was preserved, but finer topology changed. The pipeline correctly emits a topology warning; these differences require slice inspection rather than being called harmless.

## UI profile behavior found during the benchmark

The existing CPU viewer adapter is more resource-limited (`max_working_bytes=48 MB`, `max_voxels=1 million`) than this controlled sweep and automatically coarsens the target grid. Running its actual `preview` profile on this matched mask failed closed with:

> SDF update rejected: detected topology or component change even at zero smoothing; the previous surface was retained.

This occurs although the direct 0.833–1.25 mm sweep retained one 6-connected component; the adapter also treats Euler-number differences as a hard rejection. Therefore the favorable Dice values above do **not** mean the current UI accepted/displayed these candidates. The current UI keeps the prior surface on failure, which is safe but prevents the user from inspecting this real-mask SDF comparison.

## Visual review aid

`/home/user/benchmark_sdf_spacing_overlay.png` is a temporary local diagnostic generated from the matched CT at 0.833 mm. It overlays manual reader boundaries (green) and source-grid SDF reconstructions (magenta; orange denotes disagreement) in axial, coronal, and sagittal views. The CT has 2.5 mm source slice spacing; the more interpolated display grid is not additional anatomical resolution. The image is deliberately outside the source tree/ZIP because it derives from a CC BY-NC dataset.

## Engineering decision

Do not promote these settings to the default. The next change should separate **component-count loss** from **Euler/topology difference**, keep the default fail-closed behavior, and add an explicit advanced user choice to load a candidate when QA confirms component counts and the user accepts a topology warning. The source mask must remain immutable, the candidate must never replace the existing surface without user action, and the comparison panel should show the QA metrics and warnings before accepting the result. An optional topology-acceptance setting belongs to the reconstruction API only. It must remain opt-in, retain the original mask, record consent and QA warnings in output metadata, and never silently replace source data. Automated policy tests cover default rejection, equal verified component counts, changed counts, and unavailable QA.

The exact original reader-2 NIfTI was recovered from `/home/user/brain_ct_skull_demo/JHU_HeadCT_MedView_Bundle.zip` (its nested `source/01.tar.xz` MD5 matched JHU's published `a1e57f5cb684fc238d32a019bec456ad`) and unpacked outside the MedView source tree. This is the JHU research repository dataset, **not TCIA**. The reader-2 mask and CT are from the same archive; existing benchmark documentation verifies their geometry match.

After adding the advanced opt-in, the actual CPU viewer adapter was rerun on this mask. With the override off, `preview` rejected at 5.35 s and retained the prior surface. With the override on, it returned a watertight 52,436-face candidate in 3.22 s. The adapter coarsened target spacing to `1.928 mm` to respect its 48 MB SDF working-field budget; source-grid field Dice was `0.99211`, approximate symmetric nearest-vertex p95 `1.321 mm`, and six-connected components remained `1 → 1`. Euler number changed `−34 → 0`, and the warning was included in the returned asset metadata. Source mask hash was unchanged in both calls.

This confirms the opt-in plumbing operates on the real matched brain mask, but does not prove the surface is anatomically more accurate or visually preferable. It also differs from the controlled 0.833–1.25 mm sweep, because the viewer CPU profile uses a much coarser resource-limited grid. Inspect against CT slices, and run matched non-brain/bone datasets before changing defaults.
