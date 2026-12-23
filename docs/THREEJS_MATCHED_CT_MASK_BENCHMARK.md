# Matched CT and brain-mask reconstruction comparison

**Status:** exploratory geometric validation; not clinical validation. This report contains no CT slices, masks, meshes, or patient-identifying information.

## Dataset and geometry verification

Used the local JHU head-CT demo source archive described in `brain_ct_skull_demo/README.md`: one anonymized CT NIfTI plus its automated brain mask and two manual-reader masks. The supplied local README identifies the source as the JHU head CT research dataset and records a **CC BY-NC 4.0** license; do not redistribute these images/masks or use them commercially without separate permission.

All four NIfTIs have shape `512 × 512 × 65` (x,y,z), spacing approximately `0.44921875 × 0.44921875 × 2.5 mm`, and matching physical affines. The automated mask's affine matched the CT exactly; the manual masks differed at most `0.0001221 mm` at their stored affine entries. The CT range was −1024 to 2957, consistent with scaled CT values. Thus the images and masks are geometrically paired; this is materially stronger than the earlier unrelated CT/mask files.

Mask counts and overlap:

| Mask | Foreground voxels | Six-connected components | Physical volume |
|---|---:|---:|---:|
| Automated brain mask | 2,419,195 | 35 | 1,220,468.67 mm³ |
| Manual reader 1 | 2,413,255 | 1 | 1,217,472.26 mm³ |
| Manual reader 2 | 2,386,969 | 1 | 1,204,212.14 mm³ |

Voxel Dice was 0.99118 (automated vs reader 1), 0.98879 (automated vs reader 2), and 0.98956 (reader 1 vs reader 2). These are brain-extraction masks, not lesion contours or a healthy-anatomy reference. The source README also cautions that the cohort contains intracerebral/intraventricular hemorrhage research cases.

## Surface methods compared

Reconstruction used the manual reader 2 mask on its own native patient-space grid (`(z,y,x) = 65 × 512 × 512`; spacing `(x,y,z) ≈ 0.4492 × 0.4492 × 2.5 mm`). Meshes were built after cropping to the mask region while retaining the source affine. No decimation, volume correction, or Taubin mesh passes were used, except the explicit UI slider setting below (which does 88 Taubin iterations by current UI mapping).

- **Raw mask reference:** binary Marching Cubes, no Gaussian smoothing.
- **Guarded initial default:** binary smoothing set to the viewer's initial `22` iterations with `detail_protection=True`.
- **Explicit slider 22:** the actual deliberate-slider path (`detail_protection=False`, sigma cap `0.5 mm`, 88 Taubin iterations).
- **SDF 0.35:** opt-in physical-space SDF with explicit `0.35 mm` sigma.

## One-run CPU results

| Method | Time | Vertices | Triangles | Watertight | Volume | Volume delta vs raw reference |
|---|---:|---:|---:|---|---:|---:|
| Raw mask reference | 4.10 s | 228,085 | 456,238 | Yes | 1,204,072.01 mm³ | — |
| Guarded initial default | 9.06 s | 228,085 | 456,238 | Yes | 1,204,072.01 mm³ | 0.000% |
| Explicit slider 22 | 6.87 s | 227,521 | 455,042 | Yes | 1,204,162.76 mm³ | +0.0075% |
| SDF sigma 0.35 mm | 7.55 s | 227,741 | 455,482 | Yes | 1,203,300.28 mm³ | −0.0641% |

The guarded initial default **rejected the requested field smoothing** after detecting a topology change and returned the unsmoothed reference mesh. The UI's explicit slider path disables this automatic guard and honored the selected level; its metadata warned that topology changed/differed and required slice inspection. The source mask remained unchanged in every case.

Approximate symmetric nearest-vertex p95 distances to the reader-2 raw reference were:

- Explicit slider 22: **0.644 mm**; maximum paired nearest-vertex distance **1.708 mm**.
- SDF sigma 0.35 mm: **0.760 mm**; maximum paired nearest-vertex distance **1.425 mm**.

Reader 1 versus reader 2 had a p95 of **1.271 mm**. Its maximum was **20 mm**, dominated by reader 1 touching the inferior `z-min` image boundary and therefore having an artificial/truncated cap. These are vertex-neighbor approximations, not exact point-to-triangle Hausdorff distances. The SDF estimated working-set requirement was **504,890,880 bytes** (about 481.6 MiB); this is a conservative estimate, not measured peak RSS.

## Interpretation

On this matched thick-slice CT example, both deliberate smoothing choices changed most of the surface less than the inter-reader p95 discrepancy, while remaining watertight and changing volume by less than 0.1%. That is encouraging for bounded display refinement, but does not establish superior anatomical accuracy. The SDF cost more time and estimated memory than raw extraction. The initial detail guard did suppress the initial/default smoothing request; this is now explicitly documented rather than treated as a quality win. The UI's deliberate slider path did apply the requested level and reported topology warnings.

The dataset has 2.5 mm through-plane spacing. Submillimetre-looking output does not create new through-plane anatomy. The mask at the inferior scan boundary is truncated, so any cap there is an acquisition/label boundary, not a validated anatomical termination. Do not use these meshes for volumetry or diagnosis.

## Reproducibility and next validation

The numeric run used CPU-only single executions in this workspace; no RTX 4050 timing or peak-RSS measurement is claimed. The CT and masks are not included in the source ZIP. Before adopting defaults, repeat with multiple organs and anisotropy patterns, run repeated warm/cold timings, measure process peak RSS, and use exact mesh-to-triangle distances or a validated surface-distance implementation. Inspect aligned source slices at areas of greatest disagreement, especially truncated boundaries. Preserve original masks and retain the binary method as a selectable reference.
