# Initial real-mask reconstruction benchmark

**Status:** exploratory engineering comparison, not clinical validation. No masks, images, patient identifiers, or GLB meshes are included in this report.

## Input and pairing caveat

The benchmark used label ID `1` from an anonymized multi-label NIfTI available in the local workspace. The anatomical name for this integer label was not available, so it is intentionally reported only as a label ID. The selected mask contains 1,664,554 voxels within an input grid of `325 × 512 × 512` in `(z,y,x)` order, with physical spacing `0.703125 × 0.703125 × 0.5 mm` in `(x,y,z)` order.

A separate anonymized brain NIfTI also exists locally, but its shape (`65 × 512 × 512`) and affine/origin/spacing differ from the multi-label segmentation NIfTI. They are **not registered or demonstrably paired**, so the brain image was not used as an intensity reference. This benchmark evaluates mask-to-surface reconstruction only; it cannot measure anatomical accuracy against source CT/MRI intensities.

## Compared options

All variants used the same source label, NIfTI affine, physical LPS grid, no decimation, no Taubin mesh passes, no volume correction, and a watertight GLB export.

- **Current binary:** `surface_method="binary"`, 22 current smoothing iterations, detail protection enabled.
- **SDF 0.0 mm:** `surface_method="sdf"`, no SDF field smoothing.
- **SDF 0.35 mm:** `surface_method="sdf"`, explicit 0.35 mm display-only SDF smoothing.

## Results (single CPU run)

| Method | Time | Vertices | Triangles | Watertight | Mesh volume | Difference vs current volume |
|---|---:|---:|---:|---|---:|---:|
| Current binary | 3.03 s | 127,340 | 254,676 | Yes | 411,305.75 mm³ | — |
| SDF, 0.0 mm | 4.17 s | 127,338 | 254,672 | Yes | 411,383.26 mm³ | +0.019% |
| SDF, 0.35 mm | 4.85 s | 127,340 | 254,676 | Yes | 411,268.28 mm³ | −0.009% |

The reported LPS bounds were identical at the precision shown for all three. Directed nearest-vertex distances from SDF vertices to the current binary mesh were p95 **0.078 mm** (SDF 0.0) and **0.047 mm** (SDF 0.35); these are vertex-neighbor approximations, not exact point-to-triangle or Hausdorff distances. The SDF memory figures are conservative working-set estimates from the pipeline, not measured process peak RSS: **352,370,304 bytes** (0.0 mm) and **404,960,256 bytes** (0.35 mm).

## Interpretation and next validation

For this input, SDF processing was slower and used more estimated working memory. Mesh counts, bounds, and volume were very close to the current method; these results do not show a measurable anatomical-accuracy advantage. The SDF remains optional.

Next, repeat with multiple labeled structures of different sizes/topologies and with a verified, geometrically matched CT/MRI volume. Compare voxel-center Dice, connected components, symmetric surface distance, volume change, runtime, and measured peak RSS; inspect each result against source slices. Keep original masks immutable and do not change defaults based solely on this single run.
