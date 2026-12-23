# Bone display-smoothing profile check

**Status:** exploratory mask-to-surface engineering check only. It is not clinical validation and does not establish anatomical accuracy.

## Input and limits

Used local multilabel NIfTI `segmentations.nii`, TotalSegmentator class ID 31 (`vertebrae_L1`), with source spacing approximately `0.7031 × 0.7031 × 0.5 mm`. The available matching CT/MRI was not present, so no image-to-mask alignment or anatomical boundary assessment was possible. The source was a generated segmentation, not independently reviewed ground truth. TotalSegmentator's published class map identifies ID 31 as L1: https://github.com/StanfordMIMI/TotalSegmentatorV2.

The full source grid was passed to the mesh service; the segmentation array was not modified. Each smoothing build starts from that same immutable mask. CPU times below are single runs. Mesh displacement is the service's nearest-original-vertex approximation, not exact point-to-triangle Hausdorff distance.

## Current UI-level smoothing profile comparison

| UI choice | Slider | Approx. field sigma | Taubin passes | Time | Faces | Watertight | Mesh volume change vs raw | Approx. displacement p95 / max | 6-connected field components |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Raw | 0 | 0 mm | 0 | 1.22 s | 83,718 | Yes | 0.000% | 0 / 0 mm | 1 → 1 |
| Gentle detail | 8 | 0.133 mm | 32 | 1.15 s | 83,714 | Yes | +0.127% | 0.211 / 0.385 mm | 1 → 1 |
| Balanced | 16 | 0.267 mm | 64 | 1.27 s | 83,714 | Yes | +0.207% | 0.252 / 0.409 mm | 1 → 1 |
| More de-staircasing | 22 | 0.367 mm | 88 | 1.45 s | 83,714 | Yes | +0.169% | 0.292 / 0.473 mm | 1 → 1 |

All smoothed candidates emitted an Euler/topology-difference warning, although the sampled display field retained one six-connected component. Euler-number changes can reflect holes/handles not captured by component counts; component counts also cannot prove preservation of every local detail. The pipeline now computes and displays this component QA for binary smoothing when the cropped ROI is at most 8 million voxels; it warns on changed counts but does not silently block an explicitly selected level. A separate synthetic regression confirms a merge from two to one is reported while the selected setting is still applied. Volume changes were small in this one run, but small volume change does not prove local boundary preservation. The geometric displacement increases across this sample, while volume response is not strictly monotonic.

## Second matched bone-component check

I downloaded CT-ORG test case 1 as a second individual CT/label pair from the same public rehost. Shapes and affines matched exactly; spacing was `0.675781 × 0.675781 × 5.0 mm`. The selected non-boundary six-connected bone component (internal ID 5, not an anatomical substructure name) contained 584 voxels. All three smoothed candidates remained watertight with field components `1 → 1`.

| UI choice | Approx. displacement p95 / max | Mesh volume change | QA note |
|---|---:|---:|---|
| Gentle detail (8/30) | 0.504 / 1.175 mm | +1.119% | — |
| Balanced (16/30) | 0.639 / 1.118 mm | +2.432% | Viewer warns that display volume changed >2% |
| More de-staircasing (22/30) | 0.982 / 1.298 mm | +2.184% | Viewer warns that display volume changed >2% |

`/home/user/ct_org_benchmark/ctorg_case1/bone_smoothing_slice_overlay.png` shows matched CT, source label contour (green), and mesh intersections for the four settings in axial/coronal/sagittal. In this small component the outline differences are localized and modest; high anisotropy remains evident. This supports keeping the gentle level as the first option rather than choosing a stronger default, but two cases/components are still far too few to establish tissue-wide safety.

## Interpretation and next steps

The gentle preset's measured surface movement is submillimetric and volume change is about 0.13% for the earlier L1 mask. This demonstrates that the existing display-only controls can make bounded changes on this one mask; it does **not** show that the render looks less blocky, that L1 anatomy is more accurate, or that bone details are clinically preserved. Inspect aligned source slices and use paired, reviewed bone masks before selecting a default. Also test thin cortical features, small processes, scan-boundary cases, and soft-tissue structures.

## Matched CT-ORG bone-component check

To evaluate severe anisotropy on paired CT and labels, I selected CT-ORG test case 0, whose image and label NIfTIs had identical `512 × 512 × 75` shape and identical affine. The source spacing was `0.703125 × 0.703125 × 5.0 mm`. The single combined bone class was extracted, and a non-boundary six-connected bone component (1,879 voxels; internal component ID 23, not an anatomical substructure name) was used to keep this first test bounded. Its CT intensities ranged from approximately `−18` to `737 HU`. The CT-ORG paper states that bone masks in the 21-case test set were manually refined after automatic initialization; it is still a research label, not independent clinical ground truth.

At slider level 8, the original equal-neighbor Taubin weights moved this anisotropic component by about `1.435 mm` approximate p95 and changed mesh volume by `+0.765%`. Inverse-physical-edge-length weighting on the same raw mesh reduced that Taubin-only displacement to `0.571 mm` p95 (`1.376 mm` max) and reduced volume change to `+0.614%`. This motivated changing the display mesh smoother to inverse-edge-length weighting by default. On the complete UI level-8 build (including the `0.133 mm` scalar-field blur), the component stayed watertight and kept one six-connected field component; displacement p95 was `0.567 mm`, maximum `1.150 mm`, and mesh volume increased `0.614%`. Higher settings moved it more: level 16 p95 `0.678 mm`, volume `+1.311%`; level 22 p95 `0.953 mm`, volume `+1.523%`. These are mask-to-surface geometry measures, not visual ratings or evidence of preserved anatomical edges.

`/home/user/ct_org_benchmark/ctorg_case0/bone_smoothing_slice_overlay.png` is a diagnostic overlay of axial, coronal and sagittal source CT/mask slices through this component. Green marks the original label boundary; other colors are intersections of the raw/gentle/balanced/strong meshes. In these views the smoothed intersections visibly round some stair-step corners while staying near the original contour; higher levels move the outline farther. This is one small component and one windowed CT display, not a whole-skeleton or clinical assessment. The panel documents exactly where display geometry differs from the immutable source boundary.

The source files were obtained as an individual case from a public rehost of the TCIA CT-ORG dataset (the official TCIA collection advertises a 16.9 GB Aspera package). The paired files and derived overlay are kept outside the MedView source tree at `/home/user/ct_org_benchmark/ctorg_case0/`; they are not packaged with MedView. Dataset attribution/license: Rister et al., *CT-ORG: A Dataset of CT Volumes With Multiple Organ Segmentations*, TCIA, DOI `10.7937/tcia.2019.tt7f4v7o`, CC BY 3.0. The test-set annotation characteristics are described in the paper: https://doi.org/10.1038/s41597-020-00715-8. The rehost used for this small pair is https://huggingface.co/datasets/MedOtter/ct-org.

A synthetic anisotropic-mesh regression test now compares equal and inverse-edge-length Taubin weighting and verifies lower displacement and volume change for the latter. The preset controls were exercised in the embedded viewer integration test: clicking **Gentle detail** requested level 8 and left the source mask unchanged. Binary extraction remains the default; SDF remains opt-in.
