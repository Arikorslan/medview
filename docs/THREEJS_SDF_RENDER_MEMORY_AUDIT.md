# Three.js SDF rendering and memory audit

Status: experimental visualization, not clinical validation. This documents one local software-rendered test, not a guarantee for other studies or GPUs.

## Test performed

- Supplied 46-label segmentation, liver label 5; ZYX shape `(325, 512, 512)`. A matching CT was not available.
- Local Linux Qt WebEngine with Chromium WebGL 2 and Mesa llvmpipe software rendering; **not** the user's Windows GPU.
- Loaded the legacy surface, selected SDF high quality, set sigma to 1.0 mm, enabled the original-surface overlay, rotated the camera, and requested 2.5 mm to exercise the topology safeguard.
- Verified WebGL context, three mesh-loaded callbacks, and changes in sampled viewport pixels after reconstruction, overlay and camera movement. The screenshot was captured from the Qt WebEngine viewer.
- The source mask SHA-256 fingerprint was unchanged. Source LPS origin and basis in the report matched the input grid. This does **not** verify patient identity or CT registration.

## Results and limits

- The 1.0-mm sigma test used an automatically coarsened **2.023-mm isotropic target** because of the field budget. It reported pre-Taubin field-centre Dice 0.9814 and approximate symmetric nearest-vertex p95 distance 1.57 mm. These are engineering comparisons, not clinical thresholds, exact surface Hausdorff measurements, or proof of anatomical fidelity.
- Raw and refined meshes had the same Euler number in that test. Source component counting was **skipped to limit memory**, so preservation of individual small components was not verified. An unchanged Euler number does not prove topology or small-feature preservation.
- The 2.5-mm update was rejected because available checks detected an Euler topology change; the 1.0-mm surface and slider value remained in place. The guard cannot detect every loss of anatomical detail.
- The source mask touches the z-max image boundary. Its surface may include an artificial cap and cannot reconstruct anatomy beyond the scan.
- Sampled peak main-process RSS was approximately **1.15 GB**; sampled summed process-tree RSS approximately **1.36 GB**. Sampling may miss peaks and summing processes can double-count shared pages. Results vary with platform, allocator, application state and study. The 48 MB SDF field estimate is **not** a total-process or GPU memory cap. Earlier runs under memory pressure were terminated. More work and Windows hardware measurements are required before calling overall memory use good or bounded.

## Safeguards implemented

- Reference crop size and axis-transition complexity limits before building the full-resolution reference. Exceeding a limit stops the reconstruction rather than silently simplifying the anatomy. These are workload guards, not exact RAM estimates.
- Bounded input validation, field budget, and source-grid comparison in slabs. Component QA is explicitly marked unavailable when its budget is exceeded.
- Reference GLB reuse only when the per-source token and a fingerprint of mask bytes, dtype, shape and complete patient grid match. The GLB stores float32 positions, so reuse can introduce float32 rounding.
- A writable input mask is copied in the worker before fingerprinting and reconstruction; this adds memory. Callers should provide stable snapshots.
- Detected component-count or Euler differences reject the SDF viewer update; the previous confirmed surface remains visible. These checks cannot detect every topology or anatomical change.
- On shutdown, source and derived-asset dictionaries are cleared and the local asset server is closed. A cancelled native operation may continue until the next cooperative stage boundary. On Linux/glibc, workers also try to return unused heap pages; this is not a Windows memory-management claim.

## Still required

Matched CT/MPR and landmark checks, actual Windows GPU and low-memory testing, independent GLB-viewer verification, comparison on varied organs and thin structures, persistent QA/export UI, and repeated whole-application regression on target hardware. Do not remove VTK on the basis of this test.


## Regression test run

On this Linux environment, the 74-test focused reconstruction/viewer set
passed. An initial whole-application run timed out after reporting one failure;
the suspected test passed in isolation. A second whole-application run using
`pytest -q -x` completed with **253 passed, 28 warnings**. These are software
regressions, not clinical validation, and they do not replace Windows testing.
