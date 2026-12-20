# Staged VTK → Three.js migration plan

This is a controlled migration, not an application rewrite. Preserve the PySide6 interface, DICOM/pydicom processing, patient/study flow, TotalSegmentator/MONAI integration, original NIfTI masks, MPR and all unrelated features. Keep the existing VTK renderer and dependency until the replacement is validated against clinical source data and the complete VTK dependency audit is finished.

## Stage and acceptance ledger

| Stage | Acceptance criterion | Status in this workspace |
|---|---|---|
| 1. Independent prototype | Separate Three.js page, locally vendored engine, WebGL scene and independent mesh service; VTK remains untouched. | **Implemented in progress.** Local Three.js 0.187.0 modules, page shell, viewer code and NIfTI→GLB service are present. Synthetic GLB/cache smoke tests have passed. |
| 2. Real TotalSegmentator liver reconstruction | Use an actual liver NIfTI from a TotalSegmentator case; validate affine/units/orientation and compare mesh bounds with the source volume. | **Partially validated on real data.** The supplied TotalSegmentator 2.18.0 `total` label map identifies label 5 as liver. A liver GLB was built from the extracted binary label, round-tripped, and its LPS bounds differed from the source voxel-boundary bounds by at most 0.063 mm. A matching CT/MPR comparison remains pending. |
| 3. Smooth GLB display | Verify smooth normals, face limit, material/color/opacity, absolute patient-space placement, cache hit and GLB reload. | **Synthetic gates pass; real-data liver mesh smoke passes.** The liver mesh is watertight, has no mesh warnings, respects the 250,000-face cap, and reloads from GLB with matching LPS bounds. Display against the matching CT is still pending. |
| 4. PySide6 embedding | Open the independent viewer in the actual application via Qt WebEngine; verify packaged local HTML/JS/Three.js assets. | **Embedded widget/page and WebChannel readiness smoke-tested offscreen.** Qt page and loopback-served modules load; WebGL2 is blocklisted in this headless Linux environment, so the renderer reports failure. Real desktop rendering remains pending. |
| 5. Multiple organs | Load individual TotalSegmentator organs progressively, retain each shared-grid transform, style/show/hide/replace/remove and dispose resources. | **Synthetic prototype tests pass; partial real-data reconstruction smoke passes.** Three labels from one shared grid produced valid independent meshes. Loading them together in the viewer and validating study alignment remain pending. |
| 6. QWebChannel | Verify all Python→JS commands and JS→Python selection/style/visibility/error/renderer reports in an embedded run. | **Bridge implemented; page-ready and renderer-diagnostic reports smoke-tested.** Full organ interaction against real data and the packaged desktop remains pending. |
| 7. MPR/segmentation integration | Pick a 3D surface point and confirm the linked MPR crosshair maps to the same LPS location; verify existing segmentations and clinical masks are unchanged. | **Wired to the existing patient-LPS/MPR mapping; needs end-to-end validation against the matching CT/MPR volume.** |
| 8. Coordinate/performance validation | Compare with the old VTK view on the same input, test bounds, camera/picking, memory, load latency and repeated load/unload. Verify Windows Chromium/ANGLE uses the NVIDIA RTX 4050 hardware path. | **Not complete.** Real NIfTI mesh smoke tests do not replace same-study VTK/MPR comparison or Windows/NVIDIA hardware validation. |
| 9. Remove VTK from 3D subsystem | Complete repository-wide VTK-use audit, prove no remaining required VTK consumers, pass replacement tests and packaging validation, then remove only the 3D subsystem's VTK dependency. | **Not started. VTK is intentionally retained.** |

## Supplied real-data candidate: partial smoke test

The user-supplied `segmentations.nii` was verified as a NIfTI-1, 3-D `uint8` multi-label volume. Its NIfTI array shape is `(512, 512, 325)` (XYZ); the mesh service's ZYX view is `(325, 512, 512)`. It has coded qform/sform (`code=1` for both), millimetre units, axis codes LPS, spacing XYZ `(0.703125, 0.703125, 0.5)` mm, LPS origin `(-190.6484375, -308.6484375, -586.5)` mm, and identity LPS direction. The volume contains 47 values including background (46 observed nonzero label IDs). Its voxels exactly match the supplied NPZ `volume` after converting NIfTI XYZ to NPZ ZYX order.

For a real-data mesh smoke test, labels were extracted transiently as binary masks (`volume == label_id`) and passed through the normal GLB builder with default mesh options. The combined multi-label file was not passed as one organ: the per-organ builder expects one foreground value. The [official TotalSegmentator 2.18.0 `total` mapping](https://raw.githubusercontent.com/wasserth/TotalSegmentator/v2.18.0/totalsegmentator/map_to_binary.py) assigns label 5 to liver, 117 to costal cartilages, and 115 to right rib 12, consistent with the NPZ's reported task/version. These are expected class names, not independent anatomical validation.

| Label ID | Source voxels | GLB vertices | GLB faces | Watertight | Mesh warnings |
|---:|---:|---:|---:|---|---|
| 5 | 3,178,564 | 125,006 | 250,000 (configured cap) | Yes | None |
| 117 | 58,895 | 30,495 | 60,970 | Yes | None |
| 115 | 1,212 | 1,174 | 2,340 | Yes | None |

The label-5 GLB was separately reloaded and its transformed LPS bounds agreed with the generated mesh. The mesh bounds were within 0.063 mm of the binary source label's outer voxel-boundary box (the default reconstruction smooths the display mesh). This confirms NIfTI parsing, patient-grid construction, binary-label extraction, and GLB generation on the supplied data; it does **not** independently confirm anatomy, alignment to the original CT/MPR, viewer interaction, or hardware rendering.

Drive searches found a brain NIfTI, but its shape and affine do not match this segmentation. Other CT archives are candidates only, not verified matches. One abdominal CT ZIP (133,280,763 bytes) exceeds the connector's 100 MiB download limit and could not be inspected. The matching CT/DICOM and Windows/NVIDIA RTX 4050 test remain outstanding. VTK remains in place.

## Required test gates before VTK removal

1. Locate and verify the matching original CT/DICOM or trusted MPR geometry reference. The official version-specific label map identifies the expected classes, but anatomy and same-study alignment still need confirmation. Do not use a synthetic mask to sign off clinical alignment.
2. Run reconstruction and record the NIfTI qform/sform, selected affine, units, LPS origin/spacing/direction, source voxel count, mesh bounds, topology warnings, GLB face/vertex counts and cache behavior.
3. Display the generated GLB inside the actual MedView PySide6 window. Confirm the organ is in the correct patient-space position and orientation relative to the same CT/MPR volume and the VTK comparison view.
4. Pick the mesh in the Three.js viewport. Verify JavaScript reports the expected LPS point and the existing `VolumeGeometry.patient_to_voxel()` maps the linked MPR crosshairs to the corresponding voxel within a documented tolerance.
5. Exercise multiple organs from one segmentation grid; change per-organ style/opacity/visibility, isolate, focus, replace and remove. Repeat load/unload/replacement cycles while monitoring WebEngine and Python memory and checking that resources are disposed.
6. Test realistic mask size and polygon count. Verify mesh generation runs in a worker, cancellation/stale-result behavior is correct, cache reuse works, and the configured face limit is enforced.
7. Compare the new and old renderers using the exact same source input where practical. Document any deliberate differences caused by display-only smoothing/resampling; clinical masks and volumetry must remain identical.
8. On Windows, inspect Qt WebEngine/Chromium ANGLE logs and WebGL renderer data. Confirm the active adapter is the NVIDIA RTX 4050 and not SwiftShader, WARP, llvmpipe or another software renderer. If acceleration fails, report it and do not silently fall back.
9. Search all application modules, build scripts, plugins, tests and optional workflows for VTK imports and runtime use. Preserve any VTK feature outside the 3D-organ subsystem. Remove VTK from packaging only when the full audit and targeted tests pass.

## Test coverage

The embedded Three.js path now takes each organ's prepared `display_mask_zyx` and `display_grid`, the same payload used by the VTK organ view, rather than reopening its source path and bypassing CT-grid alignment, clipping, or display preprocessing. This also prevents accidentally treating an existing multi-label source as an individual organ. Source masks remain unchanged. This is a code-level correction, not a substitute for same-study visual validation.

`tests/test_threejs_mesh_service.py` covers NiBabel affine conversion, anisotropic spacing/non-zero patient-space origin, mask immutability, display-only isotropic resampling, GLB round-trip bounds, cache metadata, shared-grid multi-organ offsets, malformed masks and decimation limits. `tests/test_threejs_browser_glb.py` loads the generated assets through the locally vendored Three.js `GLTFLoader` and exercises organ styling/opacity, visibility, isolation/selection, shared-grid bounds, replacement, repeated add/remove and geometry disposal in a headless WebEngine page. `tests/test_threejs_asset_server.py` checks same-origin asset/module serving and traversal rejection. `tests/test_threejs_embedded_view.py` checks actual Qt WebEngine page/WebChannel readiness and renderer diagnostics without asserting a GPU is available. `tests/test_threejs_widget_integration.py` verifies the existing slicer can launch/reuse the separate viewer. Existing `tests/test_3d_organ_workflow.py` covers linked patient-LPS/MPR picking for the current application workflow. Synthetic/offscreen tests validate deterministic contracts only; together with the partial data-only smoke test above, they do not replace full same-study TotalSegmentator/CT integration or the target Windows hardware test.

Run the independent reconstruction suite with:

```bash
PYTHONPATH=. pytest -q \
  tests/test_threejs_mesh_service.py \
  tests/test_threejs_asset_server.py \
  tests/test_threejs_browser_glb.py \
  tests/test_threejs_embedded_view.py \
  tests/test_threejs_widget_integration.py
```

The full suite passed **189 tests with 28 warnings** (`PYTHONPATH=.:ai_service pytest -q`, 2m47s) immediately before the prepared-display-mask integration change. After that change, the five focused Three.js test files passed **12 tests**, including a regression test for existing multi-label source paths. A passing synthetic/offscreen suite is necessary but insufficient for stages 2, 4, 7 and 8. Do not describe the migration as complete or remove VTK until those real-data and target-hardware gates pass.
