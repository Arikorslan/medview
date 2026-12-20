# Three.js organ-viewer architecture (experimental)

## Scope and status

The Three.js/WebGL path is an **independent, experimental parallel viewer** embedded in the existing PySide6 application. It does not replace or disable the existing VTK renderer. MPR, DICOM/pydicom processing, patient/study management, TotalSegmentator/MONAI workflows, clinical segmentation arrays, and the current UI remain in place.

The preview opens from **3D Slicer → Organ surfaces → Open Three.js preview · Experimental** after at least one individual organ mask has been loaded. It deliberately requires WebGL. If WebGL is unavailable, the viewport reports the failure and does not switch to the CPU renderer.

A synthetic reconstruction/cache suite exists. A real TotalSegmentator liver NIfTI has not yet been supplied or validated in the embedded desktop viewer, so this implementation is not approved as a clinical display path and VTK must remain.

## Components

| Path | Responsibility |
|---|---|
| `medview/segmentation/threejs_mesh_service.py` | NiBabel NIfTI reading, RAS→LPS geometry, binary-mask checks, optional display-grid resampling, Lewiner marching cubes, Taubin smoothing, optional quadric decimation, quality checks, GLB export, provenance and disk cache. |
| `medview/widgets/threejs_view.py` | `ThreeJSViewWidget`, `ThreeJSOrganWindow`, QWebEngine setup, diagnostic page, QWebChannel QObject bridge, asynchronous/cooperative background reconstruction, progressive one-organ-at-a-time transfer, styling/visibility/focus API. |
| `medview/widgets/threejs_asset_server.py` | Ephemeral loopback-only static server for same-origin ES-module loading and Qt's QWebChannel bootstrap; it exposes only bundled viewer assets. |
| `medview/resources/threejs/index.html` | Local page and Qt WebChannel bootstrap. |
| `medview/resources/threejs/organ_registry.js` | Per-organ Three.js scene registry for replacement, selection/isolation, bounds, styling/visibility and deterministic geometry/material disposal. |
| `medview/resources/threejs/viewer.css` | Dark anatomy-viewer UI, organ list, scene controls and renderer diagnostics presentation. |
| `medview/resources/threejs/viewer.js` | Three.js scene, GLTF loading, orbit camera, lighting/materials, selection/picking, camera presets, orientation marker, mesh disposal and WebGL diagnostics. |
| `medview/resources/threejs/vendor/three/` | Locally vendored Three.js 0.187.0 modules, OrbitControls, GLTFLoader and required utilities/license. |
| `medview/widgets/slicer3d_window.py` | Adds the experimental launch point and keeps organ selection, color, opacity, visibility, removal and surface picking linked to the existing MPR/VTK window. |
| `medview/qt_tasks.py` | Existing QThread helper used to keep NIfTI/marching-cubes/smoothing/GLB work off the GUI thread. |
| `requirements-threejs.txt` | Optional Python dependencies for this feature. Qt WebEngine and QWebChannel are provided by the supported PySide6 desktop install. |

The application build scripts already include `medview/resources`; the vendored browser modules are local and do not require a CDN at runtime. Install the optional Python requirements before packaging if the experimental viewer should be present in the build.

## Coordinate and geometry contract

The application stores MPR volumes in `(z,y,x)` array order and patient coordinates in LPS millimetres. The existing `VolumeGeometry.patient_to_voxel()` contract remains the link from patient LPS points to MPR voxels.

The new mesh service follows this explicit pipeline:

1. NiBabel reads the selected NIfTI qform/sform affine and the 3-D data in `(i,j,k) = (x,y,z)` order.
2. Spatial units are converted to millimetres. Unknown/unsupported units are recorded as a warning and interpreted as millimetres; this requires confirmation before clinical use.
3. NIfTI RAS affine coordinates are converted to DICOM/MPR LPS with `diag(-1,-1,+1)` on the spatial axes. The selected affine, units, qform/sform codes, orientation, spacing, origin and direction are retained in the GLB metadata.
4. The data array is transposed from `(x,y,z)` to the application's `(z,y,x)` order. The source binary mask is not edited; optional isotropic resampling creates a separate display-only mask.
5. Marching-cubes vertices `(z,y,x)` are reordered to voxel `(x,y,z)` indices and mapped to absolute LPS millimetres using `origin_lps + direction @ diag(spacing) @ index_xyz`.
6. A pure origin-preserving rotation maps LPS to the viewer's glTF Y-up axes: **`(LPS x,y,z) → (glTF x,y,z) = (LPS x,z,-y)`**. Thus glTF `+X = patient Left`, `+Y = Superior`, and `+Z = Anterior`. No organ is independently translated or recentered.
7. Surface picking applies the inverse rotation `(glTF x,y,z) → (LPS x,y,z) = (glTF x,-z,y)` and sends those patient LPS millimetres through QWebChannel. Existing `VolumeGeometry.patient_to_voxel()` then updates the linked MPR crosshairs.

Smoothing and the optional volume-preserving scale correction operate on display mesh vertices only. Decimation and GLB export likewise never change the source mask, original-grid affine, voxel counts, or clinical volumetry.

## Mesh service and performance safeguards

`MeshBuildOptions` bounds input voxels, optionally resamples display geometry, controls Taubin smoothing, enables bounded volume correction, and sets a target face count (default 250,000). If required decimation is unavailable or cannot meet the configured limit, the service raises an error rather than exporting an over-limit mesh. The optional requirements include SciPy, scikit-image, Trimesh, and fast-simplification.

The disk cache uses a SHA-256 key over the binary mask, patient grid (shape, spacing, origin, direction), and build options. It stores `.glb` plus JSON provenance below the user's application cache directory; cache-write failures leave the current mesh usable. No patient information is included in a web URL.

`ThreeJSViewWidget` submits one organ reconstruction at a time through `run_background_task`, reports progress, checks cancellation at service progress points, rejects stale results after replacement/removal, and sends GLB bytes only after the worker succeeds. The browser disposes geometry/materials/textures on replacement/removal and caps input mesh faces in the reconstruction service. WebGL scene loading, GLB decoding, and rendering still occur in the WebEngine renderer process and require performance testing with realistic studies.

## Qt / QWebChannel contract

Python→JavaScript commands:

- `loadOrgan(organId, name, base64Glb, color, opacity, visible, metadataJson)`
- `removeOrgan`, `setOrganVisibility`, `setOrganStyle`, `selectOrgan`, `focusOrgan`, `resetCamera`, `setCameraPreset`
- `setAxesVisible`, `setGridVisible`, `setShadowsEnabled`

JavaScript→Python reports:

- page ready, organ selection, picked patient LPS coordinates, visibility/style updates, remove request
- WebGL/renderer diagnostics, viewer errors, and mesh counts after successful GLB load

The UI provides per-organ color, opacity, visibility, selection/focus, removal, camera presets, axes/grid toggles and soft-shadow controls. The organ browser preserves its scroll position when it refreshes after visibility/style changes; it supports name search and category filtering, category-wide show/hide, and applying a shared color to all loaded structures in the selected category. Individual structure colors remain editable after a category color is applied. Categories are inferred heuristically from structure names (Spine, Bone, Vessels, Muscle & connective tissue, or Soft tissue); ambiguous/unrecognized names fall back to Soft tissue, so categories are organizational convenience rather than an anatomical classifier. Existing MPR picking is bidirectionally integrated for 3D-to-MPR surface picks; the current MPR and VTK paths remain unchanged and available.

The segmentation workspace's **Load all 3D** action snapshots the current multi-label segmentation and sends defined non-empty segments through reconstruction sequentially. Empty labels are skipped; this does not create masks or infer missing anatomy. The shared labelmap is retained for the batch and individual binary masks are materialized one at a time in the mesh worker to limit peak memory. **Show all / fit** frames surfaces already loaded; it is not a substitute for **Load all 3D**.

### UI and test coverage

Focused regression coverage includes `tests/test_threejs_scene_actions.py` (search, category filter, category coloring, group visibility, and scroll retention), `tests/test_threejs_category_classification.py` (name-based categories), `tests/test_threejs_labelmap_batch.py`, and `tests/test_3dsre_segmentation_preview.py`. Rebuild the bundled browser entry after editing its source modules with:

```bash
python scripts/threejs/build_viewer_bundle.py
python -m pytest tests/test_threejs_scene_actions.py tests/test_threejs_category_classification.py tests/test_threejs_visible_render.py tests/test_threejs_workspace.py tests/test_3dsre_segmentation_preview.py tests/test_threejs_labelmap_batch.py -q
```

## Renderer and hardware diagnostics

The WebEngine view explicitly enables WebGL and requests `powerPreference: "high-performance"`. It reports the browser user-agent/platform, WebGL and shading-language versions, renderer/vendor strings when the browser exposes `WEBGL_debug_renderer_info`, and basic GPU limits. SwiftShader, llvmpipe, software rasterizer, WARP and similar renderer strings are flagged as software-like. If renderer identity is unavailable, the UI reports that GPU acceleration is unverified. Context loss is surfaced; there is no silent CPU/software fallback.

An offscreen Qt WebEngine diagnostic run in this workspace reported Chromium GL backend `angle`, ANGLE backend `default`, GPU compositing disabled, no EGL/GLX/GBM device, and `WebGL2 blocklisted`; the viewer correctly reported WebGL context creation failure and did not substitute a CPU renderer. This is a headless Linux limitation, not a Windows/NVIDIA result. A successful WebGL context alone is **not** proof of hardware acceleration. Release validation must inspect Qt WebEngine/Chromium ANGLE diagnostics on the target Windows system and confirm the actual adapter. The requested Windows/NVIDIA RTX 4050 test has not been run in this environment.

## Dependencies and running

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-threejs.txt
python -m medview
```

PySide6 includes the Qt WebEngine and QWebChannel components in supported desktop wheels. If a platform packaging splits add-ons, ensure its matching PySide6-Addons/WebEngine package is installed. Nuitka packaging must include both the matching Qt WebEngine runtime and the vendored `medview/resources/threejs` directory.
