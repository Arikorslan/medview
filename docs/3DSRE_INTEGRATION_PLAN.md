# 3DSRE: repository analysis and staged integration plan

## Scope and safety

3DSRE is an experimental visualization/reconstruction subsystem, not a clinical diagnostic or surgical-planning device. Keep original image/segmentation data independent from derived meshes. Do not remove existing DICOM, MPR, AI, segmentation, VTK or CPU paths during staged migration. A geometrically matching grid does not prove patient or study identity or clinical alignment.

## Existing architecture and reusable components

- **DICOM:** `medview/dicom_loader.py` loads pydicom studies/frames; `series_model.py` organizes studies. `volume_preparation.py` constructs `PreparedVolume`, preserves the source images, and handles irregular grids and resampling. Reuse these, rather than add a second volume manager.
- **Spatial geometry:** `mpr/volume_geometry.py` maps ZYX array indices and XYZ voxel steps to patient LPS millimetres; it handles measured slice steps and shear. `segmentation/organ_reconstruction.py` provides `PatientGrid`, affine/grid validation, physical bounds and display-only resampling. Source images with irregular spacing must go through validated existing volume preparation; do not assume Slice Thickness equals slice spacing.
- **Segmentation:** `segmentation_model.py` tracks multi-label/manual segmentations, while `segmentation/io/nifti_io.py`, `nrrd_io.py` and `dicom_seg.py` already implement medical IO. `segmentation_dialog.py` integrates import/export, labels, and AI. `ai_service` runs TotalSegmentator/MONAI jobs. Existing `engine/mask_manager.py` is only a small helper, not a standalone registry.
- **Three.js proof-of-concept:** `segmentation/threejs_mesh_service.py` uses NiBabel, marching cubes, Trimesh, Gaussian scalar-field smoothing, optional decimation and GLB. Coordinates transform LPS `(x,y,z)` to glTF Y-up `(x,z,-y)` without per-organ recentering. `resources/threejs` contains local Three.js assets and `widgets/threejs_view.py` embeds the page with WebChannel, progressive background tasks and diagnostics. These are experimental and not a validated same-study skull viewer.
- **VTK:** The render/surface implementation is concentrated in `widgets/volume_view.py`, used by `slicer3d_window.py` and `standalone_3d_popup.py`; other workflows can depend on it. Retain it until a full audit and acceptance gates pass. The new 3DSRE registry/GLB mesh path does not import VTK.

## Dependencies and compatibility

Core requirements include PySide6, pydicom, NumPy and highdicom. `requirements-threejs.txt` adds NiBabel, SciPy, scikit-image, Trimesh and fast-simplification. SimpleITK is required for existing NRRD support; it is not in the core requirements and must be installed separately. Three.js and its companion modules are locally bundled. WebEngine/WebGL behavior and GPU drivers require testing on the actual target Windows system. Open3D is not needed for this foundation. DICOM-SEG is already supported by existing application IO; integration into the new registry is future work.

## Implementation sequence and current status

1. **Phase 1 foundation, started:** `segmentation/engine3d/registry.py` imports individual NIfTI and NRRD labels, owns a read-only binary snapshot, records source geometry/provenance, supports explicit multi-label selection, compares an optional reference grid, and associates/removes derived meshes. It does not yet integrate with the GUI, AI job lifecycle, DICOM-SEG, individual styling, or persistent project storage. Geometry comparison is not proof of a shared study. NIfTI qform/sform corner displacement, uncoded transforms and unknown units are reported; this registry blocks ambiguous inputs unless explicitly acknowledged.
2. **Phase 2 foundation, started:** The registry calls the existing VTK-independent mesh service. Its default disables global volume-preserving scaling and automatic face-count decimation; smoothing remains configurable. A caller-supplied profile requesting global volume-correction scaling is rejected. Processing must run in a worker when called from the GUI. This is not yet the complete modular pipeline: independent component analysis, robust topology/deviation metrics, profile-specific validation, and full provenance/export contracts remain to be implemented. The mesh service now records and warns about foreground on source-image boundaries; its padding can produce artificial caps and must not be taken as complete anatomy. The new registry also rejects decimation that turns a previously closed or consistently wound mesh into an open or inconsistently wound one. This does not by itself prove topology preservation or acceptable surface deviation.
3. **Abdominal organs first (user-directed):** Start with separate liver and spleen labels, with matching original CT/DICOM and study provenance required for an alignment or anatomical sign-off. Export and round-trip GLB, inspect field-of-view boundaries and processing deviations, then validate the embedded Three.js viewer on target hardware. The supplied multi-label case is usable for data-only reconstruction, but its liver and spleen both touch the scan's z-max boundary and are potentially truncated.

   The Segmentation workspace now has an experimental **Add active segment to Three.js** icon. It snapshots the active mask in a worker, uses the prepared volume's patient-LPS grid, and adds or replaces that segment in a separate Three.js window. Repeat for other segments. Reconstruction is asynchronous with strict topology-regression checking and no decimation/global volume correction by default. It is a snapshot, not live synchronization, and its geometry reflects the current workspace mask; this does not independently verify the original AI mask's alignment. Mesh warnings are displayed in the organ list. A change of source volume closes this preview so studies are not mixed. The existing VTK views remain available.

   Asynchronous GLB loads now use per-organ tokens: superseded or removed parse results are disposed rather than replacing newer meshes or reappearing. Pending style/visibility changes carry into the completed load. Viewer removal also cancels queued Python mesh work. Cache reuse verifies the GLB's stored SHA-256 digest and regenerates corrupt files; unique temporary names avoid same-process writer collisions. These checks address lifecycle and file integrity, not anatomical accuracy.
4. Build the multi-organ workspace incrementally; defer claims about clipping, measurements and MPR synchronization until each feature and its coordinate handling are tested. Skull reconstruction remains a later case requiring a verified skull mask and corresponding CT; do not label a threshold bone surface as a TotalSegmentator skull mask. Keep diagnostic measurements explicitly distinct from clinical measurements.
5. Add a full VTK dependency audit, performance/packaging review, target-GPU testing and regression gates before considering VTK removal.

## Current real-data limitations

`/home/user/google_drive/segmentations.nii` is a verified 46-foreground-label TotalSegmentator map but contains zero voxels with TotalSegmentator 2.18.0 `total` skull label 91; it is not the head CT study. The available JHU head CT and converted DICOM have a threshold-based bone surface, not a TotalSegmentator skull mask. A same-study skull proof of concept has therefore not been completed. The sandbox's headless WebEngine cannot establish target-GPU rendering.

## Tests

`tests/test_3dsre_foundation.py` exercises NIfTI/NRRD import, explicit label selection, preserved source data, grid mismatch rejection, qform/sform conflict detection, and synthetic patient-space GLB construction. Existing `test_threejs_mesh_service.py` and `test_organ_reconstruction.py` cover affine conversion, resampling, GLB round-trip and related geometry. These tests do not establish anatomical or clinical validity.

### Smooth surfaces and screen-fitted windows

The segmentation toolbar's **Add organ to Three.js** action builds an independent
GLB surface from the active mask (smoothing level 8, no default face reduction),
with explicit smooth vertex normals. It does not edit the mask; smoothing is for
visualization and can move anatomical boundaries. Select another segment and use
the action again to add it to the same viewer. In the Three.js viewport, drag to
rotate, right-drag to pan, and use the wheel to zoom. The four-panel slicer remains
the existing VTK/CPU view; it is not the Three.js viewer. The slicer and Three.js
window fit to the available screen initially; wide slicer/3D control rows can be
scrolled horizontally, and the slicer side panel scrolls vertically. On small
screens maximize a panel as needed. The CPU fallback is lower resolution and is
not equivalent to GPU surface rendering.

Offscreen UI and mesh/GLB tests do not prove that Qt WebEngine, WebGL, VTK, or
interactive rendering work on a target Windows GPU. Check renderer errors and
verify interaction, real CT alignment, and anatomy on the target workstation.
Boundary-touching masks can still yield artificial caps after smoothing.

### Viewer handoff and slice interaction follow-up

The `mesh prepared` status confirms reconstruction only. The viewer now fetches
GLBs through an unguessable, in-memory, loopback-only asset URL rather than sending
the full base64 mesh through QWebChannel. A separate `loaded in viewer` status is
sent only after JavaScript parses and installs the scene; a timeout reports if no
acknowledgment arrives. This narrows the blank-screen investigation but is not a
proof of rendered pixels or target GPU compatibility. URLs are revoked on organ
replacement/removal and cleared on shutdown.

Segmentation crosshair drag refreshes are coalesced, the scaled slice image is
reused for cursor/pan repaints, and labels absent from a multi-label plane are
skipped. These do not change masks or slice-overlay composition. Offscreen tests
check output equality and event coalescing, not real workstation responsiveness.

### Three.js page startup follow-up

If the page remains at "Starting WebGL" and "viewer page did not become ready",
the module never completed initialization; a GLB-ready message only establishes
that reconstruction succeeded. The asset server now sends explicit JavaScript
MIME types regardless of Windows file associations. Viewer and vendored addon
imports use relative URLs rather than Chromium import maps, and a classic-script
bootstrap displays module-load and startup errors even if the viewer module
fails before executing. These changes address plausible startup failures; the
specific cause on any given Windows machine still requires a target check.

A headless QtWebEngine software-WebGL test exercised the complete pipeline from
a synthetic mask to visible pixels and a changed camera view. The supplied
TotalSegmentator spleen mask was also reconstructed and visibly rendered in the
same software-WebGL environment. These checks are not Windows GPU, CT alignment,
or clinical validation. See the onscreen status badge and error details if the
Windows viewer still fails to initialize.

### Bundled viewer startup

Some Windows Qt WebEngine installations remained stuck before the ES module graph
started. The production viewer now loads a prebuilt classic JavaScript bundle
(`viewer.bundle.js`) instead of requiring the browser to fetch and link the
separate Three.js ES modules. Runtime does not require Node or internet access.
Rebuild after changing viewer sources with `python scripts/threejs/build_viewer_bundle.py`
(Node/npx required for rebuilding only); the manifest test catches stale bundles.
The on-page bootstrap reports a missing bundle or startup timeout. This removes a
potential failure mode, but does not prove why a particular Windows installation
failed. Test on that machine before claiming the fault is fixed.

Release packaging must retain `medview/resources/threejs/vendor/three/build/`:
this is vendored runtime source, not disposable build output. Earlier source
archives incorrectly excluded all directories named `build`, omitting
`three.module.js` and `three.core.js` and preventing their viewer modules from
starting. Verify extracted archives, not only the development workspace.

### Per-organ display smoothing

Every loaded Three.js organ card has a Surface smoothing slider (0–30 Gaussian smoothing levels; active-segment previews start at 8). Release the slider to regenerate
that organ's derived mesh in a worker from its source mask/grid, not from the
previously smoothed mesh. The previous surface stays visible during rebuilding;
replaced or removed in-flight requests do not overwrite newer ones. Color,
opacity, visibility, camera orientation and other organs are retained. A 0-pass
surface is a useful baseline, not a promise of anatomical truth.

The UI shows 95th-percentile per-vertex movement in mm relative to the unsmoothed
Marching Cubes surface, before any optional decimation. This is not a measure
of clinical or anatomical accuracy. It also warns for large movement or volume
change and preserves boundary-truncation warnings. All smoothing is visualization
only; review the original segmentation against the CT/MR slices and use validated
source-mask workflows for measurements. Smoothing may erase thin structures or
move boundaries. Source masks are not modified. Rebuild the bundled browser app
using `python scripts/threejs/build_viewer_bundle.py` after editing viewer source.

### Three.js anatomical navigation

The separate Three.js viewer provides anterior, posterior, left, right, superior
and inferior presets, plus perspective/orthographic projection, reset/fit,
rotation, pan and zoom buttons. Mouse drag rotates, right-drag pans, and the
wheel zooms. A click selects a surface point; dragging does not select a point.
Presets are views *from* the named side, with patient left/right markers (not
screen-left/screen-right). Orthographic projection avoids perspective size
distortion; neither projection changes an organ's physical coordinates.

All surface roots remain in the shared source LPS millimetre space, transformed
only by the fixed LPS→glTF axis mapping documented above; navigation moves the
camera, not organs relative to one another. This maintains alignment only when
the source segmentations truly share a correct reference; it cannot establish
patient identity or register mismatched segmentations. The viewer surfaces NIfTI
geometry warnings, but source verification remains essential. Smoothing changes
the displayed surface and should be compared with the original mask; scan-edge
caps can make truncated organs appear closed. Rendering and measurements are not
clinically validated. Check against the matched CT/MPR and known landmarks on the
target Windows hardware before relying on anatomical position.

### Display smoothing update
The slider reconstructs a 0.5 isosurface from a Gaussian-filtered copy of the
mask (sigma 0–3 mm along source-grid axes); level 0 is unsmoothed. The original
mask and patient-space affine are unchanged. Under a sheared affine the filter is
not isotropic in patient space. The reported 95th percentile is an approximate
one-way nearest-original-vertex distance, not a vertex displacement or clinical
accuracy measure. Smoothing may change topology or remove small features; a
topology change is flagged. Image-boundary caps cannot restore missing anatomy.

### Guide-driven SDF pipeline — work in progress

Milestone 1 reuses `PatientGrid`, full-affine LPS transforms, bounded
near-isotropic grid creation and nearest-neighbour resampling. New geometry
regressions cover anisotropic oblique grids, shear, landmarks, field of view,
source preservation and voxel limit. A voxel count limit is not a complete byte
estimate, and irregular DICOM frames require the existing per-frame preparation
path, not a fabricated uniform grid.

Milestone 2 foundation: `engine3d/signed_distance.py` builds a padded,
positive-inside centre-distance field in mm, with optional Gaussian sigma in mm
and a working-memory estimate. It explicitly rejects nonorthogonal grids:
SciPy's EDT sampling cannot encode shear; resample to an orthogonal grid first.
Padding is reflected in the returned grid origin. These are centre distances,
not exact distances to a continuous boundary. The SDF is now wired into an
experimental zero-level extractor and an opt-in Three.js profile; the default
viewer path retains the prior binary Gaussian reconstruction. The field array is a derived mutable buffer (needed by
scikit-image); the source mask remains untouched.

Still required: zero-level extraction and reference mesh comparisons, thin
feature and topology preservation checks, conservative refinement, traceable
reports, comparison UI, profiles, resource/cancellation integration and real
matched-CT validation. No claim of clinical accuracy or completed acceptance.


### Guide-driven SDF extraction and export — experimental

`engine3d/sdf_surface.py` produces a raw source-grid reference surface plus an
SDF-derived surface in LPS mm. The source is cropped with exterior margin, the
display grid is orthogonal/isotropic, and reconstruction uses Lewiner marching
cubes with zero level and full padded-grid affine. Preview/high/ultra profiles
use 0.2/0.5/0.7 mm SDF sigma and 0/8/12 Taubin iterations respectively. These are test
settings, not anatomy-specific clinical recommendations. The adaptive spacing
policy caps upsampling at 3× along the coarsest input axis; an explicit override
is available and the target grid has a voxel guard. Nearest-neighbour resampling
can alter small features, including with zero sigma.

The report compares source-centre classifications (Dice and 6-connected
components), mesh Euler number, watertightness, bounding box, area and volume,
and symmetric nearest-vertex p95 distance. The last is not an exact triangle
surface distance or Hausdorff metric; Dice is sampled only within the original
image domain and is not a clinical measure. The SDF estimate does not cover
all allocations used by resampling, meshes, connected-component QA or KD-trees.
Cancellation is checked between stages, not during native library calls. The
source-boundary warning remains mandatory, and the original mask is unchanged.

`engine3d/sdf_export.py` writes separate named reference and refined GLBs and
commits the JSON manifest last; source metadata is provided by the caller and
must not be fabricated. GLBs use the existing LPS→Y-up mapping in millimetres;
external glTF applications may interpret the values as metres. Each pair has a
unique filename; a crash can leave orphan meshes but not a manifest advertising
a half-written pair. Real independent GLB-viewer, Windows hardware, matched CT,
and landmark verification remain outstanding. The viewer now provides an opt-in profile selector and a switch between the
refined and original-mask surfaces. Both surfaces occupy the same patient-space
coordinates; the viewer also offers an optional translucent overlay. The SDF path
runs in the existing worker but does not yet use the existing GLB disk cache or
provide a GUI export button.

For the supplied liver segmentation, a 1.0-mm target and high profile (0.5-mm
sigma) gave voxel-centre Dice 0.9867 and symmetric nearest-vertex p95 0.758 mm;
the original had z-max contact and the result is potentially capped. This one
example is not a clinical acceptance threshold or proof of anatomic accuracy.


### SDF viewer integration — current stage

The per-organ Reconstruction menu keeps Current smoothing as the default and
adds SDF preview/high/ultra. The worker retains the previous mesh until the new
GLB parses successfully, discards stale results, and cancellation is checked at
stage boundaries. Comparison switches between original and refined geometry
without moving either one. The UI reports target spacing, SDF sigma, mesh passes,
duration, field-centre Dice, approximate vertex distance and warnings. Field Dice
and field component counts are measured *before* the optional Taubin mesh pass;
they are not a measurement of the final mesh. The approximate vertex distance
is measured on final versus reference vertices.

The viewer now uses an SDF estimated-working-memory limit of 48 MB and a 1-million
voxel target-grid limit; these do not bound total process or GPU memory. An
automatic target is made coarser when necessary, and the UI reports the actual
spacing and warning. No downsampled grid restores missing source detail. In the
software-WebGL test using the supplied liver, high quality selected 1.33 mm due
to this limit, field Dice was about 0.988, and final vertex p95 about 0.98 mm.
The resulting image still showed visible steps; do not describe this stage as a
solved smoothness pipeline. The scan-boundary cap, matched-CT validation,
individual vessel/lesion safety tests, native Windows GPU testing, side-by-side
comparison, GUI export/report, and SDF cache remain open.


### Explicit SDF smoothing control

Each SDF organ card now has an SDF sigma slider from 0–3 mm, rebuilding from the
original snapshot in the background. Selecting a profile resets sigma to that
profile's suggested starting value. Sigma above 0.8 mm is deliberately marked
strong and warns that anatomical features may be lost or merged. It is not a
clinical recommendation. The UI shows field Dice (before Taubin), final
nearest-vertex distance, and final mesh volume relative to the original voxel
mask (not a clinical volume measurement); volume is unavailable for meshes that
are not watertight or winding-consistent. A failed or cancelled rebuild retains
the previous GLB pair and previous slider value. Preprocessing input validation
works in chunks to avoid multiple full-volume temporary arrays.

Repeated real-liver tests initially exhausted the available memory at the old
128 MB field estimate. The current 48 MB estimate and 1-million-voxel cap allow
the tested profile change and subsequent sigma change to complete in the local
software-WebGL environment, but are not a total-process memory guarantee. At
sigma 2.5 mm the supplied liver rendered visibly smoother; the target grid was
coarsened to 2.02 mm, its field Dice was approximately 0.977, and the approximate
final symmetric vertex p95 distance was 2.03 mm. A topology-change warning and
the z-max artificial-cap warning were present. This is a visual/accuracy
trade-off, not a validation or recommended setting, and target Windows hardware
and matched CT still require checks. Do not imply that the cap or altered
structures represent recovered anatomy.


### Original-mask overlay and large-mesh memory work

The viewer can overlay the original segmentation surface in translucent cyan
x-ray style over the SDF-refined surface. Both GLBs retain their original LPS to
Y-up mapping. The cyan surface uses depth testing off so structures behind the
refined surface are also visible; apparent overlap/opacity is a visual aid, not
a quantitative distance or evidence of registration. It can be disabled or
switched to the original surface alone. Overlay picking is disabled so a click
still refers to the refined surface; it adds GPU memory and can be slow on some
hardware. Overlay loading is invalidated on mesh replacement or removal, and
existing color/opacity controls do not recolor the overlay.

A large-liver software-WebGL test exposed high transient memory from building a
full-resolution reference and a performance stall with a full-mesh wireframe.
The grid-bounds calculation now uses axis reductions rather than three arrays of
foreground indices. Lewiner output is retained without a redundant global mesh
processing pass, with finite/index/normal checks and orientation handling.
Tests cover watertightness, winding, non-degenerate faces and separate components
under reflected geometry. Source-grid connected-component counting is skipped
with an explicit warning when its full label array would exceed its conservative
budget. Euler comparison is still reported; skipping component QA means feature
preservation is not established. This and the SDF estimate are not total-process
or GPU memory limits. A translucent solid overlay replaced the impractical
wireframe. The supplied liver completed a profile build, a 2.5-mm rebuild and an
overlay load in local software WebGL; Windows hardware still requires testing.

### Rendering, memory and source-integrity audit

See `THREEJS_SDF_RENDER_MEMORY_AUDIT.md` for the measured local run, limits and
remaining gates. The viewer now rejects an SDF update if available component
or Euler checks detect a topology change. The earlier 2.5-mm example above is
historical: it is now rejected for the supplied liver, and the last accepted
surface remains displayed. This check cannot prove the absence of anatomical
changes, especially when component counting is skipped.

Full-resolution reference work now has separate crop-voxel and transition
complexity limits; source-grid comparison runs in slabs. Reference GLBs are
reused only when a source-instance token and a hash of mask and geometry match.
Viewer shutdown drops source/derived references; native in-flight work still
needs to reach a cancellation checkpoint. The tested process consumed more
than 1 GB main-process RSS, so neither the field budget nor these guards should
be represented as a total-memory guarantee. Windows and matched-CT validation
remain pending.
