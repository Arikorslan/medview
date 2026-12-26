# Three.js segmentation surface preview

The Segmentation workspace has an on-demand **3D Preview** action for the active segment, plus a dropdown option to preview all segments currently marked visible. Each segment is reconstructed as a display-only GLB in a background task and shown as a separately toggleable Three.js object hosted by Qt WebEngine. The surface-export dialog also supports GLB output with MedView geometry/provenance sidecar metadata.

If the 3D view already contains surfaces, a new preview asks whether to add the
new surfaces to the current scene or replace the scene. Adding a segment already
present in the scene updates that surface instead of duplicating it. This only
changes the 3D display; the source segmentation labelmap is unchanged.

## Install

```bash
python -m pip install -r requirements-3d.txt
```

This installs MedView's existing mesh-reconstruction dependencies plus the PySide6 WebEngine/WebChannel add-ons. Three.js 0.160.1 and its required controls/GLTF modules are vendored under `medview/segmentation/rendering/threejs/vendor`; the viewer makes no CDN request at runtime.

## Coordinate and data contract

- `SegmentationModel.labels` remains the source of truth. Reconstruction operates on a worker-owned active-label snapshot and does not alter labels or masks.
- MedView's `PatientGrid` maps voxel `(x,y,z)` to patient LPS millimetres. The existing mesh pipeline exports GLB in the documented glTF Y-up frame `(LPS_x, LPS_z, -LPS_y)`.
- Surface picks are converted back to LPS and then to voxel coordinates through the volume geometry; the three MPR sliders and crosshair are updated together.
- Mesh reconstruction, smoothing and GLB generation run off the GUI thread. The preview is a visual derivative and is not for diagnosis, treatment planning, or clinical measurement without separate validation.

## Runtime notes

- WebGL support and a working graphics driver are required. The viewer reports a renderer error if WebGL cannot be created.
- Reconstruction progress is shown only after the user explicitly selects 3D Preview and is non-modal. Users can continue in 2D; if the segmentation changes during reconstruction, the stale preview is discarded instead of displaying a potentially torn result.
- If the SDF working-memory budget is exceeded, preview generation retries with a binary surface on the same display grid and retains the configured Taubin mesh-smoothing passes. It does not raise the memory limit or modify the source labels; inspect the display surface against the original mask.
- GLB preview files are temporary cache artifacts removed when the preview window closes.
- Mesh-file export (including VTK format where enabled) is separate from rendering. MedView does not use VTK for the 3D viewer.
