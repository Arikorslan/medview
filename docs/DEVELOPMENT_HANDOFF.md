# MedView development handoff

## Canonical project

`/home/user/medview` is the user's current working source, taken from the most recent uploaded `medview.zip.png` archive. Treat this tree as the canonical baseline. Do not restore or merge older workspace copies/archives unless explicitly requested.

## Product scope

- Preserve TotalSegmentator, editable multi-label masks, 2D MPR, and both slice and 3D brush editing.
- The segmentation workspace offers an on-demand Three.js surface preview for the active label or currently visible segments, with per-segment visibility toggles.
- GLB reconstruction/export is a display derivative; source segmentation labels remain authoritative.
- Surface picks and MPR crosshair coordinates are synchronized in physical LPS space.
- Three.js is used for in-app 3D rendering. Do not reintroduce VTK as a renderer. VTK file export is separate from rendering.
- Keep preview/reconstruction work off the UI thread and reject stale output if the source segmentation changes.

## Key implementation files

- `medview/widgets/segmentation_dialog.py` — segmentation UI, Three.js preview actions, GLB export, source-mask protection.
- `medview/segmentation/mesh_reconstruction.py` — `MeshBuildOptions`, `preview_mesh_options` (adaptive isotropic spacing/SDF sigma/Taubin profile), GLB reconstruction, quality diagnostics and cache.
- `medview/segmentation/organ_reconstruction.py` — patient-space grids and physical-grid helpers.
- `medview/segmentation/rendering/threejs_view.py` and `threejs_coordinates.py` — Qt WebEngine host, local GLB loading and LPS/scene mapping.
- `medview/segmentation/rendering/threejs/` — Three.js HTML viewer and vendored, licensed JS modules; keep it offline-capable.
- `requirements-3d.txt` — optional WebEngine/Three.js preview requirements.
- `docs/THREEJS_SURFACE_PREVIEW.md` — installation and coordinate contract.

## Development checks

Run from the project root:

```bash
python -m py_compile $(find medview -name '*.py' -type f)
PYTHONPATH=. pytest -q --disable-warnings --maxfail=1
```

The latest baseline archive passed compile checks and tests: 233 passed, 1 skipped, 28 warnings. Re-run tests after each development change. Actual WebGL display needs verification on a machine with a working graphics context; headless sandbox runs cannot confirm the rendered appearance.

## Reference material

The mesh/SDF implementation and its QA metadata are the source of truth for reconstruction behavior. Compare displayed surfaces against 2D masks and retain physical-unit displacement/topology warnings. Never interpret visual smoothness as anatomical accuracy or modify source masks while generating display meshes. Curated workflow guides and prior exact-mask/surface experiments are retained under `docs/engineering/` to inform future reconstruction work; old source archives and duplicated uploads are not authoritative.
