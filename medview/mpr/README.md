# `medview.mpr` (MPR geometry/engine)

This package contains the data/geometry/reconstruction logic behind MPR views.

## Key modules

- `volume_geometry.py` — builds DICOM-derived volume geometry (spacing/origin/directions/orientation mapping).
- `mpr_engine.py` — extracts/reslices MPR slices/planes from volume data.
- `mpr_controller.py` — MPR state/controller helpers.
- `resampling.py` — resampling utilities.
- `navigation/` — crosshair/plane/orientation managers.
- `reconstruction/` — standard/oblique/slab/curved reconstruction helpers.
- `measurements/` — MPR measurement primitives.

## Important

- Geometry is the source of truth for patient-space mapping.
- Volume arrays use `(z, y, x)` order.
- If view labels/orientation look wrong for non-axial acquisitions, debug `volume_geometry.py` and the UI label mapping in `widgets/mpr_workstation.py` / `widgets/segmentation_dialog.py`.

## Testing

Use real DICOM series (including non-axial acquisitions) for validation. Synthetic smoke tests are useful but not sufficient for orientation correctness.

See `../../DEVELOPER_GUIDE.md`.
