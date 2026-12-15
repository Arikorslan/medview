# MedView GUI Package (Developer Notes)

This folder contains the desktop viewer application (PySide6).

## Key modules

- `main_window.py` — main window, menus/toolbars, docks/tabs, DICOM loading, tool propagation, PACS actions, AI service menu.
- `viewport.py` — 2D DICOM viewport (QGraphicsView): rendering, W/L, pan/zoom, slice scroll, measurements.
- `dicom_loader.py` — DICOM parsing/loading and pixel/frame handling.
- `series_model.py` — Patient/Study/Series organization.
- `widgets/` — UI panels/dialogs (MPR workstation, segmentation dialog, PACS dialog, etc.).
- `mpr/` — MPR geometry/engine/reconstruction logic.
- `segmentation/` — segmentation data structures, algorithms, IO.
- `ai/` — GUI-side integration with local AI service (client/process manager/volume export).

## When adding features

- Global UI action/menu/toolbar: `main_window.py`
- 2D view interaction: `viewport.py`
- MPR behavior: `widgets/mpr_workstation.py` + `mpr/*`
- Segmentation behavior: `widgets/segmentation_dialog.py` + `segmentation/*`
- AI workflow: `ai/*` and `ai_service/*` (separate process)

See the full docs:
- [Developer Guide](../docs/DEVELOPER_GUIDE.md)
- [AI Service Guide](../docs/AI_SERVICE.md)
- [Setup Guide](../docs/SETUP_ENVIRONMENT.md)
