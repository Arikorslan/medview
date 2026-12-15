# `medview.ai` (GUI-side AI integration)

This package connects the Qt GUI to the **local AI service** (`ai_service/`) without blocking the UI.

## Files

- `client.py` — blocking HTTP client for the local AI service (`/health`, `/system`, `/models`, `/jobs`). Call only from worker threads.
- `service_manager.py` — starts/stops the local FastAPI service via `QProcess`; prefers `MEDVIEW_AI_PYTHON` / local `.venv-ai`.
- `volume_export.py` — exports the current series volume to AI-friendly files (`.npz` or `.nii.gz`) plus a geometry manifest JSON.

## Design rules

- Never call network/model operations on the Qt GUI thread.
- Keep geometry explicit (`shape_zyx`, spacing/origin/direction, source UIDs).
- Treat AI output as a candidate mask; import only when shape matches expected volume.
- Service is local-only by default (`127.0.0.1`).

## Extending

- New service endpoint: update `client.py` and the corresponding GUI workflow.
- New export format/preprocessing: update `volume_export.py` and the AI service input handling.
- New model UI controls: `medview/widgets/segmentation_dialog.py` (AI tab).

See `../../DEVELOPER_GUIDE.md` (sections on AI architecture and MONAI bundles).
