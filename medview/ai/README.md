# `medview.ai` (GUI-side AI integration)

This package connects the Qt GUI to the **local AI service** (`ai_service/`) without blocking the UI.

## Files

- `client.py` — blocking HTTP client for the local AI service (`/health`, `/system`, `/models`, `/jobs`). Call only from worker threads.
- `service_manager.py` — starts/stops the local FastAPI service via `QProcess`; prefers `MEDVIEW_AI_PYTHON` / local `.venv-ai`.
- `volume_export.py` — exports the current series volume to AI-friendly files (`.npz` or `.nii.gz`) plus a geometry manifest JSON.

## Design rules

- Never call network/model operations on the Qt GUI thread.
- Keep geometry explicit (`shape_zyx`, spacing/origin/direction).
- Treat AI output as a candidate mask; import only when shape matches expected volume.
- Service is local-only by default (`127.0.0.1`).

## Data flow and privacy

- Before inference the current volume is exported to a per-run temp directory
  (`tempfile.mkdtemp(prefix="medview_ai_")`) as `input_volume.npz` (or `.nii.gz`)
  plus `geometry_manifest.json`. Only the local AI service receives the path.
- The geometry manifest is **PHI-free**: no patient name/ID. DICOM UIDs are
  replaced by truncated SHA-256 fingerprints (`source_study_fingerprint`,
  `source_series_fingerprint`, `source_frame_of_reference_fingerprint`,
  `source_sop_fingerprints`), and `identifiers_stripped: true` is recorded.
  The voxel data itself is the minimum required for inference; it never leaves
  the machine unless the service is explicitly configured for a remote host.
- The temp directory holds a copy of the patient volume and is deleted when the
  job reaches a terminal state (completed/failed/cancelled), when submission
  fails, and unconditionally when the segmentation dialog closes
  (`SegmentationDialog._cleanup_ai_temp_dir`).
- Imported AI masks carry `algorithm_type = "AUTOMATIC"` provenance with the
  model ID/job ID; DICOM SEG export writes this into each segment's
  `SegmentAlgorithmType` and `SegmentationAlgorithmIdentificationSequence`, so
  AI output is never presented as a manual contour. Manual edits to an AI
  segment downgrade it to `SEMIAUTOMATIC`.

## Extending

- New service endpoint: update `client.py` and the corresponding GUI workflow.
- New export format/preprocessing: update `volume_export.py` and the AI service input handling.
- New model UI controls: `medview/widgets/segmentation_dialog.py` (AI tab).
- The service currently routes MONAI bundles separately from TotalSegmentator tasks. The latter uses an optional AI-env package, a cancellable child process, upstream task labels, and a Fast-mode checkbox. Its anonymous usage statistics are disabled by default.
- When importing a multi-label AI mask, use response label metadata to name segments; keep model/job provenance `AUTOMATIC` and require user confirmation.

See `../../docs/DEVELOPER_GUIDE.md` (AI architecture and backend extension notes) and `../../docs/AI_SERVICE.md` (setup/privacy details).
