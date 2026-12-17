# AI Models: Registry & Adapters

This folder describes which runtimes/models the MedView AI service exposes. A registry entry is not proof that its package, weights or inference workflow are installed or validated.

## Files

- `model_registry.py` — model catalog (`ModelRecord`), backend/task metadata and install-state checks.
- `totalsegmentator.py` — lazy discovery of TotalSegmentator availability, version and upstream task labels.
- `adapters/base.py` — MONAI `BundleAdapter` interface (default parameters, label map and geometry hooks).
- `adapters/spleen.py` — example MONAI spleen adapter.

## Current model targets

- `spleen_ct_segmentation` — MONAI bundle target; bundle directory and runtime are required.
- `totalsegmentator_total` — TotalSegmentator task `total` (CT).
- `totalsegmentator_total_mr` — TotalSegmentator task `total_mr` (MR).
- `pipeline_test_threshold` — development-only non-AI pipeline check.

## Add a MONAI bundle

1. Verify bundle ID, license, preprocessing, input channels, geometry requirements and output semantics against its official `metadata.json`, config and documentation.
2. Install under the configured models directory (default `~/.medview_ai/models`, or `$MEDVIEW_AI_DATA_DIR/models`; `MEDVIEW_AI_MODELS_DIR` overrides it).
3. Add a `ModelRecord` with `backend="monai_bundle"` and `bundle_id`.
4. Add an adapter only for verified defaults/labels; wire it into `ai_service/engine/inference_engine.py` if the bundle needs special execution.
5. Test a real compatible volume in the target AI environment. The current viewer submits one 3D volume; multi-channel and detection models need a suitable UI/API contract before being listed as runnable.

## Add a TotalSegmentator task

1. Confirm task ID, modality, upstream task license and class map from the installed package.
2. Add a registry entry with `backend="totalsegmentator"`, `task_id`, and `modality`.
3. Add the task/modality to the allowlist in `ai_service/engine/totalsegmentator_runner.py` only after reviewing its output and model requirements.
4. Do not copy labels from memory; the service reads the class map dynamically. Keep telemetry opt-out and child-process cancellation covered by tests.

TotalSegmentator package availability and its model-weight availability are distinct: weights may be downloaded upstream during the first inference. See [AI Service Guide](../../docs/AI_SERVICE.md).
