# AI Models: Registry & Adapters

This folder defines which models the MedView AI service exposes and how bundle-specific defaults are handled.

## Files

- `model_registry.py` — model catalog (`ModelRecord`) + installed/loaded status.
- `adapters/base.py` — `BundleAdapter` base class (default params, label map, geometry validation hook).
- `adapters/spleen.py` — example adapter for `spleen_ct_segmentation`.

## Add a new MONAI bundle/model

1. **Install the bundle** into the models dir (`data/models` by default):
   ```bash
   .venv-ai/Scripts/python scripts/ai/install_ai_model_bundle.py <bundle_name>
   ```
2. **Register it** in `model_registry.py` by adding a `ModelRecord` to `DEFAULT_MODELS`.
3. **Create an adapter** in `adapters/<name>.py` (recommended) with:
   - `model_id` / `bundle_id`
   - verified `label_map` (or leave empty if bundle metadata is authoritative)
   - `default_parameters` (only if known-safe)
4. **Wire adapter** in `ai_service/engine/inference_engine.py` `_ADAPTERS`.
5. **Restart AI service** and click **Refresh Models** in the GUI.

## Important

- Do not guess clinical labels; verify against MONAI bundle metadata/docs.
- `installed` is detected by the presence of the bundle directory.
- Bundle configs vary; some bundles may need engine-specific handling in `InferenceEngine.run_bundle()`.
