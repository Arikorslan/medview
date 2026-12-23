# MONAI CT bundle adapter audit and validation status

## Scope and status

First phase covers exactly five single-volume CT bundles: multi-organ abdomen, Swin UNETR BTCV, whole-body CT, pancreas DiNTS, and pediatric abdominal CT. VISTA-3D and BraTS MRI have been removed from the active MedView model catalog for now and can be added in a later phase; their required interactive/multi-sequence inputs do not fit the current generic single-volume run form. Removing their catalog entries does not delete any previously downloaded bundle files.

The official MONAI `monai.bundle.download` API fetched the five bundles into `/home/user/medview_bundle_audit/`, separate from MedView's active model directory. MedView now exposes adapters for these five in the normal load/run flow, with `medview_inference_status=adapter_available_unvalidated` and `human_review_required=true`. This means the application has bundle-specific launch plumbing; it does **not** mean real checkpoint inference, output correctness, clinical performance, or suitability for care has been validated. The UI carries a persistent research/review warning and outputs include a human-review warning.

## Download and package inventory

| Bundle | Download | Metadata bundle version | Declared MONAI / PyTorch | Checkpoint(s) | Approx. package size |
|---|---|---:|---|---|---:|
| `multi_organ_segmentation` | Success | 0.0.6 | 1.3.0 / 1.13.1 | `model.pt` 616 MB; `model.ts` 616 MB; architecture search file | 1.23 GB |
| `swin_unetr_btcv_segmentation` | Success | 0.5.8 | 1.4.0 / 2.4.0 | `model.pt` 256 MB | 256 MB |
| `wholeBody_ct_segmentation` | Success | 0.2.7 | 1.4.0 / 2.4.0 | `model.pt` 75 MB; `model_lowres.pt` 75 MB | 151 MB |
| `pancreas_ct_dints_segmentation` | Success | 0.5.2 | 1.4.0 / 2.4.0 | `model.pt` 554 MB; `model.ts` 554 MB; architecture search file | 1.11 GB |
| `pediatric_abdominal_ct_segmentation` | Success | 0.4.9 | 1.5.0 / 2.6.0 | `dynunet_FT.pt` 124 MB | 210 MB |

Approximate aggregate disk use is 2.95 GB. The first download reported a Hugging Face unauthenticated-rate warning; all five downloads completed. Bundle copies remain isolated under `/home/user/medview_bundle_audit/`.

## Adapter behavior implemented

The model-specific runners execute the bundle's configured MONAI CLI `initialize`/`run` workflow in a child process, override one-volume datalist, output folder, and device, set DataLoader workers to zero, and select only a newly-created per-job output directory. They require expected checkpoint files, require exactly one NIfTI prediction, validate the output label range, preserve bundle transforms, stage NPY/NPZ inputs to NIfTI with geometry metadata, and resample output to the source grid when physical geometry differs. CUDA-only DiNTS bundles are rejected when CUDA is unavailable. Model catalog metadata, load/run guards, and UI now allow the five adapters without an experimental opt-in. VISTA-3D and BraTS are absent from the active model catalog; old local registry entries for them are ignored.

These controls mitigate stale-output and basic input/output handling risks, but do not establish config/runtime compatibility, correct checkpoint/architecture association, semantic label-name correctness, or medical validity. The bundle catalog may report an adapter as available while the actual inference later fails due to dependency/config/checkpoint incompatibilities; errors should be inspected in the per-model MONAI CLI log.

## Model-specific issues still requiring validation

All five bundles expect single-channel 3D CT and use bundle-defined transforms, including patch inference/inversion. Preserve these workflows rather than substituting generic intensity or geometry handling.

- **Multi-organ DiNTS**: eight classes including background. Config uses CUDA architecture loading/placement. Adapter requires both `model.pt` and `search_code_18590.pt`; CPU execution is unsupported by current config assumptions.
- **Swin UNETR BTCV**: 14 classes including background. Inference JSON defaults to a hard-coded dataset path and bundle evaluation output; MedView supplies its own datalist/output path. Declared MONAI/PyTorch versions differ from the default service environment.
- **Whole-body CT**: 105 channels including background. Two checkpoints exist (standard and low-resolution); current adapter checks the configured standard `model.pt` and must be confirmed against the chosen official inference config. Config defaults to a dataset path and bundle evaluation output.
- **Pancreas DiNTS**: three classes including background. Config includes CUDA architecture loading/placement; adapter requires `model.pt` and `search_code_18590.pt`; CPU execution is unsupported by current config assumptions.
- **Pediatric abdominal CT**: liver, spleen, pancreas classes plus background. Multiple architecture-specific configs/checkpoints exist; current adapter selects `dynunet_FT.pt` and augments child `PYTHONPATH` with the bundle directory. Confirm exact selected config and semantic label order against full metadata/config.

## Validation still required

1. Define and test a supported dependency/runtime matrix for each bundle. The earlier audit environment had MONAI 1.6.2 and PyTorch 2.9.1+cpu, whereas bundle metadata declares older versions; MONAI import/config parsing was unstable in that sandbox. Do not blindly downgrade the shared service runtime.
2. Run each real bundle config and checkpoint in a suitable environment, including CUDA for the two DiNTS models. Confirm initialization, architecture/checkpoint match, device overrides, transforms, and inference complete successfully.
3. Test licensed/public CT examples representing intended domains. Record runtime and peak memory.
4. Verify class IDs and names against official metadata, output dimensions, affine/orientation/spacing, inverse transforms, and visual alignment on the input grid. Explicitly confirm the whole-body checkpoint and pediatric config/label selection.
5. Add real integration checks (or deployment validation evidence) before describing any model as verified. Keep research-only/human-review warnings and do not imply clinical validation.

## Tests run in this workspace

The focused mocked adapter/catalog/UI tests passed (latest deep-review subset: **21 passed, 1 warning**). The full suite passed: **235 passed, 1 skipped, 28 warnings**. These tests verify request/command wiring, readiness metadata and UI status, output-folder isolation, and general regressions. They do not run the five real checkpoints or prove GPU/runtime/label/geometry correctness. This sandbox has no NVIDIA runtime; end-to-end inference remains unvalidated.
