# MedView Local AI Service (MONAI, TotalSegmentator, VesselFM and KiPA22)

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Scripts](../scripts/README.md)

The independent AI inference service runs as a separate process from the PySide6 GUI and communicates over the local `/api/v1` HTTP API. MONAI bundle support is already scaffolded; TotalSegmentator, VesselFM and KiPA22 are optional, separate backends. AI outputs are candidate masks for review, not diagnoses.

## Architecture

- `medview/` — viewer, segmentation UI, AI client/service manager.
- `ai_service/` — FastAPI service, model registry, job manager and inference backends.
- `shared/ai_protocol/` — request/response contracts.
- `scripts/ai/` — separate AI environment and model-bundle setup helpers.

The GUI hands off a 3D volume (NIfTI where possible, otherwise NPZ) plus a geometry manifest. Jobs run off the GUI thread. Masks return with a JSON provenance sidecar; the user confirms import and can edit the result.

## API (v1)

- `GET /api/v1/health`
- `GET /api/v1/system` — device, PyTorch, MONAI and TotalSegmentator versions/availability
- `GET /api/v1/models`
- `POST /api/v1/models/{id}/load`
- `POST /api/v1/models/{id}/unload`
- `POST /api/v1/models/{id}/install` — registered downloadable models; VesselFM and KiPA22 additionally require a local use acknowledgment
- `POST /api/v1/jobs` — submit inference
- `GET /api/v1/jobs/{id}`
- `POST /api/v1/jobs/{id}/cancel`
- `GET /api/v1/jobs/{id}/result`
- `WS /api/v1/ws/jobs/{id}` — progress stream (the GUI currently polls status)

The service binds to `127.0.0.1` by default. If `MEDVIEW_AI_TOKEN` is set, HTTP requests require `X-MedView-AI-Token` (otherwise HTTP 401); WebSocket accepts that header or `?token=` (rejected connections close with code 4401). `/health` remains public for readiness checks.

When started from the GUI, MedView prefers `.venv-ai` or `MEDVIEW_AI_PYTHON`; otherwise it uses the current Python interpreter. Install optional model runtimes into the same Python environment that starts the service.

## Models currently registered

| Model ID | Backend | Input | Install state |
|---|---|---|---|
| `pipeline_test_threshold` | built-in test utility | 3D volume | available; **not AI** |
| `spleen_ct_segmentation` | MONAI bundle | single-channel CT | bundle must be downloaded |
| `totalsegmentator_total` | TotalSegmentator | single 3D CT | optional Python package; task weights may download on first run |
| `totalsegmentator_total_mr` | TotalSegmentator | single 3D MR | optional Python package; task weights may download on first run |
| `renal_masses_ct_nnunet_v2` | nnU-Net v2 (published checkpoint) | single 3D CT | published checkpoint must be installed (a few hundred MB) |
| `vesselfm_ct_vessels` | VesselFM (MONAI DynUNet) | single 3D CT | research license acceptance and pinned checkpoint install required (~126 MB) |
| `kipa22_renal_structures` | KiPA22 DenseBiasNet | single 3D contrast-enhanced CT | research-use acknowledgment and pinned code/checkpoint install required (~26 MB) |

The TotalSegmentator entries use upstream task `total` or `total_mr`; CT/MR mismatch is rejected when modality is present. The label map is read from the installed package/task metadata, not copied into MedView. Other TotalSegmentator tasks can be added after their modality, license, output and import behavior are reviewed.

The MONAI registry currently includes the spleen bundle target. Bundle configs and labels remain authoritative; support for a named bundle does not mean its weights are installed or that every bundle's workflow has been validated with MedView.

## VesselFM CT vascular-network model

`vesselfm_ct_vessels` uses the publicly available **original VesselFM** checkpoint
from [`bwittmann/vesselFM`](https://huggingface.co/bwittmann/vesselFM), pinned to
revision `60fe0454ab8718e766e96390e13f1a199b5f6148`. It is not VesselFM-CT and
must not be described or presented as VesselFM-CT. The GUI installs only the
official `vesselFM_all.pt` inference checkpoint (about 126 MB), plus the
repository license, README and download metadata. It does not download or use
the separate EMA checkpoint.

- **Output contract:** one binary `Vessel network` mask. It does not name the
  aorta, renal arteries, portal vein or branches, and does not build a vessel
  graph or calculate measurements. Anatomical interpretation is a distinct
  future stage and must not modify this segmentation output.
- **Inference:** MONAI `DynUNet` (one input/output channel; 31,418,977
  parameters), 128-cube sliding windows, 50% overlap, official percentile
  intensity scaling (1st–99th percentile into `[0, 1]`), sigmoid threshold
  `0.5`, no test-time scale augmentation beyond `[1]`, and no post-processing.
  Sliding-window patches use batch size 1; the full input and stitched output
  stay on CPU to limit GPU memory use. If CUDA inference still runs out of
  memory, the service logs the condition and retries on CPU, which may be
  slower.
  Anisotropic input is linearly resampled using VesselFM's spacing rule; the
  binary mask is then restored to the original image's physical grid using
  nearest-neighbor interpolation while preserving spacing, origin and
  direction.
- **License:** the checkpoint is governed by the separate VesselFM Research
  and Noncommercial Model License: use is limited to non-commercial research,
  and the repository's dataset rights are not granted by that model license.
  Before installation, the GUI requires an affirmative acknowledgment; the
  service records the accepted license revision and refuses loading/inference
  without it. Acceptance is stored per local service registry, not per person;
  multi-user deployments need appropriate per-user terms and consent. The exact
  upstream `LICENSE` file is saved with the downloaded checkpoint. Review the
  full license and obtain any permissions needed for your distribution or use.
  Acknowledgment does not grant dataset rights or replace legal review.
- **Runtime:** the AI environment needs PyTorch, MONAI, SimpleITK and
  `huggingface_hub`. `huggingface_hub` is included in
  `ai_service/requirements.txt`; weights are not included in the source tree.
  Select VesselFM in the AI model list and use **Install** to acknowledge the
  license and download the pinned checkpoint.
- **Validation status:** the adapter is marked unvalidated in the UI until
  tested with the actual checkpoint and representative, permitted research
  data. Review the output and alignment; it is not a diagnosis or a substitute
  for clinical judgment. The separate upstream inference repository is
  GPL-3.0; this integration uses MONAI's DynUNet directly and does not vendor
  that inference source.

## KiPA22 renal structures and vessel model

`kipa22_renal_structures` uses the official KiPA22 challenge's published
DenseBiasNet baseline from
[`KiPA2022/kipa22`](https://github.com/KiPA2022/kipa22), pinned to commit
`fcad1ed385f76780b4462de332c972a8d5dd41ec`. It installs only the baseline
implementation and `DenseBiasNet_epoch_200.pth`; the download is verified
against the upstream Git object IDs and sizes before it is exposed as installed.

- **Output labels:** `0` background, `1` kidney, `2` tumor, `3` renal artery
  and `4` renal vein. This is a multi-class mask, not a binary vessel-only mask.
- **Input/preprocessing:** one 3D contrast-enhanced renal CTA volume. MedView
  follows the upstream demo by clipping intensities to `[0, 2048]`, dividing
  by `2048`, and running full-volume inference without patch tiling. CUDA
  inference uses mixed-precision FP16 and moves its output to CPU memory for
  postprocessing; CUDA out-of-memory errors still trigger a CPU retry. FP16
  may cause small numerical differences from CPU full-precision inference.
  CPU can be substantially slower. Input spacing is not resampled; the output
  stays on the input voxel grid and preserves the available geometry metadata.
- **Use terms and rights:** KiPA22 challenge rules link the dataset to
  CC BY-NC-ND 3.0 and set non-commercial challenge-use conditions. The public
  repository does not publish a separate license for the baseline code or
  checkpoint. MedView therefore requires the user to confirm non-commercial
  research use and independently confirm their rights to use those artifacts
  before download. This local acknowledgment does not grant rights or accept
  third-party terms on anyone's behalf. Do not redistribute KiPA22 challenge
  data or links. Review the [challenge rules](https://kipa22.grand-challenge.org/rules-2/)
  and the upstream repository before use.
- **Runtime and validation:** the separate AI environment needs PyTorch. This
  MedView adapter is marked unvalidated; the published challenge baseline
  metrics are not a validation of MedView's spatial alignment or performance
  on other CTA protocols. Human review is required. It is not for clinical use.

## Setup

### GUI environment

```bash
python -m pip install -r requirements.txt
python run.py
```

### Separate AI environment (recommended)

The default script installs the service dependencies, SimpleITK, a selected PyTorch build and MONAI. TotalSegmentator is deliberately optional because it adds nnU-Net dependencies and downloads its model weights separately.

**Install both MONAI and TotalSegmentator:**

```bash
python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-totalsegmentator
```

- Windows CMD: `scripts\ai\setup_ai_env_windows.cmd --torch cuda121 --with-totalsegmentator`
- Windows PowerShell: `powershell -ExecutionPolicy Bypass -File .\scripts\ai\setup_ai_env_windows.ps1 -Torch cuda121 -WithTotalSegmentator`
- CPU-only: `python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cpu --with-totalsegmentator`

If `.venv-ai` already exists, activate it and install with `python -m pip install TotalSegmentator`, then restart the service. Verify the selected environment with `python scripts/ai/check_gpu.py` and the AI tab's service status. If installation changes the PyTorch build, verify CUDA again and reinstall the matching PyTorch wheel as needed.

Start the service:

```bash
.venv-ai/bin/python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765
# Windows: .venv-ai\Scripts\python.exe scripts\ai\start_ai_service.py --host 127.0.0.1 --port 8765
```

### Install the MONAI spleen bundle

In the AI environment:

```bash
.venv-ai/bin/python scripts/ai/install_ai_model_bundle.py spleen_ct_segmentation
```

The GUI can also download this registered MONAI bundle. The TotalSegmentator package is installed with pip, not with the MONAI-bundle install button; upstream model weights are fetched on first inference.

## TotalSegmentator runtime, output and privacy

- MedView runs the upstream CLI as a child process using the AI service's own Python interpreter. This allows job cancellation to terminate inference; output and logs are kept under that job's results directory.
- The service uses `--ml` to request a single multilabel NIfTI file. It validates label IDs against the installed task map and restores output to the input physical grid with nearest-neighbor resampling if needed.
- The GUI's **Fast mode** checkbox is available for TotalSegmentator only. It selects the upstream lower-resolution mode; it is off by default. CPU inference can be slow, especially at the default resolution. Optional API parameters are `fast` (boolean), `roi_subset` (list of task class names) and `nr_thr_saving` (1–16).
- For non-NIfTI 3D inputs, the service stages a NIfTI copy using SimpleITK. It never invokes a shell with user-supplied arguments.
- TotalSegmentator's upstream package enables anonymous usage statistics by default. MedView creates a service-owned config under `<models_dir>/_totalsegmentator` and disables that setting by default. To explicitly opt in, set `MEDVIEW_AI_TOTALSEG_USAGE_STATS=1` in the service environment before starting it. MedView does not send the image volume to the statistics endpoint.
- Model weights may be downloaded from upstream on first use; plan for network access and disk space. The download itself is distinct from inference.

## nnU-Net v2 published checkpoints (renal masses, CT)

The `renal_masses_ct_nnunet_v2` entry runs a *published* nnU-Net v2 checkpoint;
nothing is trained inside MedView.

- **Checkpoint**: `MIC-DKFZ/nnUNet_kits2021` on Hugging Face, dataset
  `Dataset135_KiTS2021`, variant
  `nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres`, fold `all`. Classes:
  `1 kidney`, `2 kidney tumor`, `3 kidney cyst`. The training data is 300
  contrast-enhanced abdominal CT cases from KiTS21 (official majority-vote
  annotations).
- **Weights are safetensors, so nnU-Net must be 2.9.0 or newer.** The published
  `fold_all` folder contains `checkpoint_final.safetensors` (206 MB) and no
  `.pth`; nnU-Net 2.8 and older cannot read that format. The service checks the
  installed `nnunetv2` version before launching the CLI and, if it is too old,
  fails with an upgrade instruction instead of a torch/pickle error. nnU-Net
  2.9 also requires Python 3.11+.
- **License**: the weights inherit the KiTS21 terms, **CC BY-NC-SA 4.0** —
  non-commercial. Research use only; not a medical device and not clinically
  validated. Review every label and its alignment before use.
- **Runtime requirement**: `nnunetv2>=2.9.0` and `huggingface_hub` in the
  AI-service environment: `python scripts/ai/setup_ai_env.py --venv .venv-ai --torch cuda121 --with-nnunet`
  (Python 3.11+). Weights are **not** downloaded by that script.
- **Install**: the AI tab's *Install* button calls
  `POST /api/v1/models/renal_masses_ct_nnunet_v2/install`, which downloads only
  the files one fold needs (`dataset.json`, `plans.json`, `fold_all/*`,
  `splits_final.json`) rather than the repository's 2.9 GB of five folds plus
  cross-validation outputs. The tree is built in a staging directory, verified
  (weights non-empty, plans and labels present) and only then moved to
  `<models_dir>/renal_masses_ct_nnunet_v2/`, which becomes `$nnUNet_results`.
  Expected download: **~206 MB** for the one fold. An interrupted download leaves
  nothing behind and is never reported as installed. Both
  `checkpoint_final.safetensors` and the older `checkpoint_final.pth` satisfy the
  "installed" test. To install by hand, place the same `nnUNet_results` tree at
  that path; the entry becomes selectable as soon as a checkpoint, `plans.json`
  and `dataset.json` all exist.
- **Inference**: `nnUNetv2_predict` runs in a cancellable child process with
  `nnUNet_results` pointed at the MedView install and `nnUNet_raw` /
  `nnUNet_preprocessed` pointed at scratch folders inside the job directory. The
  input is staged as `case_0000.nii.gz` (nnU-Net's channel-suffixed contract),
  output is validated against the installed `dataset.json` label ids, restored
  to the input physical grid if the spacing differs, and stored as a MedView
  mask with provenance. Label ids the checkpoint does not define are refused
  rather than imported.
- **Pipeline**: selecting this model and importing a result offers to render the
  tumour label as a 3D surface with the existing 3D preview. The offer is tied
  to the registry field `input_requirements.medview_pipeline ==
  "renal_mass_tumor"`, so other models are unaffected.

## Troubleshooting: "nnU-Net inference exited with code 1"

The job dialog prints the CLI, the log path and the tail of the log. The most
common cause is the checkpoint name: nnU-Net never appends an extension to
`-chk`, so a bare `checkpoint_final` fails with

```
FileNotFoundError: Checkpoint not found: .../fold_all/checkpoint_final
```

`nnunet_v2.checkpoint_filename()` therefore passes the installed file name with
its extension (`checkpoint_final.safetensors` for the KiTS21 release,
`checkpoint_final.pth` for older local models).

If the log instead reports that the *model folder* is missing, the install
directory is incomplete - reinstall the model so that
`<models>/<model_id>/<Dataset>/<trainer>__<plans>__<config>/fold_<n>/` contains
`checkpoint_final.*`, and the `plans.json`, `dataset.json` and
`dataset_fingerprint.json` sit one level above `fold_<n>/`.

## Troubleshooting: the spleen bundle produces no segmentation

`monai.bundle` loads images with ITK, which cannot open the `.npz` that MedView
exports. The spleen adapter now stages the volume as NIfTI (with the geometry
from the job manifest) before the child process starts, and fails with an
explicit "install SimpleITK" message when that is impossible - the same
treatment the catalogue CT bundles always had. SimpleITK is installed by
`scripts/ai/setup_ai_env.py`.

## Troubleshooting: a model exists in the code but not in the dropdown

The AI tab lists exactly what `GET /api/v1/models` returns; it does not filter.
The service runs as a separate process, so if it was started before the code was
updated it keeps serving the old registry from memory - typically visible as a
model count that does not match the code, or models the current registry no
longer ships.

The status line now carries `engine=<version>`, and the viewer prints
`STALE SERVICE - restart it` plus a warning when the running engine differs from
the one this build expects (`shared/ai_protocol/version.py`, imported by both
sides so the values cannot drift). Fix: **Stop Service**, then **Start Service**.
If the engine line does not change, another process still holds port 8765
(Windows: `netstat -ano | findstr :8765` then `taskkill /PID <pid> /F`), or the
GUI was launched from an older copy of the project.

## Geometry and volume handoff

The viewer exports the current volume to NIfTI when SimpleITK is available, otherwise NPZ, plus a JSON manifest (`medview/ai/volume_export.py`). The manifest includes `shape_zyx`, spacing/origin, axis directions, modality, rescale values and pseudonymous DICOM UID fingerprints (not patient name/ID). The service checks input shape against the manifest, and TotalSegmentator checks task modality and output geometry before returning a mask.

The viewer imports a mask only after user confirmation. When a segmentation
already exists, **Yes** adds the AI output as new segments, **No** clears and
replaces the current labelmap, and **Cancel** leaves it unchanged. Added
segments receive unused label IDs, so separate models can be run on the same
volume without losing earlier results. If a new mask overlaps existing labels,
the existing labels are preserved at those voxels and the overlap count is
reported; the labelmap supports only one segment per voxel. Upstream labels are
applied to segment names when available; imported AI masks are marked
`AUTOMATIC` in provenance and remain editable.

## Safety and validation notes

- TotalSegmentator's upstream project states that it is not a medical device and is not intended for clinical use. MedView likewise treats all model output as a candidate for human review; this integration is not clinically validated.
- The development threshold pipeline is not AI and must not be used for clinical decisions.
- MONAI bundle preprocessing, output semantics and licenses are bundle-specific. Do not infer them from the model name.
- Tests use synthetic volumes and fake backends to verify routing, geometry, labels, telemetry defaults and cancellation. The actual VesselFM checkpoint is not downloaded in development, so real-checkpoint inference still needs validation in the target AI environment with permitted research data.
- Full MR multi-sequence bundles (for example, models requiring four aligned MRI channels) are not exposed through the current single-volume UI.

### MONAI catalog download controls

The segmentation AI panel lists additional MONAI Model Zoo bundles and provides
an activity indicator while the service downloads a selected bundle. MONAI's
bundle download API does not report byte progress to this UI, so the bar is
indeterminate, not an estimated percentage. A successful download refreshes the
model list without restarting the service. Failed downloads are staged in a
temporary directory and are not installed as complete bundles. The app code
update itself requires launching the updated app/service once.

Important: the seven newly catalogued bundles are **download only**. The app
intentionally blocks loading and inference until model-specific adapters for
input channels, pretrained checkpoint initialization, output labels and spatial
geometry have been implemented and tested. BraTS in particular needs four
co-registered MRI sequences; VISTA-3D has additional interaction requirements.
The spleen bundle remains the existing supported MONAI inference workflow.
Download availability does not imply that a model is clinically validated.

### Experimental GPU testing for the five download-only CT bundles

The five CT bundles now have explicit launch adapters that execute the bundle's
own MONAI `initialize`/`run` workflow in an isolated child process, pass one
volume through the bundle's configured preprocessing/inverse transforms, route
labels from bundle metadata, and accept output only from that job's fresh output
directory. This code is **experimental**, not a completed model-validation
claim. The catalog's `medview_inference_ready` flags remain false by default.

To test these five bundles, install/start the AI service in an environment with
a CUDA-enabled PyTorch build. In the AI panel, check **Allow experimental MONAI
bundle testing (unvalidated)** and accept the warning. This switches the local
service process into experimental mode without using a terminal. The switch is
in-memory and defaults off whenever the service restarts. An optional advanced
way to set it at service startup is `MEDVIEW_AI_ALLOW_UNVERIFIED_BUNDLE_INFERENCE=1`.

This opt-in bypasses the download-only load/inference block for these five
models only; it does not mark them validated. `multi_organ_segmentation` and
`pancreas_ct_dints_segmentation` currently require CUDA because their supplied
DiNTS config maps architecture weights directly to CUDA. `auto` selects the
service environment's CUDA device when available; an explicit CUDA request fails
closed if PyTorch cannot see it. Always begin with a non-clinical test volume,
inspect the per-job `*_monai_cli.log`, verify output label IDs, compare all
orthogonal slices against the source, and confirm shape/spacing/origin/direction.
The service keeps the generated candidate mask separate; no source mask is
modified.

Uncheck the experimental switch after testing. Do not use the opt-in for
clinical decisions. Bundle licenses, preprocessing assumptions and intended-use
restrictions remain applicable. A successful test on one GPU/runtime does not
certify the other bundles or other runtime versions.
