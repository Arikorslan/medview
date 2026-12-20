# Medical-Grade Readiness: Assessment & Roadmap

> **Scope:** This is a technical assessment of the MedView codebase (v0.2.0, December 2026) against what a
> clinical-grade viewing / annotation / segmentation product needs. It is **engineering advice, not legal or
> regulatory advice** — engage a regulatory consultant before making any claim of clinical use.
>
> **Bottom line:** "Medical grade" is ~30 % features and ~70 % correctness guarantees, process and evidence.
> The codebase already has an unusually broad feature set for a prototype. The work ahead is: fix a small
> number of **accuracy-critical defects**, close the **validation/QA gap**, add the **safety infrastructure**
> (audit, de-identification, provenance, crash safety), and build a **QMS + regulatory file** around it.

---

## 1. Regulatory reality check (read this first)

The moment the software "guides a radiologist to a diagnosis", most regulators classify it as **Software as a
Medical Device (SaMD)** — and any AI-driven output makes it an **AI-enabled medical device**.

- **Uganda:** medical devices — including software — are regulated by the **National Drug Authority (NDA)**.
  All devices must be registered before supply; devices are classified **Class A–D** by risk, and software
  driving/influencing a (non-embedded) device takes the device's class. [1](https://www.nda.or.ug/medical-devices/)
  [2](https://www.nda.or.ug/classify-your-medical-device/)
- **Patient data:** the **Uganda Data Protection and Privacy Act 2019** treats health status/medical records
  as *special personal data* — processing needs consent or a medical/legal basis, with accountability,
  minimisation, retention and security duties. [3](https://ulii.org/akn/ug/act/2019/9/eng@2019-05-03/source)
  [4](https://www.monitor.co.ug/uganda/news/national/uganda-moves-to-regulate-digital-health-protect-patient-data-5143412)
- **Standards typically expected** (via NDA reference-market alignment, or if you later seek CE/FDA):
  - **IEC 62304** — software lifecycle processes (documented requirements, architecture, unit verification, SOUP register)
  - **ISO 14971** — risk management file, hazard analysis, risk–benefit
  - **IEC 62366-1** — usability engineering (use errors cause harm: wrong patient, wrong slice, wrong units)
  - **ISO 13485** — quality management system
  - **DICOM PS3 conformance statement** — a published, tested statement of what you support
  - **DICOM PS3.14 GSDF** — grayscale display calibration (and a display-QA test pattern)

**Practical advice:** until a formal registration pathway is underway, keep the product explicitly positioned
as a **visualisation and measurement workstation** (lower risk class) rather than a **diagnostic decision
system**. The app already says "Not for clinical/diagnostic use" in About, splash and README — keep that
visible until validated, and never let AI outputs be presented as a diagnosis (they are "candidate masks to
be reviewed").

---

## 2. Accuracy-critical defects found in the current code (fix before anything else)

> **Status (fixed):** all six defects below were addressed in the current code base:
> 2.1, 2.2, 2.3, 2.4, 2.5 fully; 2.6 partially (irregular slice spacing warning added —
> pixel padding, 60xx overlays, lossy indicators and GSDF remain open).
> Regression tests: `tests/test_medical_grade_fixes.py`.
>
> **Deep scan round #2 (fixed):** a second full-codebase audit found and fixed further
> accuracy/robustness defects — the `MainWindow` geometry clobber, the transposed ITK
> direction matrix in NIfTI/NRRD/AI-service exports, multi-frame/irregular slice spacing in
> `geometry_from_images`, nested-sequence PHI leaks in `anonymize_file`, false-success PACS
> C-MOVE reporting, AI-service auth returning 500 instead of 401, DICOM SEG position mapping,
> and spacing-stretched pick mapping in the legacy MPR/3D views. Details, evidence and
> fix table: `docs/scan_reports/SCAN_ROUND2_FINDINGS.md`; regression tests: `tests/test_deep_scan_round2.py`.

These were verified against the source while writing this document. In a clinical tool, silent geometric or
unit errors are the highest-severity bug class — worse than a crash.

### 2.1 Coronal/sagittal slice labels are placed on the wrong slice when slice spacing ≠ pixel spacing
- **Where:** `medview/widgets/segmentation_dialog.py` — `_image_point_to_voxel()` (~line 2822) used by
  right-click **"Add label here…"** and label hover tooltips.
- **What:** the composed coronal/sagittal image is rescaled by the spacing ratio
  (`_scale_image(coronal_img, spacing_col, slice_spacing)`), so its height is `z * slice_spacing/pixel_spacing`,
  but `_image_point_to_voxel` clamps the click's y directly against `zdim` instead of scaling by
  `zdim / image_height`. The seed-pick path (`_on_coronal_pick`, ~line 3274) does this correctly — the two
  paths disagree.
- **Demonstrated:** 40 slices, 0.5 mm pixel spacing, 2.5 mm slice spacing → coronal image is 64×200 px for a
  64×64×40 volume. A click at the middle of the displayed coronal view (y = 100) maps to **z = 0** instead of
  **z ≈ 19–20**.
- **Fix:** convert through the same scale factors as `_on_coronal_pick` / `_on_sagittal_pick`, ideally store
  label points as **voxel coordinates** (or patient mm) only and derive display positions from them.

> ✅ **Fixed.** `_image_point_to_voxel()` now applies the same image→voxel scale factors as the
> seed-pick handlers; regression test `test_anisotropic_click_to_voxel_and_mm_measurements`.

### 2.2 Segmentation-workspace measurements are in pixels ("display-scaled units"), not mm
- **Where:** `_report_measurement()` (~line 3727) reports `Length: X.XX px (display-scaled units)`;
  the drawn labels say `px` (e.g. `f"{dist:.1f}px"` in `_update_scaled`).
- **Why it matters:** the main 2D viewport *is* calibrated (`measurements.py::_fmt_distance` → mm using
  `pixel_spacing`), but the segmentation workspace — the place where lesions get measured — is not.
  Worse, the composed coronal/sagittal images are anisotropically stretched by spacing, so an "px" distance
  there is neither voxel pixels nor mm.
- **Fix:** compute every measurement in **patient mm** from voxel indices (`spacing_row/col/slice`), report
  mm as primary (px optional), and show them in the ROI/measurement list and any export/report.
- **Also add:** a calibration check in CI (known phantom distances → expected mm within tolerance).

> ✅ **Fixed.** Measurements are computed in patient mm from spacing (`_mm_per_image_px`,
> `_measurement_text`); canvas labels and status text are mm-primary, px secondary.

### 2.3 Undo history can balloon to ~2.4 GB on a 512×512×300 CT
- **Where:** `SegmentationDialog._history_limit = 30`, `_push_history()` copies the **full label volume**
  (or mask) per snapshot (`_history_snapshot`). 512×512×300 uint8 = 78.6 MB → 30 snapshots ≈ **2.4 GB**.
- **Fix:** store deltas (changed-slice bounding box, or the brush stroke polygon); or compress snapshots
  (zstd) and drop them oldest-first under an explicit memory budget; show the budget in the UI.

> ✅ **Fixed.** Snapshots are compressed (zlib, lossless; >1 MB arrays) and trimmed under a
> 512 MB byte budget (oldest-first eviction); tooltip shows steps/budget. Regression test
> `test_undo_history_compressed_and_budgeted`.

### 2.4 DICOM SEG export cannot work out of the box and mislabels AI output as MANUAL
- **Where:** `medview/segmentation/io/dicom_seg.py` requires `highdicom`, which is **not installed and not
  in `requirements.txt`** (mentioned only in the README) → the Export DICOM SEG button fails on a clean install.
- **Also:** `algorithm_type=SegmentAlgorithmTypeValues.MANUAL` is hard-coded — masks imported from the AI
  service would be exported as manual contours, which is **false provenance**.
- **Fix:** make `highdicom` a hard dependency; record per-segment `algorithm_type`
  (MANUAL / SEMIAUTOMATIC / AUTOMATIC), algorithm name/version, source job id and model hash in the SEG
  `SegmentDescription`/`DerivationDescription`.

> ✅ **Fixed.** `highdicom` is a hard requirement (`requirements.txt`); per-segment provenance
> (`algorithm_type` MANUAL/SEMIAUTOMATIC/AUTOMATIC, AlgorithmIdentificationSequence, job/model/hash)
> is recorded in the SEG and carried back on import. Regression tests
> `test_dicom_seg_export_provenance_and_import_roundtrip`, `test_highdicom_is_a_hard_requirement`.

### 2.5 PHI leaves the app in the AI hand-off, and temp files are never cleaned
- **Where:** `medview/ai/volume_export.py` (~line 97) puts `patient_id` in the JSON geometry manifest;
  `SegmentationDialog` (~line 6153) writes volumes to `tempfile.mkdtemp(prefix="medview_ai_")` and nothing
  ever deletes it.
- **Fix:** strip identifiers from the manifest; write to a per-user private temp dir with cleanup on job
  end/app exit; document the data flow. (Good already: the AI service binds 127.0.0.1 by default and
  refuses remote hosts unless explicitly enabled.)

> ✅ **Fixed.** Manifest carries no identifiers (SHA-256 fingerprints only; `patient_id` removed);
> AI export temp dirs are deleted on job end, on submission failure, and on dialog close.
> Regression tests `test_ai_manifest_contains_no_patient_identifiers`,
> `test_ai_temp_dirs_cleaned_up_on_job_end_and_close`.

### 2.6 Geometry/consistency gaps that affect interpretation
- **Non-uniform slice spacing is silently accepted.** Real-world series are irregular (the public
  Orthanc head/neck CT used in testing has gaps of 2–8 mm within one series). MPR/volume/SEG assume uniform
  spacing → wrong z measurements, distorted coronal/sagittal. Warn the user and record which slices were used.
- **Pixel padding (`PixelPaddingValue`) is not handled** — padding voxels (often extreme values) flow into
  HU statistics, thresholds and AI input.
- **60xx overlays are not rendered** and **lossy-compression indicators are not shown** — both are standard
  expectations in diagnostic viewers.
- **No GSDF display calibration** — W/L numbers and HU readouts are shown on uncalibrated monitors.

> 🟡 **Partially fixed.** Irregular slice spacing is detected (`slice_spacing_report()`) and shown as
> a warning banner in the segmentation workspace (`test_geometry_warning_banner_for_irregular_spacing`).
> Pixel padding handling, 60xx overlays, lossy indicators and GSDF calibration remain open.

---

## 3. Feature additions, in priority order

### P0 — correctness & safety (do alongside §2)
- [ ] All measurements (2D viewport, MPR, segmentation) in mm with unit tests on synthetic phantoms.
- [ ] Fix label/seed/measurement coordinate pipelines to a single voxel→patient-mm transform
      (`mpr/volume_geometry.py::geometry_from_images` already exists — use it everywhere).
- [ ] Series geometry validator: uniform spacing, missing slices, inconsistent orientation/position,
      duplicate SOPs → visible warnings, block volume ops when geometry is unsafe.
- [ ] DICOM conformance statement (`docs/DICOM_CONFORMANCE.md`) generated/kept in sync with supported
      transfer syntaxes, SOP classes (CT, MR, US, PT, NM, SEG, SR), and services.
- [ ] Provenance on every mask: manual vs semi-auto tool + parameters, algorithm/model version, timestamp.
- [ ] Crash-safe session: periodic autosave of the segmentation session; restore prompt on restart.
- [ ] "Safety overlay": patient name/ID, series description, slice position, spacing, and unit always burned
      into exports (and option to include/exclude per institutional policy).

### P1 — the diagnostic workflow radiologists actually expect
- [ ] **Hanging protocols / layouts:** 1×1, 2×2, side-by-side current-vs-prior, dedicated compare layout.
      (Multiple viewports are flagged "architecture prepared" in FEATURE_STATUS but not built.)
- [ ] **Synchronised navigation + crosshair** across viewports and studies; slice-position linking.
- [ ] **Prior-study comparison** with optional rigid registration (SimpleITK) and a difference view.
- [ ] **Lesion tracking / RECIST 1.1:** longest diameter & short axis per lesion, sum of diameters,
      timepoint table, exportable summary. This is the feature that converts "a viewer" into "a tool for
      diagnosis and follow-up".
- [ ] **Structured reporting:** findings editor, templates, auto-inserted measurements, image snapshots,
      PDF export, and **DICOM SR export (TID 1500)** so results live in the PACS archive.
- [ ] **Presentation state save/restore** (DICOM GSPS) for W/L, zoom, annotations.
- [ ] **Measurement persistence** (DICOM SR / SEG-linked) — measurements currently live only in-session and
      are not in the saved `.seg.npz` session (the session payload contains labels + geometry only).
- [ ] PET: **SUV** calculation (needs RadiopharmaceuticalInformationSequence, dose, weight, time).
- [ ] MPR: oblique, CPR, slab MIP in 3D window; volume clipping (VTK is already installed in this env).
- [ ] Annotation types: arrow, text, freehand, Cobb angle, multi-segment distance, histogram, line profile.

### P2 — interoperability & enterprise
- [ ] **DICOMweb** (QIDO-RS / WADO-RS / STOW-RS) — the current PACS layer is DIMSE only (`medview/pacs.py`).
- [ ] **DICOM TLS** for PACS (pynetdicom + `ssl.SSLContext`), configurable AE/peer certs.
- [ ] Storage commitment, retry queue for failed C-STORE, `Modality Worklist` (MWL) and MPPS if going into
      a radiology department.
- [ ] HL7 / FHIR `ImagingStudy` linkage if integrating with an EMR/HIS.

### P2 — platform / safety infrastructure
- [ ] **Audit trail:** append-only local DB of who opened what, when, what was exported and where
      (no PHI in the audit log itself).
- [ ] **User accounts + RBAC** (viewer / annotator / admin), session lock/timeout.
- [ ] **Encryption at rest** for local data dirs; secure deletion of temp exports.
- [ ] **Persistent preferences** (window layout, PACS config, recent files UI) — currently no QSettings
      usage was found; layout resets every launch.
- [ ] **Internationalisation** (Qt `.ts` files) — English-only strings are hard-coded.

---

## 4. Code optimisation (specific to this codebase)

Measured facts from the current tree (December 2026):

| Finding | Evidence | Recommendation |
|---|---|---|
| `segmentation_dialog.py` is 7,050 lines / 257 methods; `main_window.py` 3,054 lines / 117 methods (measured after scan round #2) | `wc -l`, `grep -c "    def "` | Split into modules: slice-view widget, segment panel, export/import, measurements, AI bridge. Do it incrementally with tests to avoid regression |
| **~719 broad `except`** handlers, **~383** of them silently `pass` (measured after scan round #2) | grep counts | In medical software a swallowed exception can silently corrupt a mask or misreport a measurement. Replace with specific exception types + `logging`; audit every `pass` (keep only for truly optional niceties) |
| Duplicated helpers: `_normalize_to_u8` defined twice (`mpr_dialog.py`, `mpr_workstation.py`); `_np_to_qimage` also duplicated; `numpy_to_qimage` in `dicom_loader.py` keeps numpy buffer attached, the others `.copy()` | grep | One `medview/imaging_utils.py`; one QImage conversion policy (avoid double copy in hot paths: `qimg.copy()` copies the whole frame every compose) |
| Full-volume algorithms run **synchronously on the GUI thread**: threshold, region grow, fill holes (looped per slice), morphology | `_apply_threshold` (~3928), `_apply_region_grow` (~3940) | Reuse the existing `_run_io_with_progress` QThread pattern for algorithms too; chunk by slices; show cancel |
| Undo snapshots copy the whole volume ×30 | §2.3 | ✅ Done in roadmap pass: snapshots are compressed (zlib packed dicts) with a 512 MB budget; 30-step limit retained |
| Volume held as float32 in the dialog (~314 MB for 512×512×300) plus uint8 mask plus uint8 labels | `np.stack([im.modality_pixels ...])` | Keep the volume in its native dtype (int16 + slope/intercept) and cast per slice when compositing; store masks as packed bits where possible |
| `mpr2d` inline panel decodes **all** slices synchronously on first open | `_ensure_mpr2d_volume` | Move to the same background indexing used for loading |
| Dependencies are lower-bounded only (`PySide6>=6.5`, `pydicom>=3.0.1`, `numpy>=1.24`, `highdicom>=0.29`) | `requirements.txt` | Pin exact versions for reproducible builds; record them in the About/diagnostics output and in a SBOM |
| No CI configuration, no `pyproject.toml`, no linter/type config found | repo root | Add `pyproject.toml` + ruff + mypy (core modules) + GitHub Actions running `pytest` (offscreen) on Linux/Windows |
| `FEATURE_STATUS.md` is stale vs code (e.g. segmentation and DICOM SEG shown as ⬜ "not implemented" but are implemented) | docs | ✅ Updated in scan round #2: segmentation section, oblique MPR, CPR, 3D rendering/surface rows and anonymisation rows reconciled with the code. Auto-checking docs against capability flags remains open |

Also worth keeping as-is: the background-thread retention helper (`background.py::retain_thread`) is a good
pattern — it prevented exactly the class of Qt crash that bites medical apps in the field.

---

## 5. Tech stack recommendations

**Keep (already in use and appropriate):** Python 3.12, PySide6 6.12 (Qt), pydicom 3.x, NumPy, SciPy and
scikit-image (installed), VTK 9.x (installed — wire it into 3D), pynetdicom 3.0, SQLite.

**Add as hard dependencies (not optional):**
- `highdicom` — DICOM SEG and SR (TID 1500) export/import; the code already calls it.
- `pylibjpeg` + `pylibjpeg-libjpeg` + `pylibjpeg-openjpeg` + `pylibjpeg-rle` **or** `python-gdcm` — today a
  JPEG-Lossless / JPEG2000 / RLE compressed study simply won't decode in the shipped environment.
- `SimpleITK` — resampling, registration (prior-vs-current), NIfTI/NRRD IO consistency.
- `nibabel` — NIfTI read/write (the import path already falls back to it).
- `pytest-qt` — UI tests; `hypothesis` — fuzz the DICOM parser (a crash on a malformed file is both a bug
  and a security issue).

**AI stack (experimental, not clinically validated):** `ai_service` now has the existing MONAI bundle path and an optional TotalSegmentator backend (CT `total`, MR `total_mr`) in a separate process. The TotalSegmentator runner uses a cancellable child process, reads labels from upstream task metadata, and disables anonymous usage statistics by default; weights can still download from upstream on first use. Remaining work: real-model accuracy/geometry validation on target hardware, pinned/checksummed weights, multi-sequence MR input support, and a clinical evaluation file before any clinical claim.

**Packaging & release:** the Nuitka script exists. Add: code signing (Windows Authenticode / Linux GPG),
reproducible builds, an SBOM (CycloneDX), installer, and an update/version manifest. Record the full
dependency set in diagnostics so a support question ("which pydicom?") is answerable from the log.

**Do not add:** a JavaScript/Electron front end, a cloud backend for PHI, or a database server. A local,
single-process desktop app with SQLite is the right architecture for this risk class — it minimises attack
surface and data-protection obligations.

---

## 6. Validation and QA (the part that actually makes it "medical grade")

Current repository-wide run (`PYTHONPATH=. pytest -q`, December 2026): **150 passed**. This is useful
prototype regression coverage, but remains far below the evidence and validation required for a regulatory
submission.

- [ ] **Golden-image regression:** for a fixed set of DICOM files, hash/SSIM the rendered 8-bit frames of the
      2D viewport, MPR and segmentation composite across commits.
- [ ] **Geometry validation:** synthetic volumes with known spacing/orientation → verify MPR correspondence,
      measurement mm, label placement (this would have caught bug §2.1 immediately).
- [ ] **Pixel-pipeline tests:** signedness, bits stored vs allocated, slope/intercept, MONOCHROME1,
      RGB/YBR variants (partly covered), padding values, lossy flags.
- [ ] **Malformed-input fuzzing:** corrupted headers, truncated pixel data, zip bombs (ZIP import extracts
      via `_safe_extract_zip` — good; still fuzz it).
- [ ] **Long-run/soak tests:** 2–4 h cine + pan/zoom with memory ceiling assertions (the new prefetch thread
      and pixel cache need bound checks under sustained load).
- [ ] **Interoperability matrix:** decode/display a corpus from several vendors (GE, Siemens, Philips,
      Canon, Fuji) and the DICOM standard's own test files; record results.
- [ ] **Clinical evaluation:** once features are stable — phantom study for measurement accuracy, then a
      multi-reader study (e.g. 2–3 radiologists × N cases) against a reference standard with a statistical
      analysis plan (Bland–Altman for measurements, sensitivity/specificity if any detection claims).
- [ ] **Usability (IEC 62366):** task-based testing with real users; specifically test wrong-patient and
      wrong-series hazards (the hanging-protocol/compare features raise this risk).

---

## 7. Suggested 90-day sequence

1. **Weeks 1–2:** fix §2.1–2.5 (label mapping, mm measurements, undo memory, SEG provenance, PHI/temp).
   Add geometry validator (§2.6) and unit tests for each.
2. **Weeks 3–5:** P1 workflow basics — multi-viewport layouts, synchronised crosshair, prior comparison,
   lesion/RECIST tracking, measurement persistence (SR), report editor + PDF.
3. **Weeks 6–8:** safety infrastructure — audit trail, prefs persistence, crash autosave, TLS for PACS,
   code signing, pinned dependencies, CI pipeline, golden-image tests.
4. **Weeks 9–12:** start the regulatory file in parallel — intended-use statement, risk analysis
   (ISO 14971), SOUP register (IEC 62304), DICOM conformance statement, usability plan. Talk to NDA about
   classification and the registration track early — it determines how much of the above is mandatory and
   in what form.
