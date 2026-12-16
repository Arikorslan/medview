# Deep scan round #2 — findings report

Date: 2026-12-14. Scope: `medview/`, `ai_service/`, `shared/`, `tests/`.
Method: targeted code reading (geometry math, loader, MPR/resampling, SEG, PACS,
anonymiser, AI service), numerical verification of geometry conventions with
SimpleITK/pydicom, AST-based "called-but-undefined" sweep, and ruff 0.17.7
(`F`, `B`, `PLE`, `PLW`, `PLR`, `RUF`, `PGH`, `ISC`, `LOG`).

Severity: **Critical** = silent wrong clinical numbers / wrong exported geometry /
PHI leak. **High** = user-visible wrong behaviour or crash path. **Medium** =
robustness/consistency. **Low** = style/lint/dead code.

---

## Critical

### C1 — `MainWindow` clobbers the segmentation dialog's `VolumeGeometry` with a Qt bound method
`medview/main_window.py:2638` (segmentation window) and `:2937` (segmentation tab):

```python
self._segmentation_window.geometry = getattr(self, 'geometry', None) or getattr(self.viewer, 'geometry', None)
```

`MainWindow` is a `QMainWindow`, so `getattr(self, 'geometry')` returns the
**`QWidget.geometry` bound method** — always truthy. `self.viewer` does not
exist. The assignment therefore overwrites the dialog's already-computed
`VolumeGeometry` (built inside `_build_volume()` during `__init__`) with a
`builtin_function_or_method`.

Verified numerically (offscreen, 8-slice series 0.5×0.5×2.5 mm, 200-voxel segment):

| | `VolumeGeometry` intact | after clobber |
|---|---|---|
| `_geometry_manifest_dict()['spacing_zyx_mm']` | `[2.5, 0.5, 0.5]` | `[1.0, 1.0, 1.0]` |
| segment `volume_mm3` (200 voxels) | `125.0` | `200.0` (60 % too large) |
| `centroid_patient_xyz` | `[2.25, 2.25, 1.25]` | `None` |
| NIfTI/NRRD export spacing | 0.5/0.5/2.5 mm | 1.0/1.0/1.0 mm |
| AI geometry manifest | correct | 1 mm isotropic |

Everything downstream reads `self.geometry`: segment statistics, bbox/centroid
in patient space, NIfTI/NRRD export geometry, the AI export manifest, mesh
export, geometry warning banner (`_geometry_warnings` now iterates
`getattr(bound_method, 'warnings', None)` → nothing → warnings disappear), and
the separate-viewer export sidecar. In `stats_for_label` the `getattr(...,
'spacing_row', 1.0)` fallback silently yields 1.0 mm without raising.

The same block also references `self._segmentation_window._spacing()`, a method
that does not exist on `SegmentationDialog` — that line raises `AttributeError`
and is swallowed by the surrounding `except Exception: pass`.

Fix: build the geometry from the dialog's own series (or from a
`VolumeGeometry` constructed from the dialog's images); never use
`getattr(self, 'geometry')` on a Qt widget class. Also drop/repair the
`_spacing()` line.

### C2 — ITK direction matrix is transposed in NIfTI/NRRD export and in the AI service resampler
`medview/ai/volume_export.py:155-166`, `medview/segmentation/io/nifti_io.py:33-55`,
`medview/segmentation/io/nrrd_io.py:33-41`, `ai_service/engine/inference_engine.py:460`.

The code builds `SetDirection([rd, cd, sd])` — i.e. it supplies
*row vectors = axis directions*. ITK's direction matrix is **columns = image
axes**: `p = origin + D · (spacing ⊙ index)`, so the flat row-major list must be
the **transpose** of `[rd; cd; sd]`.

Verified with SimpleITK (oblique IOP: `rd=[1,0,0]`, `cd=[0,0,-1]`, `sd=[0,1,0]`):

```
code's layout: index (0,1,0) -> (0, 0, +1)   [expected col_dir = (0, 0, -1)]
               index (0,0,1) -> (0,-1, 0)    [expected slice_dir = (0, 1, 0)]
transposed:    index (0,1,0) -> (0, 0, -1)   ✓
               index (0,0,1) -> (0, 1, 0)    ✓
```

For axial-acquisition data (identity IOP) the matrix is diagonal so nothing
visible changes; for **coronal / sagittal / oblique acquisitions** exported
NIfTI masks carry a transposed orientation (e.g. a sagittal mask is labelled
axial), and the AI-service resampler builds a reference image with the same
wrong matrix. Additionally the NIfTI-fallback nibabel affine in `nifti_io.py`
uses `d[:, 0]`, i.e. it assumes columns = axes over the same flat list, which
matches the code's own convention but propagates the same transpose.

Fix: transpose before every `SetDirection` (helper `_itk_direction(rd, cd, sd)`),
and construct the nibabel affine accordingly. Note the manifest's
`direction_cosines` field (row-major `[rd, cd, sd]`) is documented as
"ITK/NIfTI-style" but is also row-major-of-rows — keep the field format
(rows = axis directions) but document it correctly and transpose only where an
ITK/NIfTI direction/affine is built. Also normalise the mask-import comparison
in `_mask_import_geometry_warnings` so it compares like with like.

## High

### H1 — `geometry_from_images` ignores per-frame positions of multi-frame series and never falls back
`medview/mpr/volume_geometry.py:190-235`.

* Multi-frame series (enhanced CT/MR, PET, NM) share one dataset-level
  `ImagePositionPatient`; every frame's dataset IPP is identical, so
  `dist <= 1e-6` → branch appends the warning *"Slice positions are identical;
  slice spacing fallback used"* — **but no fallback code runs**: `spacing_slice`
  stays `1.0` mm. Verified: 6 frames 5 mm apart → `spacing_slice = 1.0`.
  Every MPR/segmentation volume built from a multi-frame study has wrong z
  geometry (affects MPR slice spacing label, coronal/sagittal measurements,
  segment volumes, SEG/NIfTI export).
* Irregular spacing: the code takes the **first gap** (`p1 - p0`) as
  `spacing_slice` while the warning text claims *"using median spacing"*.
  Verified: gaps `[7.5, 2.5, 2.5, 2.5, 2.5]` → `spacing_slice = 7.5`, warning says
  median. Should use the median of all consecutive gaps (like
  `_estimate_slice_spacing` already does) and actually fall back to
  SliceLocation / SpacingBetweenSlices / SliceThickness when IPP deltas are zero.
  The fallback block exists but sits inside the `if ipp0 and ipp1:` `else` branch
  only reachable when IPPs are missing — not when they are identical.

### H2 — `anonymize.py` leaves identifying sequences and empty-but-present tags
`medview/anonymize.py`.

* Only top-level tags in `_REMOVE_TAGS` are blanked (`setattr(ds, name, "")`),
  leaving the attributes present with empty values.
* **Sequences are not cleaned at all.** Verified with pydicom 3.0.2: a file
  containing `OtherPatientIDsSequence` with an Insurance Plan ID `PLAN123`
  still carries `PLAN123` after `anonymize_file()`. `ReferencedPatientSequence`,
  `PatientSexNeutrality`, `ResponsibleOrganization`, `MedicalRecordLocator`,
  `PatientInstitutionResidence`, `VisitComments`, `AdmissionID`,
  `RequestedProcedureDescription`, etc. are untouched. Sequence items are
  ordinary datasets with their own identifiers.
* Dates are not shifted/removed (`StudyDate`, `StudyTime`, `SeriesDate`,
  `AcquisitionDate`, ... — per DICOM PS3.15 Basic Application Level
  Confidentiality Profile those are Type 2 "Z"/"X" options).
* `generate_uid()` is called before `ds.SOPInstanceUID` exists? No — it's set
  after assignment, fine; but the `PatientComments` note makes the output
  obviously re-linkable to MedView (low risk).
* Should at least: delete (not blank) listed tags, walk sequences and remove
  identifiers recursively, use `pydicom.anonymize` or a proper PS3.15 profile
  for a defensible claim, and state clearly in the UI that this is not a
  complete de-identification. Verify by round-tripping the file through pydicom.

### H3 — PACS C-MOVE reports success on a failed move
`medview/pacs.py:374-394`.

`failures` is only taken from `NumberOfFailedSuboperations`, which pynetdicom
sets on pending statuses. A final failure status (e.g. `0xA702`, `0xC000`,
`0xA801`...) or a response stream with no status leaves `failures == 0`, so
`PacsResult(success=True, "C-MOVE complete. completed=0 warnings=0 failures=0.")`
— the dialog then shows an "C-MOVE" information box. Need to inspect
`status.Status`: treat anything other than 0x0000 (and the pending 0xFF00/0xFF01
family) as failure, and report the final status code in the message.

### H4 — Crosshair pick mapping in `mpr_dialog.py` / `slicer3d_window.py` (fixed in seg dialog only, round 1)
`medview/widgets/mpr_dialog.py` (`_SliceView.set_image` → `_scale_image`),
`medview/widgets/slicer3d_window.py` (`_InteractiveSliceView`).

`_SliceView._emit_pick` converts screen → **`_image_size` pixels**, but
`_image_size` is set from the *spacing-scaled* `QImage` (`_scale_image` applied
with `scale_x=spacing_col, scale_y=spacing_row/slice_spacing`). Callers
(`_on_axial_pick`, `_on_coronal_pick`, `_on_sagittal_pick`) then treat those
values as voxel indices → clicking in a spacing-stretched coronal/sagittal
view selects the wrong voxel by the stretch factor (e.g. 5× for 0.5 mm pixels
with 2.5 mm slices). `MPRDialog` is exported in `medview/widgets/__init__.py`
but not instantiated in `main_window` anymore — however it is a supported
public widget and `Slicer3DWindow` (reachable via Segmentation → 3D preview,
`_preview_3d`) has the same defect in `_InteractiveSliceView` and its
`Slicer3DWindow._on_*_pick` handlers. In round 1 only the segmentation dialog
got the `_image_size` vs compose-size fix.

Fix: pass the un-stretched source dims (or a scale factor) alongside the image
and divide the pick coordinates by the applied stretch in the `_on_*_pick`
handlers, matching `SegmentationDialog._image_point_to_voxel`.

### H5 — Dead/stale code in `close_current_study` + read-only `viewport.image` assignment
`medview/main_window.py:1621-1630`.

`self.viewport.image = None` raises `AttributeError` (property without
setter), aborting the whole `try` block — so `viewport.measurements = []`,
`_draft`, `set_overlay_visible`, `_update_overlay` never run (all of these
attributes/methods don't exist on `DicomViewport` anyway). The later
`self._sync_slice_ui()` call targets a method that doesn't exist
(`main_window.py:1663`, swallowed). The real state reset is done by
`viewport.clear_image()` which is already called earlier; everything else in
that try block is dead. Should delete the stale lines so the block isn't
misleading, and (optionally) reset the WL panel callbacks.

### H6 — `SegmentationDialog` calls `self.geometry = None` shadowing the Qt method name
`medview/widgets/segmentation_dialog.py:1228` (also `slicer3d_window.py:255`,
`mpr/mpr_engine.py:64`). It's why C1's generic `getattr(self, 'geometry')`
collides with `QWidget.geometry()`. Not a bug by itself but the name clash is
what made C1 silent. Renaming to `self.volume_geometry` in the dialog (or at
least never assigning to it from other widgets) is the structural fix; C1 is
the minimal patch.

## Medium

### M1 — `ai_service` auth middleware returns 500, not 401
`ai_service/main.py:44-53`. Raising `HTTPException` inside a Starlette
`BaseHTTPMiddleware` "http" middleware is not caught by FastAPI's exception
handlers → any unauthorised call returns **500 Internal Server Error**. Verified
with TestClient (FastAPI 0.168.1 / Starlette 1.10.0): `GET /api/v1/jobs` without
the token → `500`, exception `HTTPException 401: Unauthorized`. Fix: return a
`JSONResponse(status_code=401, ...)` directly, or implement the check as a
FastAPI dependency on the routers. Also the WebSocket route is not covered by
the middleware at all (tokens not checked for `/api/v1/ws/...`) — check the
token in `accept` or reject before accepting.

### M2 — `map_dicom_seg_to_volume` position mapping is dead code
`medview/segmentation/io/dicom_seg.py:522`. The code reads
`getattr(img, 'image_position_patient', None)`, but `DicomImage` has no such
attribute (only `dataset.ImagePositionPatient` / `slice_location`). So
`pos_to_z` is always empty and only the SOP-UID path (or the "assume direct
order" fallback) can map frames. Verified: a SEG whose frames reference
different SOP UIDs but carry matching IPPs reports `mapped=False`, 0 frames.
Fix: read `getattr(img, 'slice_location', None)` or
`getattr(getattr(img, 'dataset', None), 'ImagePositionPatient', None)` in the
same way the loader does, and use the frame's 3-vector IPP. Also the
`direct_frame_order_assumed` branch warns; good.

### M3 — `volume_io.save_volume_npz` stores metadata as `metadata=np.array(meta)` (0-d unicode)
Load path handles 0-d scalars, fine, but the legacy `allow_pickle=True` loader
at `segmentation_dialog.py:6857` (`_ai_import_result`) still exists — an NPZ
mask from a third party could be a pickle carrier. Prefer
`allow_pickle=False` there like everywhere else; the AI service itself writes
pickle-free NPZs now, so a ValueError message like the import path would be
consistent. (Low practical risk, hygiene.)

### M4 — `_estimate_slice_spacing` returns median of IPP gaps but `geometry_from_images` returns the first gap; the two disagree
See H1 — the fix should make `geometry_from_images` reuse the same logic (or
call `_estimate_slice_spacing`) so MPR workstations, segmentation volumes,
3D window and exported geometry all report the same slice spacing.

### M5 — `mpr_dialog.py` `_refresh_all` uses `np.transpose(self.volume[::-1, y0:y1, :], (1, 0, 2))` — the result shape is `(Z, X)` but the axis-1 label in `project()` assumes `(slabY, Z, X)`; it projects over axis 0.
Actually `np.transpose(a, (1,0,2))` gives `(slabY, Z, X)`; `project(np.max(..., axis=0))`
then returns `(Z, X)` — correct. Same for sagittal. OK, no change needed —
documented here since it is subtle.

### M6 — `ui` dead code: `_sync_slice_ui`, `viewport.measurements`, etc.
Subset of H5.

### M7 — `mpr_workstation.vtk_available` F821 and dead 3D branch
`medview/widgets/mpr_workstation.py:1426` uses `vtk_available()` but never
imports it; `self.volume_view = None` (line 717) so the branch is unreachable
today. `_on_fourth_changed` / `_refresh_all` already special-case
`volume_view is None` and show "VTK 3D volume is unavailable in this
environment", so the F821 is latent. Either import `vtk_available` from
`volume_view` (keeps future code working) or delete `_sync_3d_volume` and its
dead branches. Also `volume_view.py` still ships a full VTK widget not used by
the main window; `Slicer3DWindow` (reachable) uses it.

### M8 — Ruff baseline (hygiene)
`ruff check medview --select F` = 81 issues (68 unused imports, 12 unused
locals, 1 undefined name → M7). `B/PLE/PLW` = 32 (B904 `raise ... from`,
B905 `zip()` strict, B007 unused loop vars, B008 QColor default arg,
PLW2901 with-rebind in `dicom_loader.py:343`, PLW0603 globals in
`background.py`/`icons.py`). `PLR/RUF/PGH/ISC/LOG` mostly RUF046 int casts and
design lints. All `F401` and `F841` are auto-fixable; B008 default arg in
`MPRViewport.__init__` is a shared mutable default (QColor is effectively
immutable in practice but should be `None`).

## Low / style

* `medview/dicom_loader.py:343` — `with Image.open(...) as im: im = im.convert(...)`
  rebinds the context-managed name (PLW2901); harmless but confusing.
* 352 bare `except: pass` blocks across `medview/` (653 except handlers,
  638 broad). Highest density: `segmentation_dialog.py` (163), `main_window.py`
  (76), `dicom_loader.py` (15). This is what made C1/H5 silent. Not something
  to mass-refactor now, but new code should log `logger.debug(..., exc_info=True)`.
* `mpr_workstation.py:1357` unused `slab`; `:1357` etc F841 list from ruff.
* `main_window.py:2517` `raw_value == raw_value` is an intentional NaN check
  (worth a comment).
* `app.py:108` LOG004 `log.exception(..., exc_info=...)` — redundant
  `exc_info` with `log.exception`.
* `segmentation_dialog.py` is 7,035 lines and imports 6 Qt widgets it doesn't
  use; consider splitting the AI panel and export section into helpers under
  `medview/segmentation/` in a future refactor (structure only — no behaviour
  change needed now).

---

## Verification notes

* `geometry_from_images` multi-frame test: synthetic 6-frame series sharing a
  dataset IPP with per-frame `slice_location` 5 mm apart → `spacing_slice`
  returned **1.0** (expected 5.0).
* Irregular gaps `[7.5, 2.5, 2.5, 2.5, 2.5]` → `spacing_slice` = **7.5** with
  warning "using median spacing" (median is 2.5).
* `map_dicom_seg_to_volume` with IPP-only frames → `mapped=False`.
* `anonymize_file` leaves `OtherPatientIDsSequence` intact (PLAN123 present).
* AI auth: `GET /api/v1/jobs` with `MEDVIEW_AI_TOKEN` set and no header → 500.
* ITK direction transpose verified against SimpleITK 2.5.
* Segmentation geometry clobber verified end-to-end offscreen (see C1 table).

---

## Fixes applied (round #2 remediation)

All Critical/High/Medium findings above were fixed and covered by
`tests/test_deep_scan_round2.py` (14 tests):

| ID | Fix | Files |
|----|-----|-------|
| C1 | Removed both `dialog.geometry = getattr(self, 'geometry', ...)` clobbers (standalone window + seg tab) and the phantom `_spacing()` call; the dialog keeps the `VolumeGeometry` it builds itself. Regression test asserts `isinstance(dlg.geometry, VolumeGeometry)` and `spacing_slice == 2.5` after `open_segmentation()` / `_ensure_seg_tab()`. | `medview/main_window.py` |
| C2 | Added `itk_direction_cosines()` (transpose of the axis-vector triple) and used it in NIfTI export, NRRD export, and the AI-service reference image; verified against SimpleITK with an oblique IOP. `direction_cosines` manifest field documented as rows-layout; mask-import comparison now transposes the ITK matrix before comparing. | `medview/ai/volume_export.py`, `medview/segmentation/io/nifti_io.py`, `medview/segmentation/io/nrrd_io.py`, `ai_service/engine/inference_engine.py`, `medview/widgets/segmentation_dialog.py` |
| H1 | New `_image_position()` helper: per-frame `frame_meta['image_position_patient']` (loader now records it from `PlanePositionSequence`) → dataset IPP (single-frame) → SliceLocation. `geometry_from_images` now uses the **median** of consecutive steps, takes slice direction from the first valid step, and genuinely falls back to SliceLocation → SpacingBetweenSlices → SliceThickness. `slice_spacing_report` uses the same helper. | `medview/mpr/volume_geometry.py`, `medview/dicom_loader.py` |
| H2 | `anonymize_file` rewritten: identifiers **deleted** (not blanked), identifying sequences removed, all remaining sequences scrubbed recursively, VR-checked text blanking, date/time fields zeroed, UIDs regenerated (Study/Series/SOP/FrameOfReference + file meta), private tags stripped, `PatientIdentityRemoved=YES`, honest `DeidentificationMethod`. | `medview/anonymize.py` |
| H3 | `move_series` now tracks the final non-pending status: success requires final status `0x0000` and zero failures; failure messages include the status code; no-final-status responses are failures. | `medview/pacs.py` |
| H4 | `_view_point_to_volume()` rescales clicks from spacing-stretched display pixels to voxel indices in both legacy MPR dialog and Slicer3D window, matching the segmentation dialog's mapping. | `medview/widgets/mpr_dialog.py`, `medview/widgets/slicer3d_window.py` |
| H5 | `close_current_study` stale reset block replaced with real widget names (`slice_count_label`, `status_slice`, `slice_spin`) and the nonexistent `_sync_slice_ui()` call removed. | `medview/main_window.py` |
| M1 | Auth middleware returns `JSONResponse(401)` directly (no 500); WebSocket route now enforces the same token (header or `?token=`, close code 4401). | `ai_service/main.py`, `ai_service/api/routes/ws.py` |
| M2 | `map_dicom_seg_to_volume` reads the per-frame IPP, else the dataset `ImagePositionPatient` (single-frame only), else SliceLocation. | `medview/segmentation/io/dicom_seg.py` |
| M3 | AI-import NPZ loaded with `allow_pickle=False` with an explicit refusal message. | `medview/widgets/segmentation_dialog.py` |
| M7 | Deleted dead `_sync_3d_volume` (undefined `vtk_available`). | `medview/widgets/mpr_workstation.py` |
| lint | ruff `F` 81→0 (68 unused imports removed; stubs got `__all__`; 13 dead locals removed — one restored `import monai` check). `B/PLE/PLW` 32→6 (remaining are benign PLW0108 lambdas / PLW0603 module globals). B904 `raise ... from` everywhere, B905 `strict=`, B007 unused loop vars, B008 `QColor` default arg, PLW1510 `check=False`, PLW2901 loop-var rebinds. | multiple |

Also fixed (P3 hygiene):

| Item | Fix |
|------|-----|
| Slice sort keys without `frame_index` | `slicer3d_window`, `mpr_dialog`, `segmentation_dialog` now sort by `(slice_location, instance_number, frame_index)` like `mpr_workstation` already did — multi-frame files share `InstanceNumber` across frames, so frame order is now stable. |
| SQLite connections never closed | `label_store.py` / `recent_files.py` used `with sqlite3.connect(...)` which only manages the transaction; a `_db()` context manager now commits/rolls back and always closes the connection. |
| `allow_pickle=True` in AI result import | `allow_pickle=False` with an explicit refusal message (M3). |
| ruff F821 undefined `vtk_available` | dead `_sync_3d_volume` removed (M7). |

Test status after remediation: `tests/` **62 passed** (48 previous + 14 new),
`ai_service/tests/` **11 passed**, `ruff --select F` clean (0 errors).
