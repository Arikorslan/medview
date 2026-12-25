# Deep scan round #3 — findings report (memory peaks + invalid PixelSpacing)

Date: 2026-12-25. Scope: `medview/` (loader, volume preparation, MPR geometry,
DICOM SEG export, segmentation/MPR workspaces). Method: full read-through of the
decode/stack/export paths, static analysis (ruff, bandit, vulture), full test
suites executed, plus **measured** probes: RSS/`VmRSS` sampling, real
`prepare_series_volume()` runs on synthesised DICOM series, and real DICOM files
with malformed `PixelSpacing` written to disk.

This round concentrated on **memory**, which rounds #1 and #2 did not cover.
Round-1/#2's headline fixes were re-verified as present before starting (see
§4), so they are not re-litigated here.

Severity: **Critical** = silent wrong clinical numbers / wrong exported geometry /
PHI leak. **High** = user-visible wrong behaviour or crash path (incl. OOM).
**Medium** = robustness/consistency. **Low** = style/lint/dead code.

---

## 1. Fixed in this round

| ID | Severity | Finding | Fix | Regression test |
|----|----------|---------|-----|-----------------|
| M1 | High | DICOM SEG export held `2 x N_labels x volume` simultaneously | Build the payload once in final layout via `_segment_pixel_payload()` | `test_seg_payload_*` (4 tests) |
| M2 | High | Per-slice pixel buffers never released after `np.stack` (2.00x duplication) | `release_stacked_slice_pixels()` called from `MainWindow._remember_prepared_volume` | `test_release_*` (6 tests) |
| B1 | High | Invalid `PixelSpacing` silently clamped to `1e-6` mm | Validate at the loader/geometry boundaries; report unknown, keep mm off | `test_loader_reports_invalid_spacing_*`, `test_geometry_flags_invalid_spacing_*` |
| S1 | Medium-High | No cap on declared `Rows*Cols*NumberOfFrames` before decode (694-byte file -> 3.2 GB attempt, `MemoryError`) | `_declared_size_error()` rejects implausible declarations before any allocation | `test_rejects_absurd_*`, `test_rejects_plausible_dims_*`, `test_accepts_legitimate_*` |
| M4 | Medium | Every ZIP open leaked its extracted temp dir forever | Tracked dirs cleaned on exit + age-based sweep at startup; failed extractions clean up immediately | `test_archive_dir_is_cleaned_up_not_leaked`, `test_sweep_removes_only_stale_archive_dirs` |
| B2 | Medium | ZIP extraction errors swallowed -> "no DICOM files found" | `errors` channel threaded through `collect_dicom_files`; surfaced in the scan result | `test_malicious_zip_is_reported_not_silently_empty`, `test_corrupt_zip_is_reported` |
| M3 | Medium | Decoded-slice cache bounded by entry count only (2.1 GB at 2048^2) | Byte budget (512 MB) added alongside the 128-entry cap | `test_cache_evicts_by_bytes_not_just_count` et al. |
| T1 | Low | `test_experimental_bundle_adapters.py` called a method renamed in `90d46c0`; 5 tests dead | Removed the duplicated contract (covered by the supported-bundle test); kept and extended the unique opt-in switch coverage | `ai_service/tests/test_experimental_bundle_adapters.py` (4 tests) |
| S2 | Low | AI-service token compared with `!=` (timing oracle); `ALLOW_REMOTE=1` with no token silently served the network unauthenticated | `tokens_match()` (`hmac.compare_digest`) used by the HTTP and WS paths; `finalize()` refuses a non-loopback host without a token unless explicitly allowed | `ai_service/tests/test_auth_hardening.py` (17 tests) |
| B3 | Low | `B023` closures over loop variables — safe today, fragile under refactor | Loop values bound as defaults in `volume_preparation.sample_assigned()` and four `work()` closures | `tests/test_closure_binding.py` (4 tests) |

### M1 — DICOM SEG export peaked at 2x the multi-segment volume

`medview/segmentation/io/dicom_seg.py` (was `:252-266`).

```python
mask_4d = np.zeros((len(present), z, y, x), dtype=np.uint8)   # (segments, z, y, x)
for idx, label_val in enumerate(present):
    mask_4d[idx] = (labels == label_val).astype(np.uint8)
...
pixel_payload = np.moveaxis(mask_4d, 0, -1).astype(np.uint8)   # second full copy
```

`np.moveaxis` returns a **view**; `.astype(np.uint8)` on an already-`uint8` view
still **copies** (and, with the default `order='K'`, produced a *non-contiguous*
result that highdicom then had to reorder internally). Both arrays were live at
once. Because `present` is every unique non-zero label, this scaled with the
label count, not the study size.

Measured (12 segments, 150x256x256; `docs/scan_reports/probes/probe_seg_payload_memory.py`):

| | live at peak | process peak |
|---|---|---|
| before | 236 MB | 226 MB |
| after | **118 MB** | **122 MB** |

Extrapolated, the old code needed ~24.5 GB for a TotalSegmentator `total` result
(117 structures, 512^2 x 400) — an OOM kill on exactly the flagship AI workflow.

Fix: `_segment_pixel_payload()` fills the final `(z, y, x, segment)` array one
channel at a time, so the peak is `(segments + 1) x volume` and the result is
C-contiguous. Content is byte-identical; that equivalence is asserted against
the old construction in `test_seg_payload_matches_legacy_layout`.

### M2 — slice buffers were never released after stacking a volume

`medview/volume_preparation.py:545`, `medview/main_window.py:265`/`:2738`.

`prepare_series_volume()` decodes **every** slice to build its float32 volume;
that volume is a complete second copy of the same voxels. The only release path
was the display LRU (`old_img.modality_pixels = None`), which touches displayed
slices only, so every study held ~2x its volume for the whole session.

Measured on a real `prepare_series_volume()` run, 120 slices of 512^2 at 1 mm
(`docs/scan_reports/probes/probe_volume_memory.py`):

```
volume 125.8 MB | slices still holding decoded pixels: 120/120 = 125.8 MB
RSS after volume built: 294.8 MB      duplication factor: 2.00x
```

i.e. ~1.26 GB for a routine 600-slice CT before MPR/segmentation allocate
anything (volume + labels + compressed undo on top).

Fix: `release_stacked_slice_pixels(images, keep=...)` drops the redundant
buffers, taking the same per-image lock as `ensure_pixels_loaded()` so it cannot
race the cine prefetch thread. It is wired into
`MainWindow._remember_prepared_volume` (the single choke point for installing a
prepared volume) and keeps the displayed frame resident because measurements and
the cursor read that array directly. Resampled volumes release the union of
`images` and `source_images`, since both duplicate the stacked grid.

Verified (`docs/scan_reports/probes/probe_release_pixels.py`): slice buffers **125.8 MB -> 1.0 MB**
(exact bytes; 99% reclaimed), the kept slice stays resident, and every released
slice re-decodes to values byte-identical to the corresponding volume slice.

Safe because decoding is already lazy and idempotent. Two callers assumed
"decoded" meant "usable" and were made self-healing:
`MPRWorkstation._build_volume` and `SegmentationDialog._build_volume` now retry
with `decode_missing=True`; the SEG-export source fallback now selects by
dataset presence (with per-instance de-duplication) instead of requiring pixels.

Trade-off, stated explicitly: after the volume is built, scrolling re-decodes
slices from disk instead of reusing pinned buffers — the same cost as opening
the series, bounded by the existing 128-entry LRU. Memory is halved for it.

### B1 — invalid `PixelSpacing` became a silent `1e-6` mm

`medview/mpr/volume_geometry.py:356-357` (was):

```python
spacing_row = max(1e-6, _safe_float(ps[0], 1.0))
```

`max(1e-6, nan)` returns `1e-6` (NaN compares false), so `0`, `NaN` or `inf`
became a plausible-looking tiny number with **no warning at all**.

Measured before the fix:

```
single NaN-spacing slice -> row: 1e-06 col: 1e-06 slice: 1.0
warnings: []
=> a 200 px caliper reads 0.0002 mm
```

`PixelSpacing = 0\0` is common in the wild (anonymisers zero it; some CD and
third-party exports write it), and the 2-D path had the mirror problem: `0.0`
was dropped silently while `NaN` rendered "nan mm".

Fix: a single validation point, `dicom_loader._valid_pixel_spacing()`, applied
to the dataset value, the shared and per-frame functional groups, and the
per-frame decode override. Unusable spacing is reported as *unknown* (`None`),
which the existing measurement code already renders in pixel units. The geometry
layer mirrors this in `_usable_spacing_pair()`, uses a documented 1.0 mm
placeholder (never `1e-6`), sets the new `VolumeGeometry.pixel_spacing_valid =
False`, and appends an explicit warning so the existing geometry banner shows
it. An invalid top-level value no longer prevents reading a valid shared
functional-group value.

Verified end-to-end with real files (`docs/scan_reports/probes/probe_spacing_e2e.py`):

```
valid 0.7/0.8  pixel_spacing=(0.7, 0.8)  -> 140.000 mm x 160.000 mm
zero 0/0       pixel_spacing=None        -> pixel units only (no mm)
one zero 0.7/0 pixel_spacing=None        -> pixel units only (no mm)
nan            pixel_spacing=None        -> pixel units only (no mm)
missing        pixel_spacing=None        -> pixel units only (no mm)
```

---

## 2. Rejected / verified non-issues

Recorded so they are not "fixed" later by mistake:

- `_IMAGE_DECODE_LOCKS` is a `weakref.WeakKeyDictionary` over a
  `@dataclass(eq=False)` (identity hash). Ran it: 50 images -> 50 locks -> 1
  after GC. Correct by design.
- `MaskHistory` (full-array copies, no byte cap) is **dead code** — zero call
  sites; its docstring says so.
- `B023` closures in `volume_preparation.py:398-405` are invoked inline, not
  deferred. Benign (kept as a refactor hazard).
- ruff's 3 x `F821` in `sdf_mesh_builder.py:133-137` are **false positives**;
  AST inspection shows the enclosing `build_sdf_mesh_assets` binds both names.
- The 3-D/SDF path already budgets by bytes (`max_working_bytes`/`max_voxels`)
  and the resampler validates `voxel_count` before allocating — the standard the
  rest of the code now meets.

## 3. Second pass — the remaining findings, now fixed

### S1 — no validation of the declared image size before decode

`medview/dicom_loader.py`. Nothing reconciled `Rows x Columns x NumberOfFrames`
with reality before pydicom allocated from the header, so a **694-byte** file
declaring `40000x40000` made the decoder attempt a 3.2 GB read:

```
crafted file size: 694 bytes; declared Rows*Cols = 1.6e9 -> naive int16 = 3.2 GB
metadata accepted: rows= 40000 cols= 40000
decode rejected: MemoryError        <- raised inside pydicom's reader
```

Fix: `_declared_size_error()` runs in `load_dicom_frames` before any buffer
exists, so it also protects the metadata-only scan (`defer_pixels=True`). Three
independent limits, set far above real clinical data:

| Limit | Value | Rationale |
|---|---|---|
| pixels per frame | 100 M | largest real frame is 4096x4096 mammography = 16.8 MP |
| total voxels | 1 G | largest real volume ~1000 frames x 512^2 = 262 M |
| declared vs file size | ratio 1000 | compression legitimately reaches 10-50x |

Verified: `40000x40000`, `60000` frames, and `20000x20000 RGB` are rejected with
readable messages; a 4096^2 declaration in a 632-byte file is rejected by the
file-size rule; a real 512^2 int16 file and a 300-frame 256^2 PET volume still
load.

### M3 — decoded-slice cache bounded by count, not bytes

`medview/main_window.py`. `_pixel_cache_max = 128` is dimensionally wrong: cost
per slice scales with the matrix, so 128 entries is 134 MB for 512^2 CT but
~2.1 GB for 2048^2 CR/DX/mammography. Fix: a 512 MB byte budget alongside the
entry cap, with the newest entry never evicted (it is the displayed frame, and
evicting it forces an immediate re-decode of the same slice).

Demonstrated on the test scenario (10 slices x 100 B, 250 B budget):

```
OLD (count only)     entries=10 bytes=1000 -> byte budget respected: False
NEW (count+bytes)    entries= 2 bytes= 200 -> byte budget respected: True
```

### M4 — archive temp dirs leaked forever

`medview/series_model.py`. `_collect_from_zip` created a `mkdtemp` directory per
archive and nothing ever removed it (proven: 6.5 MB per open, surviving process
exit). The extracted files are the source paths of the images, so they cannot be
deleted on return; they now carry a lifetime instead:

- registered and removed by `cleanup_extracted_archives()` on window close
  (also via `atexit` for non-GUI exits),
- leftovers from a crashed run are swept at startup by
  `sweep_stale_archive_dirs()` (age-based, deliberately *not* pid-based:
  `os.kill(pid, 0)` terminates the process on Windows),
- a rejected/failed extraction removes its directory immediately.

### B2 — archive errors were invisible

`_safe_extract_zip` raises precise security-relevant errors (path traversal,
symlink entry, too many files, size limit) and `_collect_from_zip` swallowed
every one, so a blocked attack looked identical to an empty archive. The `errors`
channel already existed end-to-end for per-file load failures; it is now threaded
through `collect_dicom_files` and surfaced by the scan callback. Verified: a ZIP
containing `../../escaped.dcm` reports
`Unsafe ZIP entry (path traversal)` and writes nothing outside the temp dir.

### T1 — dead AI-service contract tests

`ai_service/tests/test_experimental_bundle_adapters.py` called
`_run_experimental_ct_bundle_cli`, consolidated into `_run_supported_ct_bundle_cli`
in `90d46c0`. The five parametrized cases fail with `AttributeError`, so that
contract looked tested when it was not. The *same* five model ids and assertions
are already covered by `test_supported_ct_bundle_adapters.py`, so the duplicate
copy was removed; the unique opt-in-switch coverage was kept and extended to the
runtime setter (previously untested), with a fixture that prevents the
process-global switch leaking between tests.

AI service suite: 31 passed / 5 failed -> **34 passed, 0 failed**.

## 3b. Second-pass leftovers — now fixed as well

Both findings deferred from §3 are done; no open findings remain in this report.

### S2 — token compared with `!=`, and silent unauthenticated remote binds

Two halves, both fixed:

- **Timing oracle.** `ai_service/main.py` (HTTP middleware) and
  `ai_service/api/routes/ws.py` (WebSocket — it bypasses the middleware
  entirely) compared the supplied token with `provided != token`, leaking the
  length of a matching prefix through response timing. Both now call
  `ai_service/security.py::tokens_match()`, which uses `hmac.compare_digest` on
  UTF-8-encoded bytes. The encoding is deliberate: `compare_digest` raises
  `TypeError` on non-ASCII `str`, so a non-ASCII configured token would have
  crashed auth rather than failing closed. The helper also returns `False` when
  the expected token is empty, so an unconfigured token can never authenticate
  anybody (`compare_digest("", "")` is `True`).
- **Silent unauthenticated exposure.** `MEDVIEW_AI_ALLOW_REMOTE=1` with an empty
  `MEDVIEW_AI_TOKEN` used to start a network-reachable, unauthenticated service
  that accepts local filesystem paths. `ServiceConfig.finalize()` now raises
  `ValueError` for a non-loopback host without a token, naming the variable the
  operator must set. A deployment that genuinely wants that can say so with the
  new `MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE=1`. The loopback default still
  needs no token, so ordinary local use is unchanged.

The host check had to keep the old precedence — *rewrite a non-opt-in remote host
to loopback first, then refuse* — and the first attempt had them the other way
round, which turned the ordinary `ALLOW_REMOTE`-unset path into a hard error;
`test_remote_defaults_to_loopback_when_allow_remote_is_unset` caught it before
the commit.

Regression tests: `ai_service/tests/test_auth_hardening.py` (17 tests) — helper
semantics (exact / prefix / suffix / empty / non-ASCII), HTTP 401 vs 200 through
`TestClient`, the `/health` bypass, WebSocket close code `4401` for a bad header
and for a bad `?token=`, the accepted WS path, the four host/token configuration
combinations, and an AST check that both transports still call `tokens_match()`
and compare no token with `==`/`!=`. A timing side channel is not observable
from a unit test, so that structural check is what actually pins the fix.

### B3 — `B023` closures over loop variables

Five functions were defined inside loops and read the loop's variables instead of
binding them:

| Location | Variables |
|---|---|
| `medview/volume_preparation.py` `sample_assigned()` | `chunk_shape`, `world_x`, `world_y`, `world_z` |
| `medview/widgets/segmentation_dialog.py` `work()` — label-volume | `labels_ref` |
| ... `work()` — active-mask | `mask_at_request` |
| ... `work()` — active-mask from labels | `captured_labels`, `captured_active` |
| ... `work()` — empty-mask | `captured_shape` |

All five were safe as written because each closure is called synchronously
inside its own iteration, so this is a latent-bug fix rather than a live one: any
refactor that deferred the call (a queue, a thread, a callback list) would have
had every closure see the *last* iteration's values. Each now takes the value as
a keyword-capable default (`def work(progress=None, _labels_ref=labels_ref)`),
which leaves the call signature intact — `_run_array_task_sync` and the sampling
call sites pass the same arguments as before and the defaults supply the bound
values.

Regression tests: `tests/test_closure_binding.py` (4 tests) — a
`ruff --select B023` guard over both files (skipped when ruff is unavailable)
plus two behavioural tests that force the patient-grid resampling branch and
assert the interpolated volume still equals the analytic linear field, including
the legitimately-unsupported band that holds the background value.

## 3c. Still open

Nothing. Both leftovers above are fixed; §4 records the one prior finding that
was retired as not applicable.

## 4. Prior rounds re-verified

| Prior finding | Status | Evidence |
|---|---|---|
| C1 geometry clobber | present-fixed | only the dialog's own `getattr(self,'geometry')` (`segmentation_dialog.py:9820`) |
| C2 transposed ITK direction | present-fixed | `_itk_direction()` (`nifti_io.py:25`), used `:52`; `volume_export.py:184` |
| H1 median slice spacing / multi-frame fallback | present-fixed | `np.median(diffs)` (`volume_geometry.py:494`); fuzz: gaps `[7.5,2.5,2.5,2.5]` -> `2.5` |
| H2 anonymiser sequences | present-fixed | `test_anonymize_scrubs_sequences_and_dates` passes |
| H3 PACS C-MOVE false success | present-fixed | the three `test_move_series_*_status` tests pass |
| H4 pick-scaling in legacy MPR/3D views | **no longer applicable** | `slicer3d_window.py` was deleted (only a stale `__pycache__/*.pyc` remains); `MPRDialog.set_image` now sets `_image_size` from the unscaled source image and `_emit_pick` maps the display rect back into it, so picks are in source pixels. `MPRDialog` is export-only (not instantiated by `main_window`). No regression test needed; noted so a future round does not re-raise it. |

## 5. Verification

```
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q     # 221 passed, 6 skipped, 0 failed
python -m pytest ai_service/tests/ -q                    # 51 passed, 11 skipped, 0 failed
```

New regression tests: `tests/test_memory_and_spacing_fixes.py` (22 tests),
`tests/test_round3_resource_limits.py` (15 tests), `tests/test_closure_binding.py`
(4 tests) and `ai_service/tests/test_auth_hardening.py` (17 tests). Each was
confirmed to **fail** against the pre-fix code:

- SEG: reverting the helper to the old `moveaxis/astype` arrangement reproduces
  "resident growth 95.8 MB for a 50.3 MB payload" and non-contiguous output.
- Spacing: stashing the loader/geometry changes fails 8 of the spacing tests.
- Release: the helper is new, so its tests assert the safety properties
  directly (kept slice resident, released slices re-decode identically,
  idempotence, resampled source stack covered).
- S1: stashing the loader changes fails the three rejection tests (the two
  acceptance tests still pass, so the limits are not over-reaching).
- M3: the old count-only eviction keeps 1000 B against a 250 B budget.
- M4/B2/T1: new APIs, so the tests exercise the behaviour directly (dir removed,
  error reported, switch coverage green).
- S2: reverting `tokens_match` to `hmac.compare_digest` on raw `str` fails the
  non-ASCII test; deleting the remote-without-token refusal fails
  `test_remote_host_without_token_is_refused`.
- B3: restoring the committed `volume_preparation.py` fails the `B023` guard
  (1 failed / 3 passed) while the behavioural tests still pass — which is
  precisely why the lint pin is the regression test for a latent bug.

> Note on measuring this in CI: `ru_maxrss` is unusable for the SEG test — a
> child forked from a memory-heavy pytest process inherits an inflated
> high-water baseline, which silently *hid* the regression at first. The test
> therefore samples `VmRSS` from a thread while the payload is built.

Repro scripts used for the numbers above: `docs/scan_reports/probes/probe_seg_payload_memory.py`,
`docs/scan_reports/probes/probe_release_pixels.py`, `docs/scan_reports/probes/probe_volume_memory.py`,
`docs/scan_reports/probes/probe_spacing_e2e.py`.
