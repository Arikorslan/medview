# Deep-scan reports

This folder keeps the audit reports from deep scans of the codebase, in
chronological order. Each report records what was checked, the verified
findings with evidence (repros, numbers), and — once remediated — the fix
table and regression-test pointer.

| Round | Report | Scope | Status |
|-------|--------|-------|--------|
| #1 | (findings folded into [`../MEDICAL_GRADE_ROADMAP.md`](../MEDICAL_GRADE_ROADMAP.md) §2.1–2.6; regression tests in `tests/test_medical_grade_fixes.py`) | Geometry/units accuracy defects: anisotropic click→voxel mapping, measurement units, slice-label mapping, slice spacing, SEG/AI export geometry | Fixed (2.6 partially open: pixel padding, 60xx overlays, lossy indicators, GSDF) |
| #2 | [`SCAN_ROUND2_FINDINGS.md`](SCAN_ROUND2_FINDINGS.md) | Full-codebase audit: `MainWindow` geometry clobber, transposed ITK direction matrices, multi-frame/irregular slice spacing, anonymiser PHI leaks, PACS C-MOVE false success, AI auth 500→401, DICOM SEG position mapping, pick-scaling in legacy MPR/3D views, lint baseline | Fixed — regression tests in `tests/test_deep_scan_round2.py` |
| #3 | [`SCAN_ROUND3_FINDINGS.md`](SCAN_ROUND3_FINDINGS.md) | Memory-and-resource round: DICOM SEG export 2x peak (OOM at TotalSegmentator scale), slice buffers never released after stacking (2.00x duplication), invalid `PixelSpacing` clamped to 1e-6 mm, missing pre-decode size limits (694-byte file -> 3.2 GB), count-only slice cache, leaking archive temp dirs, swallowed archive errors, dead AI contract tests, timing-unsafe token comparison, silent unauthenticated remote binds, `B023` loop closures | All fixed — regression tests in `tests/test_memory_and_spacing_fixes.py`, `tests/test_round3_resource_limits.py`, `tests/test_closure_binding.py` and `ai_service/tests/test_auth_hardening.py` |

Conventions for future rounds:

- One Markdown file per round, named `SCAN_ROUND<N>_FINDINGS.md`, added to this
  folder (do not scatter scan notes under `docs/` root).
- Severity scheme: **Critical** = silent wrong clinical numbers / wrong
  exported geometry / PHI leak; **High** = visible wrong behaviour or crash
  path; **Medium** = robustness/consistency; **Low** = style/lint/dead code.
- Every finding must state where it is, what happens, and the evidence
  (ideally a repro or measured before/after), plus its fix and the regression
  test that guards it.
- Update this index table when a new report is added.
