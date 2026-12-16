# Deep-scan reports

This folder keeps the audit reports from deep scans of the codebase, in
chronological order. Each report records what was checked, the verified
findings with evidence (repros, numbers), and — once remediated — the fix
table and regression-test pointer.

| Round | Report | Scope | Status |
|-------|--------|-------|--------|
| #1 | (findings folded into [`../MEDICAL_GRADE_ROADMAP.md`](../MEDICAL_GRADE_ROADMAP.md) §2.1–2.6; regression tests in `tests/test_medical_grade_fixes.py`) | Geometry/units accuracy defects: anisotropic click→voxel mapping, measurement units, slice-label mapping, slice spacing, SEG/AI export geometry | Fixed (2.6 partially open: pixel padding, 60xx overlays, lossy indicators, GSDF) |
| #2 | [`SCAN_ROUND2_FINDINGS.md`](SCAN_ROUND2_FINDINGS.md) | Full-codebase audit: `MainWindow` geometry clobber, transposed ITK direction matrices, multi-frame/irregular slice spacing, anonymiser PHI leaks, PACS C-MOVE false success, AI auth 500→401, DICOM SEG position mapping, pick-scaling in legacy MPR/3D views, lint baseline | Fixed — regression tests in `tests/test_deep_scan_round2.py` |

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
