# `medview.segmentation` (segmentation core)

This package holds segmentation data structures, algorithms, analysis, and IO helpers. The main UI is in `medview/widgets/segmentation_dialog.py`.

## Structure

- `engine/` — mask/label/segment/history/model objects (`SegmentationModel`, `MaskManager`, etc.).
- `algorithms/` — threshold, region growing, morphology, watershed, graph cuts, level sets, active contours.
- `analysis/` — volume/intensity statistics.
- `io/` — mask/label export-import:
  - `nifti_io.py` (NIfTI)
  - `nrrd_io.py` (NRRD)
  - `dicom_seg.py` (DICOM SEG; best-effort, requires highdicom/pydicom)
  - `mesh_export.py` (mesh/contour export helpers)
- `ai/` — segmentation+AI bridge/placeholders.

## Guidelines

- Keep algorithms UI-independent where possible (input arrays + params -> output mask).
- Preserve volume shape `(z, y, x)`.
- When writing masks, preserve spacing/origin/direction metadata when available.
- DICOM SEG requires source DICOM context (Study/Series/SOP/frame mapping) for full interoperability; validate with real datasets/PACS.

See `../../DEVELOPER_GUIDE.md`.
