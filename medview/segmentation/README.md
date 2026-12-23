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
- `mesh_reconstruction.py` — independent NIfTI mask → patient-space mesh/GLB reconstruction and export (not an in-app viewer). The default binary-mask Marching Cubes path is unchanged; callers may opt into physical-space SDF zero-level extraction with `MeshBuildOptions(surface_method="sdf", sdf_sigma_mm=...)`. SDF sigma affects derived mesh output only and must be compared with the unchanged source mask/slices; it is not a mask-editing operation or clinical accuracy guarantee. Mesh reconstruction/export does not open a 3D rendering window; inspect exported files with an external tool if needed.
- `ai/` — segmentation+AI bridge/placeholders.

## Guidelines

- Keep algorithms UI-independent where possible (input arrays + params -> output mask).
- Preserve volume shape `(z, y, x)`.
- When writing masks, preserve spacing/origin/direction metadata when available.
- DICOM SEG requires source DICOM context (Study/Series/SOP/frame mapping) for full interoperability; validate with real datasets/PACS.

See `../../DEVELOPER_GUIDE.md`.
