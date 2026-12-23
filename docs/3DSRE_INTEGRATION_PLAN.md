# Segmentation and mesh reconstruction scope

MedView retains DICOM, NIfTI and NRRD segmentation workflows, including TotalSegmentator results, manual editing, 2D MPR review, provenance, and mask export. The in-app 3D rendering subsystem has been removed.

Mesh reconstruction and file export remain separate from segmentation and from rendering. The reconstruction path consumes source masks and explicit patient-space geometry, records processing settings and warnings, and must not modify source masks. Supported mesh output formats are handled by the existing export code. Inspect exported meshes with an external viewer if visualization is required.

The reconstruction implementation and geometry tests are not evidence of clinical validity. Continue to compare derived geometry with source slices and preserve original labels.
