# Exporting and restoring all segmentation masks

MedView's **Export NIfTI Labelmap (.nii.gz)** saves the complete multi-label volume in one file: background is 0 and each segment keeps its integer label value. The companion `<filename>.nii.gz.summary.json` stores segment names, colors, visibility/lock state, voxel counts, source/geometry summary, and export details. Keep both files together when moving the segmentation.

To restore a saved segmentation without rerunning AI:

1. Load the matching source volume/series in MedView.
2. In the segmentation workspace, choose **Import Mask (NIfTI/NRRD/NPZ/NPY)** and select the exported `.nii.gz` labelmap. The integer labels are imported into the multi-segment model; when the summary sidecar is beside the NIfTI, segment names and display properties are restored.
3. Confirm the volume geometry/shape matches the source used for export. MedView rejects a shape mismatch rather than silently resampling or shifting the masks. Review any geometry warning before proceeding.
4. Choose **Load all 3D** to build surfaces for every non-empty segment from the imported labelmap. Surface smoothing changes display meshes only; it does not modify the source masks.

The NIfTI labelmap and sidecar are separate files. If either is renamed, keep the exact `.nii.gz` filename and its appended `.summary.json` companion together. The labelmap alone still retains voxel labels, but segment display names/colors may fall back to defaults if the summary is missing.

This is a data-preservation workflow, not a claim of clinical validation. Verify alignment and resulting surfaces against the source study.
