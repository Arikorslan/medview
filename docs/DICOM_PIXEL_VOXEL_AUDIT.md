# DICOM pixel and voxel audit

**Purpose:** verify image values and patient-space geometry used by 2D/MPR, volume preparation, and segmentation. This change does **not** implement the separate organ/vessel/tumor 3D visualization feature. Synthetic tests are engineering regressions, not clinical validation.

## Corrections made

### Intensity decoding and display

- Grayscale decoding applies a DICOM `ModalityLUTSequence` when present, instead of also applying Rescale Slope/Intercept. Otherwise it uses the selected per-frame, shared Enhanced, or dataset-level rescale values.
- Enhanced multi-frame metadata carries per-frame or shared `ImageOrientationPatient`, per-frame patient positions, Pixel Spacing, and intensity transforms. Frame Content `DimensionIndexValues` are retained whether pydicom exposes a single value as a scalar or a multi-value sequence.
- The display path supports VOI LUTs for the stored/default presentation and the DICOM `LINEAR`, `LINEAR_EXACT`, and `SIGMOID` window functions. A user-adjusted window/level continues to override the stored VOI LUT.
- `MONOCHROME1` inversion is applied consistently by the native viewport, both MPR renderers, and segmentation composites; the user inversion toggle remains independent.

### Spatial geometry and measurements

- Slice/frame ordering uses the projection of `ImagePositionPatient` onto the image-plane normal from `ImageOrientationPatient`, including Enhanced per-frame/shared orientation. It does not rely on patient-Z ordering for oblique stacks. Legacy `SliceLocation`/instance ordering remains a warned fallback where patient positions are unavailable.
- Volume geometry retains the full 3-D patient-space slice-step vector, including in-plane shift from gantry tilt, and separately records perpendicular image-plane spacing. Patient-to-voxel mapping solves the full affine basis.
- Physical voxel volume uses the affine determinant. Segmentation volume summaries and mesh surface measurements use that basis rather than multiplying nominal spacings as if the axes were orthogonal.
- Spacing reports distinguish 3-D origin-step length from normal plane spacing and flag duplicate positions, missing positions, irregular gaps, and varying slice-step vectors.
- MPR plane-coordinate projection accounts for non-orthogonal in-plane axes; slab/CPR sampling no longer imposes a 0.5 mm minimum when source spacing is finer.

### Volume preparation and patient-axis resampling

- Regular patient-axis-aligned stacks keep their source grid. Stacks with irregular slice intervals, varying source matrices or Pixel Spacing, non-patient-axis orientation, gantry tilt/in-plane slice shift, or relevant orientation/step variation are resampled to a regular LPS patient-axis grid.
- Resampling samples every source frame using its own patient position, orientation, Pixel Spacing, and actual pixel-array dimensions. It uses bilinear in-plane sampling and linear interpolation between source planes, with validity weighting at changing fields of view. Processing is chunked by 64 output rows.
- Resampling requires valid per-frame `ImageOrientationPatient`, explicit positive `PixelSpacing`, patient position (or a usable `SliceLocation` fallback), at least two readable grayscale slices, and a non-singular source geometry. Orientation changes over 15 degrees, duplicate/non-increasing planes, unsupported color frames, invalid geometry, or output grids above 120,000,000 voxels stop preparation with an error rather than silently creating a volume.
- `PreparedVolume.images` aligns display metadata with the output grid (representative original images); `PreparedVolume.source_images` retains the full sorted original stack. Consumers that need source references or source-frame identity must use `source_images` rather than assume one output slice per original DICOM instance.

### Acquisition partitioning

- Enhanced per-frame and classic metadata are read for temporal position, echo number/time, acquisition number, and cardiac trigger time.
- The series manager only splits on a varying acquisition dimension when every resulting group has at least two frames, each group has one frame per plane, and every pair of groups overlaps on at least 95% of the smaller group's planes within 0.1 mm. This supports exact and nested/near-nested reconstructions with different coverage extents. A varying acquisition number across non-overlapping portions of one stack, or a sparse overlap, is not by itself enough to split it.
- Remaining duplicate planes after grouping are rejected by volume preparation; ambiguous phases/echoes are not averaged or interleaved into one volume.
- A supplied header-only audit for a pancreatic CT series found 515 instances with two `AcquisitionNumber` groups: 183 and 332 frames. All 183 planes in the shorter group overlap the longer group; both have a regular 1.25 mm step and consistent orientation/Pixel Spacing. The revised generic grouping rule separated these as acquisition 1 (183) and acquisition 2 (332). Geometry preparation of both groups passed using synthetic pixel arrays reconstructed from the audit metadata. The original ZIP/pixel data were not available in the workspace for image-rendering or pixel-decoding validation.

### DICOM SEG geometry

- Resampled SEG export receives the output `VolumeGeometry` and original source datasets separately. It encodes the SEG on the output patient-space grid using a highdicom spatial volume, checks shape, orthogonality, study, and Frame of Reference consistency, and retains references to the original instances.
- SEG import constructs the SEG patient-space volume/affine and maps labels onto the active volume grid with nearest-neighbour sampling. For resampled active volumes, the UI disables source-frame-index fallback; if patient-space mapping fails, it reports the failure rather than assigning source indices to output slices.
- For non-resampled volumes, the existing source-frame/SOP/position mapping remains available. SEG import/export still depends on highdicom and requires validation against real-world systems before clinical or PACS use.

## Regression coverage and verification

`tests/test_dicom_intensity_geometry_regressions.py` covers modality LUT precedence, Enhanced shared transforms/orientation, VOI LUT and VOI window functions, MONOCHROME1 parity, oblique sorting, duplicate-plane warnings/rejection, gantry-tilt affine round trips and determinant-based voxel volume, irregular-grid interpolation, varying matrix/Pixel Spacing, source-image retention, acquisition partition safeguards, Enhanced temporal metadata, and resampled DICOM SEG export/import geometry and source references.

Latest verification from the project root:

- `PYTHONPATH=. pytest -q` — **132 passed, 28 warnings**.
- `ruff check . --select F` — passed.
- `python -m compileall -q medview tests` — passed.

The warnings are the existing Starlette/httpx and pydicom file-writer deprecations. Synthetic coverage does not establish clinical correctness; test with representative vendor data and review all geometry warnings before use.

## Remaining limitations

- Patient-space resampling supports 2-D grayscale source frames. Missing orientation/spacing/position evidence, color data, highly divergent orientations, ambiguous duplicate planes, singular geometry, and very large output grids are rejected rather than guessed.
- `SliceLocation` has no absolute patient origin; using it when `ImagePositionPatient` is absent is explicitly approximate. Some poorly populated Enhanced objects may not provide enough dimension/position evidence for automatic acquisition grouping.
- Resampling changes the voxel grid and interpolates intensity values; it is not a substitute for reviewing the source acquisition. The UI retains original source images for references, but downstream exports and measurements should be checked on the output grid.
- No clinical, regulatory, or PACS interoperability validation is implied by these code tests. Review geometry, labels, and DICOM SEG behavior with qualified users and representative clinical systems before clinical deployment.
