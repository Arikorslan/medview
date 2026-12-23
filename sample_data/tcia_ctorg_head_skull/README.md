# CT-ORG head/skull CT sample — case 132

## Files

- `head_ct_case132.nii.gz` — cropped CT volume, NIfTI-1, 512 × 512 × 49 voxels.
- `head_ct_case132_labels.nii.gz` — matching CT-ORG multi-label mask, same shape and physical grid.
- `head_ct_case132_dicom.zip` — equivalent 49-slice, uncompressed DICOM CT series for viewers whose open workflow expects DICOM.

The crop uses original source slices 250–298 inclusive (49 slices) from `volume-132.nii.gz` and `labels-132.nii.gz`. The original affine/orientation was retained and translated to the crop origin. Source voxel spacing is approximately 0.977 × 0.977 × 3.27 mm. The crop includes the head/skull and upper neck. This is a research/demo CT, not a clinical reference scan; slice spacing is 3.27 mm, so a 3D bone surface may appear less smooth than a thin-slice head CT.

Label values in this crop:

- 0: background
- 3: lungs
- 5: bone
- 6: brain

The scan/mask pair was checked for matching dimensions, spacing, affine, finite CT values, and the expected bone and brain labels. The CT intensity range in the crop is −3024 to 3071. This is a cropped sample, not the original full-body case. The DICOM ZIP was independently checked to contain 49 readable CT slices with the same 512 × 512 matrix and 3.27 mm slice spacing; voxel intensities are stored as signed 16-bit HU with rescale slope 1 and intercept 0.

## Provenance and attribution

This case is from **CT-ORG: CT volumes with multiple organ segmentations**, originally published by The Cancer Imaging Archive (TCIA), DOI [10.7937/tcia.2019.tt7f4v7o](https://doi.org/10.7937/tcia.2019.tt7f4v7o). TCIA lists the collection under CC BY 3.0 and provides the official collection page at <https://www.cancerimagingarchive.net/collection/ct-org/>.

For practicality, the individual source NIfTI was retrieved from a public copy of CT-ORG on Hugging Face, `MedOtter/ct-org` (files `volumes/volume-132.nii.gz` and `labels/labels-132.nii.gz`), rather than through TCIA's full Aspera package. Thus, the dataset is TCIA-origin, but this file transfer was via that public mirror. The original source NIfTI files are not included here.

Required dataset citation:

> Rister, B., Shivakumar, K., Nobashi, T., & Rubin, D. L. (2019). *CT-ORG: A Dataset of CT Volumes With Multiple Organ Segmentations (Version 1)* [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/tcia.2019.tt7f4v7o

Follow TCIA's data usage policy, preserve attribution, and do not attempt participant re-identification.

## SHA-256

- CT: `9f198bdb90bd161615a066a45dc81bfe6d39ca3a7bc538f40254d19ad9c2b6fd`
- Labels: `cd5bed150daaa950098efb6fd55ba20e1552b6c559983ba635a1bd0312292b1c`
- DICOM ZIP: `bfc153ed007e16e7448d7d98d87cce16682ae8973561eeae8cfec57a848a14a8`
