# Bundled resource: `splash_brain_ct.png`

An 8 x 4 grid of 32 axial brain CT slices (192 px each), used by the startup
splash screen (`medview/splash.py`) for the cine animation. Grayscale, brain
window (WC 40 / WW 80), head cropped square, frames ordered skull base -> vertex.

## Source and provenance

- Derived from the publicly available, de-identified teaching study
  `RT^HEAD_NECK (Adult)` / series `HEAD/NECK 2.0 B30s` (patient pseudonym
  `HN_P001`), published on the Orthanc project's public demo server
  (https://orthanc.uclouvain.be/demo).
- This is a long-standing public teaching dataset, not a real patient record.
- Only pixel data for the brain slices is kept; no DICOM tags, identifiers or
  metadata from the source files are included in this image.

## Regenerating

The splash loads the atlas by slicing the PNG into 8 columns x 4 rows of
square cells, so any replacement image in the same grid layout works
(32 frames, equal square cells).
