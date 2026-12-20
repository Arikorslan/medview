# Feature Status (vs. "Professional Desktop DICOM Viewer – Feature Specification")

> **Docs:** [README](../README.md) · [Setup](SETUP_ENVIRONMENT.md) · [Build](BUILD_NUITKA.md) · [Developer Guide](DEVELOPER_GUIDE.md) · [AI Service](AI_SERVICE.md) · [Feature Status](FEATURE_STATUS.md) · [Roadmap](MEDICAL_GRADE_ROADMAP.md) · [Scan Reports](scan_reports/README.md) · [Scripts](../scripts/README.md)

This document maps the requested specification to the current MedView codebase status.

Legend:
- ✅ Implemented (working in current MVP+ codebase)
- 🟡 Partially implemented / basic
- ⬜ Not implemented yet (planned)

> Important: This is a prototype/learning viewer. **Clinical diagnostic suitability must be established through documented validation and applicable regulatory requirements before making diagnostic-use claims.**

## 1. DICOM Import and Study Management
- ✅ Import individual DICOM files and folders (recursive scan, drag-and-drop)
- ✅ ZIP archive import (extract + scan)
- ✅ DICOMDIR import/parsing (referenced file resolution)
- 🟡 Recursive folder scanning (yes) and drag-and-drop (yes)
- ✅ Automatic patient/study/series/image organisation (in-memory index)
- ✅ DICOM metadata extraction and inspection (metadata panel + header parsing)
- 🟡 Series thumbnail generation (browser has series context; full thumbnail pipeline can be expanded)
- ✅ Duplicate detection (SOPInstanceUID/path)
- 🟡 Corrupted/incomplete study identification (file-level read errors reported; deeper study completeness checks pending)
- 🟡 Study search/filtering (study browser filter); favourites/recent studies ⬜
- ✅ Patient anonymisation (removes direct identifiers, scrubs nested sequences, zeroes dates/times, regenerates UIDs, strips private tags; not a full PS3.15 profile — review before sharing)
- ✅ Reliable image ordering using DICOM spatial metadata (ImagePositionPatient/SliceLocation/InstanceNumber)

## 2. Diagnostic Image Viewing
- ✅ Support CT/MRI/X-ray/ultrasound and other DICOM modalities (via pydicom pixel decode; compressed syntaxes need optional codecs)
- ✅ PET (PT) and nuclear medicine / radionuclide (NM, SPECT, planar) including multi-frame single-file studies (every frame is browsable as a slice; per-frame positions/scaling from functional groups; palette colour; legacy files without a DICM preamble)
- ✅ Window/Level adjustment
- ✅ Configurable modality-specific presets (Brain, Lung, Bone, Soft Tissue/Liver/Subdural/Abdomen-style set; extensible)
- ✅ Zoom, pan, fit-to-window and actual-size viewing
- ✅ Right-click "Adjust Size…" in MPR and segmentation slice views: width and height sliders (25–400 %) with optional aspect-ratio lock, to correct the displayed size/proportions of derived (non-original) views
- ✅ Image inversion, rotation and horizontal/vertical flipping
- ✅ Slice navigation and cine playback (Play / Space always starts from the first slice; playback is never blocked by error dialogs — undecodable slices are skipped and playback stops after repeated failures; slices are prefetched off the GUI thread so the pixel-cache eviction boundary mid-series no longer decodes on the GUI thread; window/level is not pushed into the segmentation workspace per frame; multi-frame ultrasound loops play frame-by-frame, including YBR 4:2:2 variants, mislabelled colour data and JPEG-compressed frames via the built-in image fallback)
- ✅ Per-view cine in the segmentation workspace: right-click a slice view (axial / coronal / sagittal) → Play Cine / Pause Cine and a Cine Speed submenu; playback animates only that view and stops when the dialog is hidden or closed
- 🟡 Multiple viewport layouts (single/dual/quad/custom) — architecture prepared; current UI uses a primary viewport (next UI pass)
- 🟡 Synchronized image navigation — basic groundwork; full multi-viewport sync pending
- 🟡 Crosshair and anatomical orientation indicators (MPR crosshairs ✅, 2D orientation labels ✅ when IOP present)
- 🟡 Multi-study and prior examination comparison — supported by loading multiple studies; dedicated compare layout pending

## 3. Measurement and Annotation Tools
- ✅ Linear distance measurements
- 🟡 Multi-segment distance measurements ⬜ (linear implemented)
- ✅ Angle measurements
- 🟡 Cobb angle measurements ⬜
- ✅ Rectangular and elliptical ROI
- 🟡 Circular and freehand ROI ⬜
- 🟡 Area and volume calculations (area in ROI ✅; volume ⬜)
- ✅ Pixel intensity and CT Hounsfield Unit analysis (cursor + ROI stats)
- ✅ Mean, minimum, maximum and standard deviation measurements
- 🟡 Text, arrow and freehand annotations ⬜
- 🟡 Lesion measurement and follow-up tracking ⬜
- 🟡 Persistent annotations and DICOM-compatible exports (in-session + PNG export ✅; persistent annotation files/DICOM SR/PR ⬜)

## 4. Advanced Image Reconstruction
- ✅ Multiplanar Reconstruction (MPR) (orthogonal, numpy-based)
- ✅ Axial, coronal and sagittal reconstruction
- ✅ Oblique MPR (in-plane rotation + coronal/sagittal tilt via the MPR workstation oblique viewport)
- 🟡 3D organ preview (Segmentation → **3D Organ View** opens axial/coronal/sagittal MPR plus a VTK 3D volume and separately colored surfaces for every non-empty visible label; active segment styling drives the MPR overlay, and a pick on the composite visible surface maps patient LPS back to the source volume and moves all three MPR sliders. Multi-label surfaces are extracted asynchronously in one discrete VTK pass. Origin, spacing and direction are propagated to VTK. Requires optional VTK; renders existing labels and does not automatically segment organs or detect lesions; the main-window 3D tab remains unwired.)
- ✅ Maximum Intensity Projection (MIP)
- ✅ Minimum Intensity Projection (MinIP)
- ✅ Average Intensity Projection (AIP)
- ✅ Slab reconstruction (slab thickness control)
- 🟡 Curved Planar Reconstruction (CPR) (centreline-point CPR workflow in the MPR workstation oblique viewport; basic — validate)
- 🟡 Volume cropping and clipping ⬜
- 🟡 3D surface rendering (interactive VTK surface in the Segmentation 3D Organ View; STL/OBJ/PLY/VTK export via marching cubes remains an optional scikit-image/SciPy path)

## 5. Segmentation and Image Processing
- ✅ Manual segmentation with brush and eraser (slice + 3D brush, freehand/polygon/rectangle/ellipse fill, undo/redo with compressed budgeted history)
- ✅ Threshold-based segmentation (presets + ROI; morphology: fill holes, keep largest)
- ✅ Region growing and connected component analysis (seed region growing, connected components)
- ✅ Watershed segmentation (gradient watershed on seeded ROI; morphological Chan–Vese active contour also available)
- ✅ Multiple segmentation labels and masks (per-label visibility, opacity, lock, rename, merge/delete, colour)
- ✅ 3D surface generation (STL / OBJ / PLY / VTK export via marching cubes when scipy/skimage available)
- ✅ Segmentation volume calculations (mm³ / cm³, voxel counts, bounding box, centroid in patient space — uses the volume geometry)
- 🟡 DICOM SEG import and export (export/import implemented with highdicom; per-segment algorithm provenance MANUAL/SEMIAUTOMATIC/AUTOMATIC recorded in export and preserved on import; frame mapping by SOP UID or ImagePositionPatient)
- 🟡 AI-assisted segmentation (local service; MONAI spleen-bundle target plus optional TotalSegmentator CT `total` / MR `total_mr`; fake-CLI tests cover routing/cancellation/labels; real model weights and clinical performance not validated)

## 6. DICOM Networking and PACS Integration
- 🟡 DICOM C-STORE ✅ (send current DICOM), C-FIND ✅, C-MOVE ✅ (function/UI basic; final DIMSE status now checked — failures no longer report success), C-GET ✅
- ⬜ DICOMweb QIDO-RS, WADO-RS and STOW-RS
- ✅ Remote PACS server configuration (AE/host/port)
- ✅ AE Title, IP address and port configuration
- ✅ Connection testing (C-ECHO)
- ✅ Study querying and retrieval
- 🟡 Study transmission and storage (C-STORE implemented; workflow polish pending)
- 🟡 Transfer progress monitoring (basic status messages)
- ⬜ Failed-transfer retry mechanisms
- 🟡 Secure network communication (depends on deployment/PACS config; TLS/DICOMweb security hardening pending)

## 7. Reporting and Documentation
- ⬜ Study notes and clinical findings editor
- ⬜ Structured reporting templates
- ⬜ Findings and impression sections
- 🟡 Automatic insertion of measurements (measurement panel shows values; report insertion pending)
- 🟡 Report preview and PDF export ⬜
- ✅ Image snapshots embedded/exported as images (PNG/JPEG export)
- ⬜ Previous examination comparison report
- ⬜ Report history
- ⬜ DICOM Structured Reporting (SR) support

## 8. Patient and Data Management
- 🟡 Local patient and study database (in-memory index implemented; SQLite persistence planned)
- ✅ Hierarchical patient/study/series management
- 🟡 Configurable DICOM storage directories (download folder configurable in PACS dialog; global settings pending)
- ✅ Patient and study search/filter
- ⬜ Patient merging with safeguards
- ✅ Data anonymisation (identifiers removed, nested sequences scrubbed, dates zeroed, UIDs regenerated, private tags stripped; basic — not a full PS3.15 profile)
- ⬜ User accounts and role-based access control
- ⬜ Audit trails and activity logging
- ⬜ Database backup and restoration
- 🟡 Storage integrity verification (file read/parse errors surfaced; checksum/integrity DB pending)
- ✅ Original DICOM files preserved as immutable source data (exports create copies)

## 9. Professional Workflow and Usability
- ✅ Configurable keyboard shortcuts (core shortcuts implemented; UI editor pending)
- 🟡 Customisable toolbars and layouts (toolbar/panels present; full customization pending)
- 🟡 Multi-monitor support (Qt supports; dedicated workspace handling pending)
- ⬜ Hanging protocols
- ⬜ User-specific workspaces
- 🟡 Multiple study comparison (load multiple studies; side-by-side compare layout pending)
- ✅ DICOM metadata inspector
- ✅ Image export (PNG, JPEG) and DICOM copy export
- ✅ Offline operation
- ✅ Fast startup splash screen that matches the app's UI (light/dark theme surfaces, accent and status-bar colours, viewer-style viewport panel) with an animated cine sweep through real axial brain CT slices, plus a smooth eased progress bar and stage messages while the interface loads in the background
- ⬜ Plugin architecture
- 🟡 Configurable application preferences (basic; persistent settings file pending)
- ⬜ Internationalisation support

## 10. Reliability and Image Accuracy
- 🟡 Correct handling of DICOM transfer syntaxes and compression (pydicom + optional codecs; coverage depends on installed codecs)
- ✅ Correct interpretation of signed and unsigned pixel data (PixelRepresentation handling)
- ✅ Bits Allocated, Bits Stored and High Bit handling (read/used in pipeline metadata)
- ✅ Rescale Slope and Rescale Intercept
- ✅ Modality LUT and VOI LUT (linear VOI)
- ✅ MONOCHROME1 and MONOCHROME2
- 🟡 RGB and YBR colour images (RGB/basic color handling ✅; full YBR conversion coverage pending)
- 🟡 Multi-frame DICOM support (first frame supported; frame navigation pending)
- 🟡 Enhanced CT and MRI support (basic loading where pydicom/numpy decode works; full enhanced workflow pending)
- 🟡 Pixel padding handling ⬜ (planned)
- 🟡 Correct image orientation and position (ordering + orientation labels basic; full geometry/orientation matrix pipeline pending)
- 🟡 Accurate pixel spacing and slice geometry (used for measurements/MPR spacing; full geometry validation pending)
- ⬜ DICOM Grayscale Standard Display Function (GSDF) calibration
- ✅ Separation of stored, modality-transformed and display-transformed pixel values (pipeline in code)

## 11. Performance and Resource Management
- ✅ Asynchronous DICOM loading (background thread for folder loads)
- 🟡 Background metadata extraction (deferred pixel loading; dedicated metadata worker/indexing pending)
- ✅ Lazy image loading
- ✅ Memory-aware caching (LRU pixel cache)
- ⬜ GPU-accelerated rendering
- 🟡 Multithreaded image processing (loading/background ops; broader pipeline parallelism pending)
- 🟡 Progressive thumbnail generation ⬜
- 🟡 Cancellation of long-running operations (load cancel supported; broader cancel support pending)
- ⬜ Memory usage monitoring UI
- ✅ Graceful handling of failed imports
- ⬜ Application crash recovery

## 12. Testing and Quality Assurance
- ⬜ Valid and malformed DICOM testing suite
- 🟡 Pixel interpretation validation (manual/smoke checks done; automated tests pending)
- 🟡 Spatial orientation and positioning validation (synthetic LPS/gantry-tilt tests; reference-DICOM coverage pending)
- 🟡 Measurement accuracy testing (manual/smoke checks done)
- 🟡 MPR correspondence testing (synthetic linked-pick and overlay regression tests; reference-viewer validation pending)
- 🟡 Automated synthetic tests cover patient-space VTK affine/gantry tilt, clipping bounds, LPS camera sides, active-mask MPR overlay, multi-label surface extraction/color lookup, async installation, surface picking and linked crosshair mapping; reference-viewer and clinical validation remain outstanding
- ⬜ Compressed image compatibility testing matrix
- ⬜ Multi-frame testing
- ⬜ Large-study performance testing
- ⬜ Interrupted import and recovery testing
- ⬜ Data integrity verification suite
- ⬜ Comparison against established reference viewers such as 3D Slicer

## 13. Recommended Technology Stack (alignment)
- ✅ Python 3.12+ (codebase compatible with Python 3.10+)
- ✅ GUI: PySide6 (Qt-based; PyQt6 also compatible in principle)
- ✅ DICOM parsing: pydicom
- 🟡 DICOM compression: GDCM/pylibjpeg (optional integration supported via environment)
- 🟡 Medical image processing: SimpleITK (not yet integrated)
- 🟡 2D/3D rendering: NumPy for MPR; optional VTK is integrated in the Segmentation 3D Organ View, but not in the main-window 3D tab
- ⬜ 3D convenience layer: PyVista
- ✅ Numerical processing: NumPy (SciPy optional/not required yet)
- ⬜ Segmentation: scikit-image (available in environment; not yet wired into UI)
- 🟡 Database: SQLite (planned for persistent study index/audit; not yet wired)
- ⬜ Data validation: Pydantic
- ⬜ Testing: pytest suite
- ✅ Logging: Python logging (basic; can be expanded)
- ⬜ Packaging: PyInstaller

## 14. Development Priorities (status)
- **Phase 1 – DICOM Foundation:** ✅ Mostly complete (import/parsing/org/metadata/ordering/duplicates/basic DICOMDIR+ZIP)
- **Phase 2 – Diagnostic Viewer:** ✅ Mostly complete (2D render, W/L, zoom/pan, slice nav, measurements, cine; multi-viewport pending)
- **Phase 3 – Advanced Visualization:** 🟡 Partial (orthogonal MPR + MIP/MinIP/AIP/slab ✅; oblique/3D/CPR pending)
- **Phase 4 – Clinical Workflow:** 🟡 Partial (export/anonymize/compare basics; reporting/workspaces/persistence pending)
- **Phase 5 – PACS and Enterprise Capabilities:** 🟡 Partial (C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE ✅ basic; DICOMweb/RBAC/audit/backup pending)
- **Phase 6 – Advanced Modules:** ⬜ Not started

## Notes on "all features met"
The codebase now includes working implementations for the core viewer workflow and several advanced features (lazy loading/LRU, MPR+MIP/MinIP/AIP, PACS C-ECHO/C-FIND/C-GET/C-MOVE/C-STORE, anonymization, exports, icon UI).
Some items in the full professional spec (the main-window 3D tab, DICOMweb, SR export, RBAC/audit DB, hanging protocols, reference-viewer QA, and regulatory-grade GSDF/calibration) are **not fully implemented yet** and require additional development and formal validation. The Segmentation → 3D Organ View can display current visible label surfaces together, but this prototype has not been validated for clinical use and does not automatically detect lesions. Status entries above were reconciled with the code in the deep-scan round #2 pass — see [scan_reports/SCAN_ROUND2_FINDINGS.md](scan_reports/SCAN_ROUND2_FINDINGS.md).
