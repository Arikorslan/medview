# Alerts and diagnostic logs

MedView writes diagnostic logs locally for each application run, in `~/.medview/logs/` (on Windows, this is typically `C:\Users\<your-user>\.medview\logs\`). A new uniquely named log is created at startup. The current run can rotate into up to three files of about 4 MiB each; older runs are not automatically deleted. Manage retention according to your organisation's policy.

The alert's **Copy session logs** button, or **Help → Copy session logs**, copies the retained log segments for the current run after a privacy reminder. Nothing is automatically uploaded. If local log creation fails, the copy operation says logging is unavailable; check standard error and folder permissions.

**Privacy:** Logs and exception details may contain patient information, paths, identifiers, hostnames, tokens or other sensitive information. Do not paste them into an unapproved service. Review and redact before sharing, and protect the log folder with appropriate operating-system permissions and encryption. On POSIX systems the application requests a private directory and file mode; Windows access is governed by the user's inherited folder ACLs. There is no guarantee that sensitive information is automatically removed.

Python logging records at all severity levels and unhandled Python main-thread and threading exceptions are captured. Python `warnings` (for example pydicom's VR validation warnings on files with non-conformant metadata) are routed into the session log instead of the console. Background worker threads are stopped at close and kept referenced until they finish, so closing a window while a load or AI call is still running no longer produces a `QThread: Destroyed while thread is still running` abort. Key load and mask actions and converted alerts are recorded. This does not yet instrument every operation, every handled exception, Qt/C++ crashes, external processes, or every third-party or system dialog. The separate AI service maintains its own diagnostics and is not automatically included in the GUI session log. Do not treat absence of an error in the log as evidence of correct image display, geometry, measurements or clinical safety.

## Responsiveness during import

DICOM metadata reads, volume preparation, and mask/session file preparation run in background workers. Their progress callbacks can be frequent (for example, once per slice or array chunk), so the GUI now coalesces progress-bar updates to at most 20 per second while still checking cancellation on every callback and delivering a final determinate update. This avoids flooding Qt's event queue during large imports. It does not rule out CPU or memory pressure, graphics-driver stalls, or other blocking work. When reporting a remaining freeze, note whether it occurs during DICOM folder/file scanning, metadata indexing, volume preparation, mask/DICOM SEG import, or session restore, and include the volume dimensions and reviewed/redacted session logs if permitted.

## Diagnosing a blank 3D viewport (Windows / Linux / VTK)

The interactive 3D view first tries VTK through a Qt-managed `QOpenGLWidget` context. If VTK is absent, Qt cannot create a valid context, or VTK rendering fails, it switches to an independent NumPy/Qt CPU preview. That preview is lower resolution and can be slower; it retains volume presets, binary/multi-label overlays, clipping, camera buttons, mouse orbit/pan/zoom, segmentation picking, and screenshots, but is not pixel- or feature-identical to VTK. A successful CPU-preview check does not establish that the GPU or VTK path works.

The Segmentation workspace's **3D Organ View** and **Pop Out 3D** focus on the active segment as a single surface, rather than displaying every label in the multi-label map. Surface smoothing is display-only: the underlying segmentation used for MPR overlays, statistics, and export is unchanged. VTK applies a smoothed polygon mesh when that backend is available; the CPU fallback uses a lightweight smoothed mask preview and remains less detailed.

From the MedView project directory, run the diagnostic with the same Python environment used to launch the application:

```powershell
python .\scripts\diagnose_3d_render.py
```

To check a local segmentation mask instead of the built-in synthetic sphere:

```powershell
python .\scripts\diagnose_3d_render.py --mask C:\path\to\mask.npy
```

The script reports mask validation, the application's NumPy-to-VTK conversion and extracted surface geometry when VTK is installed, an independent CPU-preview render, QVTK actor installation, Qt's default surface format and context-sharing attribute, the actual VTK render-window class, `ReportCapabilities()` output, VTK render errors, and `nvidia-smi` GPU/driver details when that command is available. A valid mesh, a successful CPU preview, and a working OpenGL/WGL/GLX context are separate checks. When Qt cannot create a context, the diagnostic waits for the automatic CPU fallback and avoids installing VTK actors into the known-bad context. It does not change the application's OpenGL settings, suppress VTK errors, or upload the mask. Optional NIfTI input requires the already-installed `SimpleITK` package; no dependency is installed by the diagnostic.

Exit codes: `0` means the mask/surface, Qt/VTK context, actor rendering, and resize/hide/reopen cycles passed; `1` means the CPU preview passed but VTK context/rendering/lifecycle was not fully verified (including when VTK is not installed); `2` means mask validation or available VTK surface extraction failed; `3` means mesh setup or actor installation failed; `4` means the independent CPU preview failed. Keep the full JSON output, VTK standard-error output, Python/VTK/Qt versions, and GPU/driver information together when investigating. Review and redact file paths or other sensitive details before sharing any diagnostic output. An offscreen/remote session or a Linux run does not validate a Windows WGL failure, and an offscreen session does not validate a hardware-backed GLX path; run the diagnostic on the affected device and its actual desktop graphics session.

This prototype is not validated or cleared for clinical diagnosis. Clinical use requires formal risk management, verification/validation, security and privacy controls, regulatory assessment and appropriate human review.
