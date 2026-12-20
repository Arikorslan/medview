# Blank 3D Model viewport: experimental fix and recovery

The standalone **3D Model** window uses the existing VTK/Qt renderer, not the experimental Three.js preview. A message saying that a mask surface is ready confirms processing, not that the GPU successfully displayed it.

The Qt-managed VTK widget now disables VTK's native `WA_PaintOnScreen` attribute and passes resize events to the `QOpenGLWidget` base so Qt can maintain its composited framebuffer. This addresses plausible integration problems; it has not been validated on the user's Windows/NVIDIA system and does not prove the precise cause of a blank view.

A **Use CPU preview** button was added to the 3D controls as an explicit recovery option for silently blank GPU views. It switches to the existing lower-resolution NumPy/Qt renderer, retains the selected mask, resets the camera, and does not alter source segmentation data. The VTK backend remains present. The CPU preview can be slower and does not establish GPU success or clinical alignment.

The targeted VTK lifecycle, CPU preview, and organ workflow tests passed (25 tests). An attempt to run a desktop OpenGL test in this Linux sandbox could not start because the Qt xcb platform dependencies were unavailable. Windows rendering still requires verification.
