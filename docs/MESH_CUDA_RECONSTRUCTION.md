# Experimental CUDA SDF reconstruction

The mesh reconstruction API offers CPU and optional CUDA SDF computation. CUDA is an opt-in NVIDIA/CuPy compute path; it is independent of display/rendering. It requests an isotropic grid at the smallest source voxel spacing without automatically reducing its resolution. SDF distance transforms and Gaussian smoothing run on CUDA; six-connected component counts for the entire cropped source grid and the reconstructed field sampled back onto that grid also run on CUDA. Resampling, surface extraction, export and other mesh QA still use the CPU. Source masks and patient-space geometry are not changed.

## Set up on Windows

1. Use an NVIDIA GPU with a working compatible NVIDIA driver. A graphics-capable GPU is not necessarily CUDA-capable. This implementation does not support AMD, Intel or Apple GPU compute.
2. Use the viewer's **Install CUDA 12.x support** action, which installs `cupy-cuda12x[ctk]` into MedView's Python environment, including NVIDIA's CUDA component wheels such as NVRTC. This avoids relying on a system-wide toolkit DLL being discoverable. A compatible NVIDIA driver and GPU are still required. For a manual setup, use the official CuPy instructions at https://docs.cupy.dev/en/stable/install.html and keep CUDA runtime/NVRTC component versions matched.
3. Launch MedView, add an organ, select an SDF profile, then choose **CUDA** in the organ's compute control. The QA panel identifies the backend, device, target spacing and component counts. If CUDA cannot load its runtime/compiler libraries (including missing NVRTC DLLs), MedView automatically retries the same SDF reconstruction on CPU, marks the active backend as CPU and remembers CPU as the default. Other reconstruction/QA failures retain the previous surface and report the reason.

## Limits and interpretation

* Maximum target grid: 24 million voxels; padded SDF host output: 128 MB. A GPU stage is preflighted using a conservative *heuristic* budget of at most 35% of current free VRAM, capped at 3 GB. This is not a guarantee against out-of-memory errors. CPU memory for input, resampling, mesh extraction, QA, the embedded browser and other processes is additional and not bounded by these limits. Complex reference masks also face existing crop and surface-complexity guards. A fine-grid request may be refused even with a CUDA GPU; no coarser result is substituted.
* Components are counted with 6-connectivity in the cropped source grid, comparing the original with the SDF sampled back at source voxel centers. A detected count or mesh Euler-number change rejects the update. Matching counts and Euler numbers **do not prove** that individual small structures, holes, boundaries or clinical anatomy were preserved. The component check does not independently verify the final smoothed mesh.
* Cancellation is cooperative between stages and between component label operations, not during a running CUDA kernel, mesh extraction or other long library call. Wait for the current operation to finish.
* Experimental visualization only, not clinically validated. Compare with original slices and the original surface, especially around small structures and image boundaries.

## Verification status

Automated tests include simulated CUDA operations backed by NumPy/SciPy, error paths, and an optional real-CUDA numerical comparison that skips if CuPy/CUDA is unavailable. **No actual NVIDIA GPU, CUDA driver, CuPy installation or target Windows system was available in the development environment.** Real-device numerical parity, GPU memory use, responsiveness and clinical alignment remain to be tested on the target machine with matched imaging. The CPU reconstruction path remains available; mesh output is written to files and is not displayed in MedView.
