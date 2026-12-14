# Build MedView as a standalone Windows EXE using Nuitka.
# Run from the project root:
#   powershell -ExecutionPolicy Bypass -File .\build_windows_nuitka.ps1

$ErrorActionPreference = "Stop"

$Python = "python"
if (Test-Path ".venv\Scripts\python.exe") { $Python = ".venv\Scripts\python.exe" }

& $Python -m nuitka `
  --standalone `
  --onefile `
  --enable-plugin=pyside6 `
  --windows-console-mode=disable `
  --windows-icon-from-ico=medview/resources/app_icon.ico `
  --include-data-dir=medview/resources=medview/resources `
  --include-data-dir=sample_data=sample_data `
  --include-package=medview `
  --include-package=medview.widgets `
  --include-package=medview.mpr `
  --include-package=medview.segmentation `
  --assume-yes-for-downloads `
  --output-dir=build `
  --output-filename=MedView.exe `
  --company-name="MedView" `
  --product-name="MedView DICOM Viewer" `
  --file-version=0.2.0.0 `
  --product-version=0.2.0.0 `
  --file-description="MedView DICOM Viewer" `
  run.py

Write-Host ""
Write-Host "Build complete: build\MedView.exe"
