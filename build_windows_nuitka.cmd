@echo off
REM Build MedView as a standalone Windows EXE using Nuitka.
REM Run this from the project root (the folder containing run.py) in a Developer Command Prompt / PowerShell.
REM Prerequisites:
REM   python -m pip install -U nuitka ordered-set zstandard pyside6 pydicom numpy

set PYTHON=python
if exist .venv\Scripts\python.exe set PYTHON=.venv\Scripts\python.exe

%PYTHON% -m nuitka ^
  --standalone ^
  --onefile ^
  --enable-plugin=pyside6 ^
  --windows-console-mode=disable ^
  --windows-icon-from-ico=medview\resources\app_icon.ico ^
  --include-data-dir=medview\resources=medview\resources ^
  --include-data-dir=sample_data=sample_data ^
  --include-package=medview ^
  --include-package=medview.widgets ^
  --include-package=medview.mpr ^
  --include-package=medview.segmentation ^
  --assume-yes-for-downloads ^
  --output-dir=build ^
  --output-filename=MedView.exe ^
  --company-name="MedView" ^
  --product-name="MedView DICOM Viewer" ^
  --file-version=0.2.0.0 ^
  --product-version=0.2.0.0 ^
  --file-description="MedView DICOM Viewer" ^
  run.py

if errorlevel 1 (
  echo.
  echo Build failed.
  exit /b 1
)

echo.
echo Build complete: build\MedView.exe
