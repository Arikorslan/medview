#!/usr/bin/env bash
# Build MedView as a standalone Linux binary using Nuitka.
# Run from the project root:
#   bash build_linux_nuitka.sh
set -euo pipefail

PYTHON=${PYTHON:-python3}
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
fi

"$PYTHON" -m nuitka \
  --standalone \
  --onefile \
  --enable-plugin=pyside6 \
  --linux-icon=medview/resources/app_icon.png \
  --include-data-dir=medview/resources=medview/resources \
  --include-data-dir=sample_data=sample_data \
  --include-package=medview \
  --include-package=medview.widgets \
  --include-package=medview.mpr \
  --include-package=medview.segmentation \
  --assume-yes-for-downloads \
  --output-dir=build \
  --output-filename=MedView \
  run.py

echo ""
echo "Build complete: build/MedView"
