# Build MedView as a Windows EXE (Nuitka)

This project is set up to build a standalone Windows application with **Nuitka**.

> Note: a Windows `.exe` must be built on Windows (Nuitka compiles for the host OS). Building from this Linux workspace produces a Linux binary instead.

## 1) Prerequisites (Windows)

- Python 3.10+ (3.11/3.12 recommended)
- A C compiler (Nuitka will prompt to download MSVC/MinGW if needed)
- Project dependencies:

```bat
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -U nuitka ordered-set zstandard
```

## 2) Build a standalone one-file EXE

From the project root (the folder containing `run.py`):

**CMD:**
```bat
build_windows_nuitka.cmd
```

**PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows_nuitka.ps1
```

Output:
- `build\MedView.exe`

The EXE is built with:
- PySide6 plugin enabled
- GUI mode (no console window)
- App icon: `medview/resources/app_icon.ico`
- Bundled resources: `medview/resources`, `sample_data`

## 3) Optional: build a standalone folder (instead of onefile)

Edit the build script and remove `--onefile` (keep `--standalone`). Folder builds start faster and can be easier to debug.

## 4) Make an installable Windows installer (optional)

After building `build\MedView.exe`:

1. Install [Inno Setup](https://jrsoftware.org/isinfo.php)
2. Open `installer_windows.iss` in Inno Setup
3. Compile

Output:
- `build\installer\MedView-Setup-0.2.0.exe`

## 5) Linux build (optional)

```bash
python3 -m pip install -U nuitka ordered-set zstandard
bash build_linux_nuitka.sh
```

Output:
- `build/MedView`

## Notes

- For a true Windows installer/signing workflow, build on a Windows machine (or CI runner) with code signing configured.
- If Nuitka asks to download a dependency (e.g. Dependency Walker / C compiler), allow it (`--assume-yes-for-downloads` is already set).
- If your antivirus flags a freshly built onefile EXE, prefer the standalone-folder build or sign the executable.
