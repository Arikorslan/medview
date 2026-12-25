# Renal Tumor Segmentation and 3D Preview Fixes

**Date:** 2026-12-25  
**Scope:** Windows nnU-Net v2 startup, nnU-Net environment validation, and UI responsiveness during 3D preview.

This note records the causes, changes, and repeatable checks for the renal tumor segmentation issues. The 3D preview creates display surfaces only; it does not change the source labelmap.

## 1. Windows nnU-Net launcher used a stale virtual-environment path

### Symptom

The renal-mass job failed while starting `nnUNetv2_predict.EXE`. Its output contained the launcher command and exit code 1, but no useful nnU-Net error. On Windows, generated console-script `.exe` launchers can embed the Python environment path that existed when the launcher was installed. If that environment has moved, the executable can fail before nnU-Net starts.

### Change

`ai_service/engine/nnunet_runner.py` now invokes the nnU-Net Python entry point with the AI service's active interpreter when the discovered executable is a Windows `.exe`:

```python
def _command_prefix(executable: Path) -> list[str]:
    if os.name != "nt":
        return [str(executable)]
    if executable.suffix.lower() == ".exe":
        return [
            sys.executable,
            "-c",
            "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()",
        ]
    return [sys.executable, str(executable)]
```

`build_command()` appends the normal nnU-Net arguments (`-i`, `-o`, dataset, configuration, trainer, plan, fold, and checkpoint) to this prefix. Non-Windows execution is unchanged.

### Why this is safer

The executable now comes from `sys.executable`, the interpreter running the AI service, rather than from an entry-point launcher that may retain an obsolete path. This keeps nnU-Net and PyTorch imports in the same environment used by the service.

## 2. The environment preflight queried a nonexistent module attribute

### Symptom

After the launcher fix, the job reported:

```text
AttributeError: module 'nnunetv2' has no attribute '__version__'
```

This was a bug in MedView's validation probe, not a broken nnU-Net installation. Runtime inspection in the configured `.venv-ai` confirmed:

```text
torch: 2.5.1+cu121
nnunetv2.__version__: absent
nnunetv2 distribution version: 2.9.0
```

The importable `nnunetv2` package does not promise a `__version__` attribute.

### Change

The preflight still imports both required modules, but reads the installed nnU-Net version from Python package metadata:

```python
probe = [
    interpreter,
    "-c",
    "import importlib.metadata, torch, nnunetv2; "
    "print(torch.__version__, importlib.metadata.version('nnunetv2'))",
]
```

This preserves the original purpose of the check: catch broken PyTorch/nnU-Net imports before starting inference, while reporting the installed distribution version without relying on a package-specific attribute.

## 3. “3D All Segments” could block the GUI before starting its worker

### Symptom

The segmentation job showed **completed / result ready**, but the viewer became **Not Responding** when starting the 3D mask preview. The 3D pane remained on its placeholder instead of displaying a surface.

### Cause

The actual mesh reconstruction already ran through `run_background_task()` on a `QThread`. However, the “all segments” path first called `np.unique()` on the full labelmap on the GUI thread to discover labels. For a large CT volume, that full-volume scan could stall event handling before the background task or progress UI was created.

### Change

The UI thread now snapshots the small segment metadata catalog and schedules the task. The worker copies the labelmap and discovers present labels there:

```python
def work(progress=None):
    labels = np.array(labels_ref, copy=True)
    if labels.shape != grid.shape_zyx:
        raise ValueError("Segmentation labelmap and patient geometry shapes differ")

    if include_all:
        selected_segments = []
        for value in np.unique(labels):
            label = int(value)
            if label == 0:
                continue
            segment = segment_catalog.get(label)
            if segment is None:
                name = f"Label {label}"
                segment = (label, name, "#d88770", True, classify_segment_group(name))
            selected_segments.append(segment)
```

Because the number of labels is unknown until the worker scans the labelmap, the all-segment task starts with an indeterminate progress range (`maximum=0`). Once the scan finishes, the worker reports the discovered segment count and progress becomes determinate. Active-segment and visible-segment previews retain their existing selection behavior.

## Reproduce and verify

Use the project root and the AI virtual environment explicitly. Substitute the actual paths on the machine:

```powershell
$ProjectRoot = 'C:\path\to\medview'
$AiPython = 'C:\path\to\.venv-ai\Scripts\python.exe'
Set-Location -LiteralPath $ProjectRoot
```

### Verify the imports and installed versions

```powershell
& $AiPython -c "import importlib.metadata, torch, nnunetv2; print(torch.__version__, importlib.metadata.version('nnunetv2'))"
```

Expected in the environment used during this fix:

```text
2.5.1+cu121 2.9.0
```

Run the same preflight used by the backend:

```powershell
& $AiPython -c "from ai_service.engine.nnunet_runner import check_environment; check_environment(); print('nnU-Net environment preflight passed')"
```

### Verify the Windows entry point

```powershell
& $AiPython -c "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()" --help
```

The command should exit successfully and show nnU-Net help. The MedView job log should use the active interpreter with `-c ... predict_entry_point()` rather than invoking a stale `nnUNetv2_predict.EXE` directly.

### Start and inspect the service

If starting the service manually, first ensure another instance is not already listening on port 8765. Then run this from the project root:

```powershell
& $AiPython scripts\ai\start_ai_service.py
```

In another PowerShell window, inspect the live environment:

```powershell
$system = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/v1/system'
$system | Select-Object status, python_executable, python_version, torch_version, engine_version, active_jobs
$system.gpu | Select-Object cuda_available, selected_device
```

Confirm that `python_executable` points to the intended `.venv-ai\Scripts\python.exe`, the service is healthy, and CUDA availability matches the selected device. Restart the AI service after changing its Python source; the preflight result is cached for the lifetime of the service process.

### Run the focused regression tests

For the AI backend tests, a short pytest temporary path avoids unrelated file-creation failures under long Windows temporary paths:

```powershell
New-Item -ItemType Directory -Force -Path C:\tmp | Out-Null
& $AiPython -m pytest ai_service\tests\test_nnunet_v2_backend.py -q --basetemp=C:\tmp\medview-nnunet-tests
```

For the GUI responsiveness regression, use the Python interpreter that has the desktop application's Qt dependencies:

```powershell
$GuiPython = 'C:\path\to\Python311\python.exe'
& $GuiPython -m pytest tests\test_async_responsiveness.py -k all_segment_preview_scans_labelmap_in_worker -q
```

The test verifies that the “all segments” path does not call `np.unique()` on the GUI thread and that the label scan runs in the worker. Results recorded for these changes: **31 nnU-Net backend tests passed** and **1 GUI responsiveness regression test passed**.

## Manual application check

1. Start MedView and connect it to the healthy AI service.
2. Run renal-mass segmentation and confirm the job reaches **completed / result ready**.
3. Import the result into the segmentation labelmap if it is not already present.
4. Choose **3D All Segments**.
5. The viewer should remain responsive while the labelmap is scanned and surfaces are reconstructed. The progress dialog may initially be indeterminate; it becomes determinate after the worker discovers the labels.
6. Confirm that the 3D pane reports a completed preview. If there are no labels, the UI should report that no segment definitions are available rather than remain blocked.

The changes are in:

- `ai_service/engine/nnunet_runner.py`
- `ai_service/tests/test_nnunet_v2_backend.py`
- `medview/widgets/segmentation_dialog.py`
- `tests/test_async_responsiveness.py`
