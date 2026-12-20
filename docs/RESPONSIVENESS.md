# GUI Responsiveness and Background Work

> MedView is prototype/research/learning software and is **not for clinical diagnosis**. AI masks and other automated results require human review.

This note records the worker-thread conventions used to keep volume, MPR, segmentation, and export operations from monopolizing the Qt GUI thread. The aim is not merely to move computation to a thread: results must also be installed on the GUI thread, be rejected when stale, and leave the UI/data model in a valid state on cancellation or failure.

## Worker-task API

`medview/qt_tasks.py` provides `run_background_task(owner, ..., fn=..., on_done=..., on_error=..., on_cancel=...)`.

- `fn` runs in a `QThread`. It may accept `progress(value, maximum, text)` and should report progress at cancellable chunk boundaries.
- Progress and completion/error/cancellation callbacks are marshalled to the GUI thread. Do not update widgets, Qt pixmaps, render windows, or GUI-owned actors from `fn`.
- Cancellation is cooperative: calling `progress()` after cancellation raises `TaskCancelled`. Tasks that cannot poll progress may still finish, but their result is discarded on cancellation.
- The task helper retains active threads through shutdown and updates the contained `QProgressBar` directly. Avoid `QProgressDialog.setValue()` from modal progress callbacks: Qt can process events inside that call and re-enter completion handlers.
- `SegmentationDialog._run_array_task_sync()` is a compatibility helper for operations that need a result before returning. It runs a worker while a nested Qt event loop processes GUI events, then waits briefly for that worker thread to finish before another synchronous task is started. Prefer fully asynchronous callbacks for new flows that do not need synchronous results. Make cancellation opt-in and keep destructive operations fail-closed.

## Work placement

### Series loading and statistics

`medview/volume_preparation.py` prepares image stacks, volume arrays, geometry/spacing, and value ranges off-thread. `series_model.py` and the main/MPR UI install the prepared result after the worker completes. Keep DICOM decoding, stacking, and whole-volume scans out of GUI callbacks.

### MPR and 3D views

Advanced/oblique/slab MPR plane extraction, screenshot preparation, volume conversion, isosurface/mask surface extraction, and cine frame preparation are worker-side. Standard orthogonal crosshair/slice navigation uses a 16 ms frame-coalesced direct-slice path for planes up to 1.5 megapixels: it updates only slices whose indices changed and does not reinstall/rescale unchanged planes. Larger planes, oblique rotations, and projection modes retain the background renderer. Generation tokens ensure that an older worker result cannot replace a newer crosshair, volume, or mask. Create `QPixmap`s and update widgets/renderers in GUI callbacks only; a worker may prepare numerical arrays and VTK data objects, but must not render a Qt/VTK window.

The main window retains one `PreparedVolume` for the currently selected series and shares its array/geometry with inline MPR, the Advanced MPR workspace, and Segmentation. If workspaces are opened together, the first completed preparation can cancel the other workspace's redundant decode/stack job and install the shared result. The cache is invalidated on series changes to bound retained volume memory. Segmentation's cached-volume constructor also avoids a duplicate initial three-view render.

`VolumeViewWidget.set_mask_surface_async()` takes a strict call-time copy by default. The internal `snapshot_in_worker=True` opt-in moves the large copy off the GUI thread and is intended only for versioned producers that issue a newer request after every source mutation. A newer request cancels/supersedes an overlapping snapshot, and only the latest generation may install. The worker-copy opt-in cannot detect in-place source mutations by itself: if a producer mutates a source without issuing a newer request, the copy can observe mixed data. Use the default strict snapshot for arbitrary callers.

### Segmentation, imports, history, and exports

Large mask/model copies, counts, summaries, label conversion, transforms, previews, and history compression/decompression run in workers. Array work is chunked (currently bounded around 8 MiB per source chunk where practical) so progress and cancellation can be observed without allocating a second full-volume temporary on the GUI thread.

Before installing worker results, capture and recheck the segmentation revision plus relevant object identities (volume, mask, model, and model-label array). A stale result is discarded. Record undo only after a successful commit; cancellation, errors, stale state, and no-op transforms must not create history entries. Session and mask imports preserve multi-label data and active-label behavior; float labels are rounded and clamped in worker chunks, with non-finite values mapped to background.

Exports snapshot arrays in workers, write through temporary files, and replace the destination only after successful completion. Do not scan a full-volume label array to construct sidecar metadata from a GUI completion callback; supply worker-computed counts or skip the optional sidecar with a warning.

## Change checklist

When adding a potentially expensive operation:

1. Keep only small scalar/UI-state reads on the GUI thread.
2. Capture immutable parameters and source references, and make/copy large snapshots in a worker.
3. Put long loops into bounded chunks; report progress or check cancellation at chunk boundaries.
4. Return plain data/results from the worker. Apply widget, model, pixmap, renderer, and actor changes in the GUI callback.
5. Revalidate revision/generation and source identity before commit. Discard stale results without changing undo/redo state.
6. For file output, write to a temporary path and atomically replace the destination after success.
7. Add an offscreen regression that checks worker-thread placement, cancellation/stale-result behavior, and output/history integrity.

## Validation

Focused asynchronous regressions live in `tests/test_async_responsiveness.py`. Relevant follow-up coverage also lives in `tests/test_ai_import_regressions.py` and `tests/test_medical_grade_fixes.py`.

```bash
PYTHONPATH=. pytest -q tests/test_async_responsiveness.py
PYTHONPATH=. pytest -q tests/test_ai_import_regressions.py tests/test_medical_grade_fixes.py
python -m compileall -q medview shared ai_service tests
ruff check . --select F
PYTHONPATH=. pytest -q  # latest review run: 150 passed, 28 warnings
```

The responsiveness pass has been validated with **140 passing tests**; the remaining 28 warnings are existing Starlette/httpx and pydicom deprecations.
