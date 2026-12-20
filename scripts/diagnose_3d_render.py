"""Diagnose mask geometry/extraction separately from Qt/VTK OpenGL rendering.

Run with the same Python environment and driver configuration as MedView:
    python scripts/diagnose_3d_render.py

Use --mask PATH to test a .npy, .npz, or NIfTI mask (NIfTI needs SimpleITK).
If --mask is omitted, a deterministic synthetic sphere is tested. Mask/surface
checks run before QApplication is created, so their result remains useful even
if the machine cannot create a Qt OpenGL context.
"""
from __future__ import annotations

# ruff: noqa: BLE001 -- preserve stage-specific diagnostics for backend exceptions.
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_mask(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            for key in ("mask", "labels", "arr_0"):
                if key in arrays.files:
                    return np.asarray(arrays[key])
            raise ValueError(f"No mask/labels/arr_0 array found in {path}")
    if suffix in {".nii", ".gz"} or path.name.lower().endswith(".nii.gz"):
        try:
            import SimpleITK as sitk
        except ImportError as exc:
            raise RuntimeError("SimpleITK is required to read NIfTI masks") from exc
        return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    raise ValueError("Mask must be .npy, .npz, .nii, or .nii.gz")


def make_sphere() -> np.ndarray:
    z, y, x = np.ogrid[:64, :64, :64]
    return (((z - 31.5) ** 2 + (y - 31.5) ** 2 + (x - 31.5) ** 2) <= 20**2).astype(np.uint8)


def _vtk_mask_image(vtk, binary: np.ndarray):
    """Build a unit-spaced vtkImageData, even without the optional Qt bridge."""
    try:
        from medview.widgets.volume_view import _numpy_to_vtk_image, vtk_available

        if vtk_available():
            return _numpy_to_vtk_image(binary, (1.0, 1.0, 1.0), deep=True)
    except ImportError:
        pass

    from vtk.util import numpy_support

    data = np.ascontiguousarray(binary, dtype=np.uint8)
    z, y, x = data.shape
    scalars = numpy_support.numpy_to_vtk(
        data.ravel(order="C"),
        deep=True,
        array_type=vtk.VTK_UNSIGNED_CHAR,
    )
    image = vtk.vtkImageData()
    image.SetDimensions(int(x), int(y), int(z))
    image.SetSpacing(1.0, 1.0, 1.0)
    image.SetOrigin(0.0, 0.0, 0.0)
    image.GetPointData().SetScalars(scalars)
    return image


def validate_mask(mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Validate basic mask shape/content before any Qt or VTK work."""
    mask = np.asarray(mask)
    result = {
        "shape_zyx": [int(size) for size in mask.shape],
        "dtype": str(mask.dtype),
        "ndim": int(mask.ndim),
        "finite": bool(np.isfinite(mask).all()) if mask.dtype.kind in "fci" else True,
        "nonzero_voxels": int(np.count_nonzero(mask)),
    }
    if mask.ndim != 3 or any(size <= 0 for size in mask.shape):
        raise ValueError(f"Expected non-empty 3D (z, y, x) mask; got {mask.shape}")
    if mask.dtype.kind not in "buif":
        raise ValueError(f"Unsupported mask dtype {mask.dtype}")
    if not result["finite"]:
        raise ValueError("Mask contains NaN/Inf")
    if result["nonzero_voxels"] == 0:
        raise ValueError("Mask is empty")
    labels, counts = np.unique(mask, return_counts=True)
    result["labels"] = [
        {"label": int(label), "voxels": int(count)}
        for label, count in zip(labels, counts)
    ]
    return mask, result


def mask_diagnostic(mask: np.ndarray, validation: dict | None = None) -> tuple[dict, object]:
    mask = np.asarray(mask)
    result = dict(validation) if validation is not None else validate_mask(mask)[1]

    # Use the application's actual NumPy→VTK conversion and marching-cubes
    # path, before a Qt/OpenGL context exists, when the optional VTK package is
    # present. The CPU preview diagnostic remains available without VTK.
    try:
        import vtk
    except ImportError:
        result["vtk_surface_status"] = "SKIPPED_VTK_UNAVAILABLE"
        result["geometry_valid"] = None
        return result, None

    binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    image = _vtk_mask_image(vtk, binary)
    image.GetPointData().GetScalars().SetName("Segmentation")
    marching = vtk.vtkMarchingCubes()
    marching.SetInputData(image)
    marching.SetValue(0, 0.5)
    marching.Update()
    surface = marching.GetOutput()
    result["binary_foreground_voxels"] = int(np.count_nonzero(binary))
    result["extracted_points"] = int(surface.GetNumberOfPoints())
    result["extracted_polygons"] = int(surface.GetNumberOfPolys())
    result["surface_bounds"] = [float(value) for value in surface.GetBounds()]
    result["geometry_valid"] = bool(
        surface.GetNumberOfPoints() > 0 and surface.GetNumberOfPolys() > 0
    )
    if not result["geometry_valid"]:
        raise ValueError("Marching cubes produced no points/polygons")
    result["vtk_surface_status"] = "PASS"
    return result, surface


def cpu_preview_diagnostic(mask: np.ndarray) -> dict:
    """Render a synthetic CPU-only segmentation preview without VTK/OpenGL."""
    from PySide6.QtWidgets import QApplication

    from medview.widgets.cpu_3d_renderer import Cpu3DRenderer

    _app = QApplication.instance() or QApplication(sys.argv[:1])
    source = np.asarray(mask)
    minimum = float(np.min(source))
    maximum = float(np.max(source))
    renderer = Cpu3DRenderer()
    renderer.set_volume(source, scalar_range=(minimum, maximum))
    renderer.set_volume_visible(False)
    voxel_count = renderer.set_binary_mask(source, color=(0.25, 0.75, 1.0), opacity=0.9)
    frame = renderer.render_frame(160, 160)
    foreground_pixels = int(
        np.count_nonzero(np.any(frame[..., :3] != np.asarray((16, 19, 24), dtype=np.uint8), axis=-1))
    )
    renderer.shutdown()
    if voxel_count <= 0 or foreground_pixels <= 0:
        raise RuntimeError("CPU renderer produced an empty segmentation preview")
    return {
        "status": "PASS",
        "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
        "foreground_voxels": int(voxel_count),
        "foreground_pixels": foreground_pixels,
        "render_backend": "NumPy CPU ray caster + Qt raster canvas",
    }


def vtk_environment() -> dict:
    import vtk
    from vtkmodules.vtkCommonCore import vtkVersion

    result = {
        "vtk_version": vtkVersion.GetVTKVersion(),
        "vtk_render_window_class": vtk.vtkRenderWindow().GetClassName(),
        "vtk_rendering_backend": os.environ.get("VTK_DEFAULT_RENDER_WINDOW", "default"),
        "python": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "qt_qpa_platform": os.environ.get("QT_QPA_PLATFORM", "default"),
        "display": os.environ.get("DISPLAY"),
        "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            gpu = subprocess.run(
                [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            result["nvidia_smi"] = {
                "path": nvidia_smi,
                "returncode": gpu.returncode,
                "output": gpu.stdout.strip(),
                "error": gpu.stderr.strip() or None,
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["nvidia_smi"] = {"path": nvidia_smi, "error": str(exc)}
    else:
        result["nvidia_smi"] = "not found on PATH"
    try:
        from PySide6.QtCore import QCoreApplication, Qt, qVersion
        from PySide6.QtGui import QSurfaceFormat
        result["qt_version"] = qVersion()
        result["aa_share_opengl_contexts"] = bool(
            QCoreApplication.testAttribute(
                Qt.ApplicationAttribute.AA_ShareOpenGLContexts
            )
        )
        surface = QSurfaceFormat.defaultFormat()
        result["qt_default_surface_format"] = {
            "renderable_type": int(surface.renderableType().value),
            "major_version": int(surface.majorVersion()),
            "minor_version": int(surface.minorVersion()),
            "profile": int(surface.profile().value),
            "samples": int(surface.samples()),
        }
    except Exception as exc:
        result["qt_import_error"] = str(exc)
    return result


def _exercise_qvtk_lifecycle(
    view, app, actor_mapper=None, surface=None, cycles: int = 2
) -> list[dict]:
    """Resize and hide/show QVTK, replacing mesh input and recording rebinding."""
    import vtk
    from PySide6.QtTest import QTest

    results = []
    if view.vtk_widget is None:
        return results
    for index in range(cycles):
        item = {"cycle": index + 1}
        try:
            item["native_id_before"] = int(view.vtk_widget.winId())
            if actor_mapper is not None and surface is not None:
                updated_surface = vtk.vtkPolyData()
                updated_surface.ShallowCopy(surface)
                actor_mapper.SetInputData(updated_surface)
                item["surface_mapper_input_replaced"] = True
            else:
                item["surface_mapper_input_replaced"] = False
            view.resize(720 + 24 * (index + 1), 640 + 16 * (index + 1))
            for _ in range(4):
                app.processEvents()
            item["native_id_after_resize"] = int(view.vtk_widget.winId())
            view.hide()
            for _ in range(2):
                app.processEvents()
            view.show()
            for _ in range(8):
                app.processEvents()
            item["native_id_after_reopen"] = int(view.vtk_widget.winId())
            item["binding_refresh_succeeded"] = bool(
                view._refresh_native_window_binding()
            )
            if not view.cpu_fallback_active and not view._vtk_interactor_initialized:
                view._schedule_vtk_initialization()
                for _ in range(8):
                    app.processEvents()
            item["interactor_initialized"] = bool(view._vtk_interactor_initialized)
            if view.cpu_fallback_active:
                item["render_succeeded"] = bool(view._render())
            elif view._render_context_verified and view._last_vtk_error is None:
                render_requested = bool(view._render())
                for _ in range(8):
                    app.processEvents()
                QTest.qWait(50)
                if view.cpu_fallback_active:
                    item["render_succeeded"] = bool(view._render())
                else:
                    item["render_succeeded"] = bool(
                        render_requested
                        and view._render_context_verified
                        and view._last_vtk_error is None
                    )
            else:
                item["render_succeeded"] = None
            item["cpu_fallback_active"] = bool(view.cpu_fallback_active)
            item["render_context_verified"] = bool(view._render_context_verified)
            item["vtk_last_error"] = view._last_vtk_error
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        results.append(item)
    return results


def context_diagnostic(surface=None) -> dict:
    import vtk
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from medview.widgets.volume_view import VolumeViewWidget

    app = QApplication.instance() or QApplication(sys.argv[:1])
    view = VolumeViewWidget()
    view.resize(720, 640)
    statuses: list[str] = []
    view.statusMessage.connect(statuses.append)
    view.show()
    for _ in range(20):
        app.processEvents()
    # Allow the context probe to switch to the independent CPU canvas on
    # headless/offscreen systems rather than leaving a black window pending.
    QTest.qWait(2000)

    # Establish whether the empty QVTK view has a working context before
    # installing the surface. A broken context is reported as-is, but no actor
    # is added and no second render is triggered on that known-bad backend.
    initial_render_succeeded = False
    initial_render_error = None
    try:
        if (
            not view.cpu_fallback_active
            and view.vtk_widget is not None
            and view._vtk_interactor_initialized
            and view._render_context_verified
            and view._last_vtk_error is None
        ):
            render_requested = bool(view._render())
            for _ in range(8):
                app.processEvents()
            QTest.qWait(50)
            initial_render_succeeded = bool(
                render_requested
                and view._render_context_verified
                and view._last_vtk_error is None
                and not view.cpu_fallback_active
            )
        elif view._last_vtk_error is not None:
            initial_render_error = str(view._last_vtk_error)
    except Exception as exc:
        initial_render_error = f"{type(exc).__name__}: {exc}"

    actor = None
    actor_mapper = None
    actor_setup_error = None
    actor_install_error = None
    actor_install_status = "NOT_RUN" if surface is None else "SKIPPED_NO_CONTEXT"
    surface_render_status = "NOT_RUN" if surface is None else "SKIPPED_NO_CONTEXT"
    surface_render_succeeded = None
    if surface is not None:
        try:
            actor_mapper = vtk.vtkPolyDataMapper()
            actor_mapper.SetInputData(surface)
            actor_mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(actor_mapper)
            actor.GetProperty().SetColor(0.25, 0.75, 1.0)
            actor.GetProperty().SetOpacity(0.8)
        except Exception as exc:
            actor_setup_error = f"{type(exc).__name__}: {exc}"

        if (
            actor is not None
            and initial_render_succeeded
            and view._render_context_verified
            and view._renderer is not None
        ):
            try:
                view._renderer.AddActor(actor)
                view._renderer.ResetCamera()
                actor_install_status = "PASS"
                render_requested = bool(view._render())
                for _ in range(8):
                    app.processEvents()
                QTest.qWait(50)
                surface_render_succeeded = bool(
                    render_requested
                    and view._render_context_verified
                    and view._last_vtk_error is None
                    and not view.cpu_fallback_active
                )
                surface_render_status = (
                    "PASS" if surface_render_succeeded else "FAIL"
                )
            except Exception as exc:
                actor_install_status = "FAIL"
                actor_install_error = f"{type(exc).__name__}: {exc}"
                surface_render_status = "FAIL"
        elif actor is not None and view.vtk_widget is None:
            actor_install_status = "SKIPPED_QVTK_WIDGET_UNAVAILABLE"
        elif actor is not None and view._renderer is None:
            actor_install_status = "FAIL"
            actor_install_error = "QVTK renderer is unavailable"

    lifecycle_cycles = _exercise_qvtk_lifecycle(
        view,
        app,
        actor_mapper if actor_install_status == "PASS" else None,
        surface if actor_install_status == "PASS" else None,
    )
    lifecycle_ok = all(
        not item.get("error")
        and item.get("binding_refresh_succeeded")
        and (
            item.get("cpu_fallback_active")
            or (
                item.get("interactor_initialized")
                and (
                    not item.get("render_context_verified")
                    or item.get("render_succeeded") is True
                )
            )
        )
        for item in lifecycle_cycles
    )
    if not lifecycle_cycles:
        lifecycle_status = "NOT_RUN"
    elif not lifecycle_ok:
        lifecycle_status = "FAIL"
    elif view._render_context_verified:
        lifecycle_status = "PASS"
    elif view.cpu_fallback_active:
        lifecycle_status = "CPU_FALLBACK_SURVIVED_RESIZE"
    else:
        lifecycle_status = "STRUCTURAL_ONLY_CONTEXT_UNVERIFIED"

    result = {
        "widget_created": True,
        "cpu_fallback_active": bool(view.cpu_fallback_active),
        "cpu_fallback_reason": view._cpu_render_reason,
        "surface_actor_setup_status": (
            "NOT_RUN" if surface is None else "FAIL" if actor_setup_error else "PASS"
        ),
        "surface_actor_setup_error": actor_setup_error,
        "surface_actor_install_status": actor_install_status,
        "surface_actor_install_error": actor_install_error,
        "surface_actor_added": actor is not None and actor_install_status == "PASS",
        "surface_actor_points": (
            int(surface.GetNumberOfPoints()) if surface is not None else 0
        ),
        "surface_actor_polygons": (
            int(surface.GetNumberOfPolys()) if surface is not None else 0
        ),
        "surface_render_status": surface_render_status,
        "surface_render_succeeded": surface_render_succeeded,
        "lifecycle_status": lifecycle_status,
        "lifecycle_cycles": lifecycle_cycles,
        "qvtk_widget_class": (
            type(view.vtk_widget).__name__ if view.vtk_widget is not None else None
        ),
        "vtk_interactor_class": (
            view._iren.GetClassName() if view._iren is not None else None
        ),
        "native_window_id": view._vtk_native_window_id,
        "interactor_initialized": bool(view._vtk_interactor_initialized),
        "render_context_verified": bool(view._render_context_verified),
        "render_succeeded": initial_render_succeeded,
        "initial_render_error": initial_render_error,
        "vtk_last_error": view._last_vtk_error,
        "vtk_status": statuses[-12:],
    }
    try:
        if view.vtk_widget is not None:
            render_window = view.vtk_widget.GetRenderWindow()
            result["actual_render_window_class"] = render_window.GetClassName()
            try:
                result["render_window_capabilities"] = render_window.ReportCapabilities()
            except Exception as exc:
                result["capabilities_error"] = str(exc)
            result["vtk_last_error_after_render"] = view._last_vtk_error
            result["render_context_verified_after_render"] = bool(view._render_context_verified)
    except Exception as exc:
        result["render_exception"] = f"{type(exc).__name__}: {exc}"
        result["render_traceback"] = traceback.format_exc(limit=4)
    finally:
        view.shutdown_background()
        view.close()
        view.deleteLater()
        app.processEvents()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=Path, help=".npy/.npz/NIfTI mask to validate")
    args = parser.parse_args()
    report: dict = {"environment": {}}
    try:
        report["environment"] = vtk_environment()
    except Exception as exc:
        report["environment_error"] = f"{type(exc).__name__}: {exc}"
    surface = None
    mask = None
    validation = None
    try:
        mask = load_mask(args.mask) if args.mask else make_sphere()
        report["mask_source"] = str(args.mask) if args.mask else "built-in synthetic sphere"
        mask, validation = validate_mask(mask)
        report["mask_validation"] = validation
        report["mask_validation_status"] = "PASS"
    except Exception as exc:
        report["mask_validation_status"] = "FAIL"
        report["mask_validation_error"] = f"{type(exc).__name__}: {exc}"
        report["mask_validation_traceback"] = traceback.format_exc(limit=5)
        report["mask_surface_status"] = "NOT_RUN"

    if validation is not None:
        try:
            report["mask_surface"], surface = mask_diagnostic(mask, validation)
            report["mask_surface_status"] = (
                "PASS"
                if report["mask_surface"].get("vtk_surface_status") == "PASS"
                else "SKIPPED_VTK_UNAVAILABLE"
            )
        except Exception as exc:
            report["mask_surface_status"] = "FAIL"
            report["mask_surface_error"] = f"{type(exc).__name__}: {exc}"
            report["mask_surface_traceback"] = traceback.format_exc(limit=5)
        try:
            report["cpu_preview"] = cpu_preview_diagnostic(mask)
        except Exception as exc:
            report["cpu_preview"] = {
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=5),
            }
    else:
        report["cpu_preview"] = {"status": "NOT_RUN"}
    # Context testing is distinct from the CPU preview so a missing driver or
    # optional VTK package does not hide whether the independent renderer works.
    if report.get("environment", {}).get("vtk_version"):
        try:
            report["qt_vtk_context"] = context_diagnostic(surface)
            context = report["qt_vtk_context"]
            report["qt_vtk_context_status"] = (
                "PASS"
                if context.get("render_context_verified") and context.get("render_succeeded")
                else "UNVERIFIED/FAIL"
            )
        except Exception as exc:
            report["qt_vtk_context_status"] = "FAIL"
            report["qt_vtk_context_error"] = f"{type(exc).__name__}: {exc}"
            report["qt_vtk_context_traceback"] = traceback.format_exc(limit=5)
    else:
        report["qt_vtk_context_status"] = "SKIPPED_VTK_UNAVAILABLE"
        report["qt_vtk_context"] = {
            "render_context_verified": False,
            "surface_actor_setup_status": "SKIPPED_VTK_UNAVAILABLE",
            "surface_actor_install_status": "SKIPPED_VTK_UNAVAILABLE",
            "lifecycle_status": "SKIPPED_VTK_UNAVAILABLE",
        }
    print(json.dumps(report, indent=2, default=str))
    if report.get("mask_validation_status") != "PASS":
        return 2
    if report.get("cpu_preview", {}).get("status") != "PASS":
        return 4
    if report.get("mask_surface_status") == "FAIL":
        return 2
    context = report.get("qt_vtk_context", {})
    if context.get("surface_actor_setup_status") == "FAIL" or context.get("surface_actor_install_status") == "FAIL":
        return 3
    fully_rendered = (
        report.get("qt_vtk_context_status") == "PASS"
        and context.get("surface_render_status") == "PASS"
        and context.get("lifecycle_status") == "PASS"
    )
    return 0 if fully_rendered else 1


if __name__ == "__main__":
    raise SystemExit(main())
