"""Experimental Qt WebEngine + Three.js 3D organ viewer.

This viewer is deliberately parallel to the existing VTK path. It requires a
working WebGL context and reports a clear error when WebGL is unavailable; it
does not silently switch to the CPU preview renderer.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace
import uuid
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QStandardPaths, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMainWindow, QVBoxLayout, QWidget

from ..qt_tasks import run_background_task
from ..segmentation.organ_reconstruction import OrganMaskData
from ..segmentation.threejs_mesh_service import (
    MeshBuildOptions,
    OrganMeshAsset,
    build_organ_glb,
    build_organ_glb_from_nifti,
)

try:
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView

    from .threejs_asset_server import ThreeJSAssetServer

    _WEBENGINE_OK = True
    _WEBENGINE_ERROR = ""
except ImportError as exc:  # pragma: no cover - exercised on installs without Qt WebEngine
    QWebChannel = None
    QWebEnginePage = None
    QWebEngineSettings = None
    QWebEngineView = None
    ThreeJSAssetServer = None
    _WEBENGINE_OK = False
    _WEBENGINE_ERROR = str(exc)


def _release_idle_mesh_memory() -> None:
    """Collect unused mesh cycles before a worker starts a large rebuild.

    On glibc, optionally return free heap pages to the OS. Other platforms use
    normal Python/native allocation; this is not a total-RAM limit or guarantee.
    Always called in the worker, never on the GUI thread.
    """
    import gc
    import sys
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            library = ctypes.CDLL(None)
            trim = library.malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)
        except (AttributeError, OSError):
            pass


class _DiagnosticWebEnginePage(QWebEnginePage or QObject):
    """Forward Chromium JavaScript console errors to the host Qt widget."""

    consoleMessage = Signal(int, str, int, str)

    def javaScriptConsoleMessage(self, level, message, line_number, source_id) -> None:
        self.consoleMessage.emit(
            int(getattr(level, "value", level)),
            str(message),
            int(line_number),
            str(source_id),
        )


class _ThreeJSBridge(QObject):
    """Small QObject bridge exposed to the local Three.js page through WebChannel."""

    loadOrgan = Signal(str, str, str, str, float, bool, str)
    invalidateOrganLoad = Signal(str)
    smoothingBuildFailed = Signal(str, str)
    setReferenceOverlay = Signal(str, str, bool)
    setAxialCutaway = Signal(str)
    setOrganIntensityVolume = Signal(str)
    setOrganIntensityControls = Signal(str)
    removeOrgan = Signal(str)
    setOrganVisibility = Signal(str, bool)
    setOrganStyle = Signal(str, str, float)
    selectOrgan = Signal(str)
    focusOrgan = Signal(str)
    resetCamera = Signal()
    setCameraPreset = Signal(str)
    setAxesVisible = Signal(bool)
    setGridVisible = Signal(bool)
    setShadowsEnabled = Signal(bool)

    pageReady = Signal()
    organSelected = Signal(str)
    pointSelectedLPS = Signal(float, float, float)
    visibilityChanged = Signal(str, bool)
    styleChanged = Signal(str, str, float)
    removeRequested = Signal(str)
    smoothingRequested = Signal(str, int)
    profileRequested = Signal(str, str)
    comparisonRequested = Signal(str, str)
    sdfSigmaRequested = Signal(str, float)
    overlayRequested = Signal(str, bool)
    computeBackendRequested = Signal(str, str)
    exportRequested = Signal(str, str)
    rendererStatus = Signal(str)
    viewerError = Signal(str)
    meshLoaded = Signal(str, int, int)
    intensityVolumeStatus = Signal(str)

    @Slot()
    def reportPageReady(self) -> None:
        self.pageReady.emit()

    @Slot(str)
    def reportOrganSelected(self, organ_id: str) -> None:
        self.organSelected.emit(str(organ_id))

    @Slot(float, float, float)
    def reportPointSelected(self, x_lps: float, y_lps: float, z_lps: float) -> None:
        self.pointSelectedLPS.emit(float(x_lps), float(y_lps), float(z_lps))

    @Slot(str, bool)
    def reportVisibilityChanged(self, organ_id: str, visible: bool) -> None:
        self.visibilityChanged.emit(str(organ_id), bool(visible))

    @Slot(str, str, float)
    def reportStyleChanged(self, organ_id: str, color: str, opacity: float) -> None:
        self.styleChanged.emit(str(organ_id), str(color), float(opacity))

    @Slot(str)
    def reportRemoveRequested(self, organ_id: str) -> None:
        self.removeRequested.emit(str(organ_id))

    @Slot(str, int)
    def reportSmoothingRequested(self, organ_id: str, iterations: int) -> None:
        self.smoothingRequested.emit(str(organ_id), int(iterations))

    @Slot(str, str)
    def reportProfileRequested(self, organ_id: str, profile: str) -> None:
        self.profileRequested.emit(str(organ_id), str(profile))

    @Slot(str, str)
    def reportComparisonRequested(self, organ_id: str, mode: str) -> None:
        self.comparisonRequested.emit(str(organ_id), str(mode))

    @Slot(str, float)
    def reportSdfSigmaRequested(self, organ_id: str, sigma_mm: float) -> None:
        self.sdfSigmaRequested.emit(str(organ_id), float(sigma_mm))

    @Slot(str, bool)
    def reportOverlayRequested(self, organ_id: str, enabled: bool) -> None:
        self.overlayRequested.emit(str(organ_id), bool(enabled))

    @Slot(str, str)
    def reportComputeBackendRequested(self, organ_id: str, backend: str) -> None:
        self.computeBackendRequested.emit(str(organ_id), str(backend))

    @Slot(str, str)
    def reportExportRequested(self, organ_id: str, mode: str) -> None:
        self.exportRequested.emit(str(organ_id), str(mode))

    @Slot(str)
    def reportIntensityVolumeStatus(self, status: str) -> None:
        self.intensityVolumeStatus.emit(str(status))

    @Slot(str)
    def reportRendererStatus(self, status_json: str) -> None:
        self.rendererStatus.emit(str(status_json))

    @Slot(str)
    def reportViewerError(self, message: str) -> None:
        self.viewerError.emit(str(message))

    @Slot(str, int, int)
    def reportMeshLoaded(self, organ_id: str, face_count: int, vertex_count: int) -> None:
        self.meshLoaded.emit(str(organ_id), int(face_count), int(vertex_count))


class ThreeJSViewWidget(QWidget):
    """WebGL-only Three.js viewport with asynchronous NIfTI-to-GLB preparation."""

    organSelected = Signal(str)
    pointPickedLPS = Signal(float, float, float)
    visibilityChanged = Signal(str, bool)
    styleChanged = Signal(str, str, float)
    removeRequested = Signal(str)
    rendererStatus = Signal(str)
    viewerError = Signal(str)
    meshLoaded = Signal(str, int, int)
    statusMessage = Signal(str)

    def __init__(self, parent=None, *, mesh_options: MeshBuildOptions | None = None):
        super().__init__(parent)
        self._closing = False
        self._page_ready = False
        self._pending_commands: list[tuple[str, tuple[Any, ...]]] = []
        self._pending_organs: dict[str, dict[str, Any]] = {}
        self._active_organ_id: str | None = None
        self._active_version = -1
        self._organ_versions: dict[str, int] = {}
        self._organ_items: dict[str, dict[str, Any]] = {}
        self._mesh_paths: dict[str, str] = {}
        self._reference_paths: dict[str, str] = {}
        self._reference_glbs: dict[str, bytes] = {}
        self._sdf_assets: dict[str, OrganMeshAsset] = {}
        self._pending_transfers: dict[str, tuple] = {}
        self._displayed_profiles: dict[str, str] = {}
        self._displayed_sigma: dict[str, float | None] = {}
        self._displayed_compute_backends: dict[str, str] = {}
        self._sent_profiles: dict[str, tuple[int, str]] = {}
        self._viewer_confirmed: dict[str, int] = {}
        self._sent_options: dict[str, tuple[int, MeshBuildOptions]] = {}
        self._displayed_options: dict[str, MeshBuildOptions] = {}
        self._mesh_task = None
        self._mesh_options = mesh_options or MeshBuildOptions(smoothing_iterations=22, target_face_count=None, preserve_volume=False, detail_protection=True)
        cache_root = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.CacheLocation
        )
        self._mesh_cache_dir = (
            Path(cache_root) / "threejs-meshes"
            if cache_root
            else Path.home() / ".cache" / "medview" / "threejs-meshes"
        )
        self._status_label = QLabel()
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet(
            "QLabel { color: #dbe7f2; background: #141d27; padding: 8px; }"
        )
        self._web_view = None
        self._asset_server = None
        self._bridge = _ThreeJSBridge(self)
        self._channel = None
        self._page = None
        self._bridge.pageReady.connect(self._on_page_ready)
        self._bridge.organSelected.connect(self.organSelected)
        self._bridge.pointSelectedLPS.connect(self.pointPickedLPS)
        self._bridge.visibilityChanged.connect(self.visibilityChanged)
        self._bridge.styleChanged.connect(self.styleChanged)
        self._bridge.visibilityChanged.connect(self._remember_viewer_visibility)
        self._bridge.styleChanged.connect(self._remember_viewer_style)
        self._bridge.smoothingRequested.connect(self.set_organ_smoothing)
        self._bridge.profileRequested.connect(self.set_organ_profile)
        self._bridge.comparisonRequested.connect(self.set_organ_comparison)
        self._bridge.sdfSigmaRequested.connect(self.set_organ_sdf_sigma)
        self._bridge.overlayRequested.connect(self.set_organ_reference_overlay)
        self._bridge.computeBackendRequested.connect(self.set_organ_compute_backend)
        self._bridge.exportRequested.connect(self.export_organ_glb)
        self._bridge.removeRequested.connect(self.removeRequested)
        self._bridge.rendererStatus.connect(self.rendererStatus)
        self._bridge.viewerError.connect(self.viewerError)
        self._bridge.meshLoaded.connect(self._on_mesh_displayed)
        self._bridge.meshLoaded.connect(self.meshLoaded)
        self._bridge.viewerError.connect(self._on_viewer_error)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if not _WEBENGINE_OK:
            self._status_label.setText(
                "Three.js preview could not start: Qt WebEngine is not installed. "
                f"Install the PySide6 WebEngine add-on. Details: {_WEBENGINE_ERROR}"
            )
            layout.addWidget(self._status_label)
            return

        resource_root = Path(__file__).resolve().parents[1] / "resources" / "threejs"
        if not (resource_root / "index.html").is_file():
            self._status_label.setText(
                f"Three.js viewer files are missing: {resource_root}. "
                "Include medview/resources/threejs in the application build."
            )
            layout.addWidget(self._status_label)
            self.statusMessage.emit("Three.js local web assets are missing.")
            return
        try:
            self._asset_server = ThreeJSAssetServer(resource_root)
        except (OSError, RuntimeError) as exc:
            self._status_label.setText(f"Could not serve local Three.js assets: {exc}")
            layout.addWidget(self._status_label)
            self.statusMessage.emit("Three.js local asset server could not start.")
            return

        self._web_view = QWebEngineView(self)
        self._page = _DiagnosticWebEnginePage(self._web_view)
        self._web_view.setPage(self._page)
        settings = self._web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, False
        )
        settings.setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False
        )
        self._page.consoleMessage.connect(self._on_console_message)
        page = self._page
        page.setBackgroundColor(QColor("#1a2532"))
        self._channel = QWebChannel(page)
        self._channel.registerObject("bridge", self._bridge)
        page.setWebChannel(self._channel)
        self._web_view.loadFinished.connect(self._on_load_finished)
        layout.addWidget(self._web_view, 1)
        self._web_view.setUrl(QUrl(self._asset_server.url))

    @property
    def web_engine_available(self) -> bool:
        return self._web_view is not None

    @property
    def web_view(self):
        """Expose the QWebEngineView for diagnostics and integration tests."""
        return self._web_view

    def _on_load_finished(self, success: bool) -> None:
        if not success:
            self.statusMessage.emit(
                "Three.js local page failed to load; see Qt WebEngine diagnostics."
            )
            return
        self.statusMessage.emit("Three.js page loaded; waiting for WebGL/WebChannel readiness.")

    def _on_console_message(
        self, level: int, message: str, line_number: int, source_id: str
    ) -> None:
        level_value = getattr(level, "value", level)
        error_level = QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel.value
        if level_value != error_level:
            return
        source = Path(source_id).name if source_id else "viewer.js"
        detail = f"WebEngine JavaScript error in {source}:{line_number}: {message}"
        self.statusMessage.emit(detail)
        self.viewerError.emit(detail)

    def _discard_pending_transfer(self, organ_id: str) -> None:
        pending = self._pending_transfers.pop(str(organ_id), None)
        if pending and self._asset_server is not None:
            for path in pending[1:3]:
                if path:
                    self._asset_server.revoke_mesh(path)

    def _on_mesh_displayed(self, organ_id: str, face_count: int, vertex_count: int) -> None:
        pending = self._pending_transfers.get(organ_id)
        if pending and pending[0] == self._organ_versions.get(organ_id):
            self._pending_transfers.pop(organ_id, None)
            _, path, reference_path, asset, reference_glb = pending
            for old_path in (self._mesh_paths.get(organ_id), self._reference_paths.get(organ_id)):
                if old_path and self._asset_server is not None:
                    self._asset_server.revoke_mesh(old_path)
            self._mesh_paths[organ_id] = path
            if reference_path:
                self._reference_paths[organ_id] = reference_path
                self._sdf_assets[organ_id] = asset
                self._reference_glbs[organ_id] = reference_glb
                self._displayed_sigma[organ_id] = float(asset.metadata['sdf_qa']['sigma_mm'])
                self._displayed_compute_backends[organ_id] = str(asset.metadata.get('compute_backend', 'cpu'))
            else:
                self._displayed_sigma.pop(organ_id, None)
                self._displayed_compute_backends.pop(organ_id, None)
                self._reference_paths.pop(organ_id, None)
                self._reference_glbs.pop(organ_id, None)
                self._sdf_assets.pop(organ_id, None)
        sent = self._sent_options.get(organ_id)
        if sent is not None and sent[0] == self._organ_versions.get(organ_id):
            self._viewer_confirmed[organ_id] = sent[0]
            self._displayed_options[organ_id] = sent[1]
        sent_profile = self._sent_profiles.get(organ_id)
        if sent_profile is not None and sent_profile[0] == self._organ_versions.get(organ_id):
            self._displayed_profiles[organ_id] = sent_profile[1]
        item = self._organ_items.get(organ_id, {})
        self.statusMessage.emit(
            f"{item.get('name', organ_id)} loaded in viewer · {vertex_count:,} vertices, {face_count:,} triangles"
        )

    def _on_viewer_error(self, message: str) -> None:
        self.statusMessage.emit(f"3D viewer error: {message}")
        key = str(message).split(":", 1)[0]
        if key in self._pending_transfers:
            self._discard_pending_transfer(key)
            item = self._organ_items.get(key)
            if item is not None:
                item["pipeline_profile"] = self._displayed_profiles.get(key, "legacy")
                item["sdf_sigma_mm"] = self._displayed_sigma.get(key)
                item["compute_backend"] = self._displayed_compute_backends.get(key, "cpu")
                if key in self._displayed_options:
                    item["options"] = self._displayed_options[key]
            self._send_to_page("smoothingBuildFailed", key, str(message))

    def _on_page_ready(self) -> None:
        if self._closing:
            return
        self._page_ready = True
        pending, self._pending_commands = self._pending_commands, []
        for signal_name, args in pending:
            getattr(self._bridge, signal_name).emit(*args)
        self.statusMessage.emit("Three.js WebChannel is ready.")

    def _send_to_page(self, signal_name: str, *args) -> None:
        if self._closing:
            return
        if not self._page_ready:
            self._pending_commands.append((signal_name, tuple(args)))
            return
        getattr(self._bridge, signal_name).emit(*args)

    @staticmethod
    def _opacity_value(value) -> float:
        opacity = float(value)
        if not np.isfinite(opacity):
            raise ValueError("Organ opacity must be finite.")
        return float(np.clip(opacity, 0.0, 1.0))

    @staticmethod
    def _color_hex(value) -> str:
        if isinstance(value, str):
            candidate = value.strip()
            if len(candidate) == 7 and candidate.startswith("#"):
                try:
                    int(candidate[1:], 16)
                    return candidate.lower()
                except ValueError:
                    pass
        if isinstance(value, QColor):
            return value.name(QColor.NameFormat.HexRgb).lower()
        array = np.asarray(value, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(array)):
            return "#d47a61"
        if float(np.max(array)) <= 1.0:
            array = array * 255.0
        channels = np.clip(np.rint(array), 0, 255).astype(np.uint8)
        return "#" + "".join(f"{int(channel):02x}" for channel in channels)

    def load_organ_records(
        self,
        records,
        specs: dict[str, dict[str, Any]] | None = None,
        *,
        options: MeshBuildOptions | None = None,
    ) -> None:
        """Queue records for progressive, background mesh generation and GLB transfer."""
        if self._closing:
            return
        style_map = specs or {}
        for record in records:
            if record is None:
                continue
            spec = style_map.get(record.organ_id, {})
            color = spec.get("color", "#d47a61")
            opacity = float(spec.get("opacity", 0.95))
            visible = bool(spec.get("visible", True))
            # Use the exact prepared display grid shared with the VTK view. Re-reading
            # the source can bypass CT-grid alignment, clipping and display processing;
            # a source path may also point to a multi-label file rather than this organ.
            self.add_organ_mask(
                record.display_mask_zyx,
                record.display_grid,
                organ_id=record.organ_id,
                name=record.name,
                color=color,
                opacity=opacity,
                visible=visible,
                input_metadata={
                    "source_path": record.source_path,
                    "source_original_voxel_count": int(record.original_voxel_count),
                    "source_original_volume_mm3": float(record.original_volume_mm3),
                    "physical_coordinate_system": "LPS",
                    "mesh_input": "prepared_display_mask",
                },
                options=options,
            )

    def add_organ_mask(
        self,
        mask_zyx: np.ndarray,
        grid,
        *,
        organ_id: str,
        name: str,
        color="#d47a61",
        opacity: float = 0.95,
        visible: bool = True,
        input_metadata: dict[str, Any] | None = None,
        options: MeshBuildOptions | None = None,
        image_texture: dict | None = None,
    ) -> None:
        """Queue an in-memory binary NIfTI mask without changing its source array."""
        key = str(organ_id).strip()
        if not key:
            self.statusMessage.emit("Three.js mesh request rejected: missing organ_id.")
            return
        if key in self._organ_items:
            self._discard_pending_transfer(key)
            self._send_to_page("invalidateOrganLoad", key)
            if self._active_organ_id == key and self._mesh_task is not None:
                self._mesh_task.cancel()
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = {
            "kind": "mask",
            "organ_id": key,
            "source_token": uuid.uuid4().hex,
            "name": str(name or key),
            "mask_zyx": np.asarray(mask_zyx),
            "grid": grid,
            "color": self._color_hex(color),
            "opacity": self._opacity_value(opacity),
            "visible": bool(visible),
            "input_metadata": dict(input_metadata or {}),
            "image_texture": dict(image_texture) if image_texture else None,
            "options": options or self._mesh_options,
        }
        self._pending_organs[key] = self._organ_items[key]
        self._start_next_mesh()

    def add_organ_labelmap(
        self,
        labels_zyx: np.ndarray,
        grid,
        segments: list[dict[str, Any]],
        *,
        input_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Queue multiple named segments from one shared immutable labelmap.

        The shared multi-label array is retained once; individual binary masks
        are materialized one at a time in the mesh worker, avoiding an N-fold
        copy of a CT-sized label volume.
        """
        labels = np.asarray(labels_zyx)
        if labels.ndim != 3 or tuple(labels.shape) != tuple(grid.shape_zyx):
            self.statusMessage.emit("Three.js labelmap rejected: shape does not match patient grid.")
            return
        if labels.dtype.kind not in "uib" or not segments:
            self.statusMessage.emit("Three.js labelmap must be integer-valued and contain segment definitions.")
            return
        if labels.flags.writeable:
            labels = np.array(labels, copy=True, order="C")
            labels.setflags(write=False)
        metadata = dict(input_metadata or {})
        for spec in segments:
            try:
                value = int(spec["label_value"])
                if value <= 0:
                    continue
                key = str(spec.get("organ_id") or f"segment-{value}").strip()
                if not key:
                    continue
                if key in self._organ_items:
                    self._discard_pending_transfer(key)
                    self._send_to_page("invalidateOrganLoad", key)
                    if self._active_organ_id == key and self._mesh_task is not None:
                        self._mesh_task.cancel()
                self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
                item = {
                    "kind": "labelmap", "organ_id": key, "label_value": value,
                    "source_token": uuid.uuid4().hex,
                    "name": str(spec.get("name") or key), "mask_zyx": labels,
                    "grid": grid, "color": self._color_hex(spec.get("color", "#d47a61")),
                    "opacity": self._opacity_value(spec.get("opacity", 0.9)),
                    "visible": bool(spec.get("visible", True)),
                    "input_metadata": {**metadata, "label_value": value},
                    "image_texture": None, "options": self._mesh_options,
                }
                self._organ_items[key] = item
                self._pending_organs[key] = item
            except (KeyError, TypeError, ValueError) as exc:
                self.statusMessage.emit(f"Skipping invalid segment definition: {exc}")
        self._start_next_mesh()

    def add_organ_from_nifti(
        self,
        path: str | Path,
        *,
        organ_id: str | None = None,
        name: str | None = None,
        color="#d47a61",
        opacity: float = 0.95,
        visible: bool = True,
        options: MeshBuildOptions | None = None,
    ) -> None:
        """Load an individual TotalSegmentator NIfTI asynchronously into Three.js."""
        source = Path(path).expanduser()
        key = str(organ_id or source.resolve())
        if key in self._organ_items:
            self._discard_pending_transfer(key)
            self._send_to_page("invalidateOrganLoad", key)
            if self._active_organ_id == key and self._mesh_task is not None:
                self._mesh_task.cancel()
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = {
            "kind": "nifti",
            "organ_id": key,
            "source_token": uuid.uuid4().hex,
            "name": str(name or source.name.removesuffix(".nii.gz").removesuffix(".nii")),
            "path": str(source),
            "color": self._color_hex(color),
            "opacity": self._opacity_value(opacity),
            "visible": bool(visible),
            "options": options or self._mesh_options,
        }
        self._pending_organs[key] = self._organ_items[key]
        self._start_next_mesh()

    def _start_next_mesh(self) -> None:
        if self._closing or self._mesh_task is not None or not self._pending_organs:
            return
        organ_id = next(iter(self._pending_organs))
        item = self._pending_organs.pop(organ_id)
        version = self._organ_versions.get(organ_id, 0)
        self._active_organ_id = organ_id
        self._active_version = version
        options = item["options"]
        previous_asset = self._sdf_assets.get(organ_id)
        reusable_reference = (self._reference_glbs.get(organ_id) if previous_asset is not None
            and previous_asset.metadata.get("source_token") == item.get("source_token") else None)

        def mask_for_item():
            values = np.asarray(item["mask_zyx"])
            if item["kind"] == "labelmap":
                values = np.equal(values, int(item["label_value"])).astype(np.uint8)
                if not np.any(values):
                    return None
            return values

        def work(progress=None):
            _release_idle_mesh_memory()
            profile_name = item.get("pipeline_profile", "legacy")
            if profile_name != "legacy":
                from ..segmentation.engine3d.sdf_viewer_adapter import build_sdf_viewer_assets
                from ..segmentation.threejs_mesh_service import _validate_binary_mask
                if item["kind"] == "nifti":
                    from ..segmentation.threejs_mesh_service import _load_nifti_lps
                    mask, grid, provenance = _load_nifti_lps(item["path"])
                else:
                    mask, grid, provenance = mask_for_item(), item["grid"], item.get("input_metadata")
                    if mask is None:
                        return None
                # Workspace snapshots are already binary; avoid making another
                # full CT-sized copy. Individual NIfTI files may use a non-one
                # foreground label and retain the existing binary validator.
                if item["kind"] == "nifti":
                    mask = _validate_binary_mask(mask)
                result = build_sdf_viewer_assets(mask, grid, organ_id=organ_id, name=item["name"],
                                               profile_name=profile_name, input_metadata=provenance,
                                               sigma_mm=item.get("sdf_sigma_mm"), reference_glb=reusable_reference,
                                               reference_fingerprint=previous_asset.metadata.get("source_fingerprint") if reusable_reference else None,
                                               compute_backend=item.get("compute_backend", "cpu"), progress=progress)
            elif item["kind"] == "nifti":
                result = build_organ_glb_from_nifti(
                    item["path"],
                    organ_id=organ_id,
                    name=item["name"],
                    options=options,
                    cache_dir=self._mesh_cache_dir,
                    progress=progress,
                )
            else:
                mask = mask_for_item()
                if mask is None:
                    return None
                result = build_organ_glb(
                mask,
                item["grid"],
                organ_id=organ_id,
                name=item["name"],
                options=options,
                cache_dir=self._mesh_cache_dir,
                input_metadata=item.get("input_metadata"),
                progress=progress,
            )

            texture = item.get("image_texture")
            if texture:
                from ..segmentation.image_surface_texture import texture_glb
                asset, reference = result if isinstance(result, tuple) else (result, None)
                kwargs = dict(center=texture["center"], width=texture["width"],
                    photometric=texture.get("photometric", "MONOCHROME2"), progress=progress)
                asset.glb_bytes, texture_report = texture_glb(asset.glb_bytes, texture["volume"], texture["grid"], **kwargs)
                if reference is not None:
                    reference, _ = texture_glb(reference, texture["volume"], texture["grid"], **kwargs)
                import hashlib
                asset.metadata["glb_sha256"] = hashlib.sha256(asset.glb_bytes).hexdigest()
                asset.metadata["image_surface_mapping"] = texture_report
                asset.metadata.setdefault("warnings", []).append(texture_report["warning"])
                if texture_report["outside_or_invalid_vertices"]:
                    asset.metadata["warnings"].append(f"{texture_report['outside_or_invalid_vertices']:,} surface vertices could not be sampled; shown in neutral color.")
                result = (asset, reference) if isinstance(result, tuple) else asset
            return result

        def current() -> bool:
            return (
                not self._closing
                and self._organ_versions.get(organ_id, 0) == version
                and organ_id in self._organ_items
            )

        def done(result) -> None:
            if result is None:
                if self._active_organ_id == organ_id and self._active_version == version:
                    self._mesh_task = None
                    self._active_organ_id = None
                self._start_next_mesh()
                return
            asset, reference_glb = result if isinstance(result, tuple) else (result, None)
            asset.metadata["source_token"] = item.get("source_token")
            if self._active_organ_id == organ_id and self._active_version == version:
                self._mesh_task = None
                self._active_organ_id = None
            if current():
                latest = self._organ_items[organ_id]
                if self._asset_server is None:
                    self.statusMessage.emit("3D viewer unavailable: local asset server did not start.")
                    self._start_next_mesh()
                    return
                self._discard_pending_transfer(organ_id)
                mesh_path = reference_path = None
                try:
                    mesh_path = self._asset_server.publish_mesh(asset.glb_bytes)
                    if reference_glb is not None:
                        reference_path = self._asset_server.publish_mesh(reference_glb)
                except (RuntimeError, OSError, MemoryError) as exc:
                    if mesh_path:
                        self._asset_server.revoke_mesh(mesh_path)
                    failed(str(exc))
                    return
                # Keep the current pair alive until the replacement is parsed.
                self._pending_transfers[organ_id] = (version, mesh_path, reference_path, asset, reference_glb)
                self._sent_options[organ_id] = (version, options)
                self._sent_profiles[organ_id] = (version, item.get("pipeline_profile", "legacy"))
                self._send_to_page(
                    "loadOrgan",
                    organ_id,
                    latest["name"],
                    mesh_path,
                    latest["color"],
                    float(latest["opacity"]),
                    bool(latest["visible"]),
                    asset.metadata_json(),
                )
                summary = (
                    f"{latest['name']} mesh prepared; waiting for 3D viewer · {asset.vertex_count:,} vertices, "
                    f"{asset.face_count:,} triangles"
                )
                if asset.metadata.get("warnings"):
                    summary += " · review mesh warnings"
                self.statusMessage.emit(summary)
                def check_viewer_ack() -> None:
                    if not current() or self._viewer_confirmed.get(organ_id) == version:
                        return
                    if not self._page_ready:
                        reason = "viewer page did not become ready"
                    else:
                        reason = "viewer did not confirm the mesh; check the viewer for an error"
                    self.statusMessage.emit(f"{latest['name']} mesh prepared, but {reason}.")
                QTimer.singleShot(20000, check_viewer_ack)
            self._start_next_mesh()

        def failed(message: str) -> None:
            if self._active_organ_id == organ_id and self._active_version == version:
                self._mesh_task = None
                self._active_organ_id = None
            if current():
                self.statusMessage.emit(f"Could not reconstruct {item['name']}: {message}")
                self.viewerError.emit(f"{organ_id}: {message}")
                if organ_id in self._displayed_options:
                    self._organ_items[organ_id]["options"] = self._displayed_options[organ_id]
                self._organ_items[organ_id]["pipeline_profile"] = self._displayed_profiles.get(organ_id, "legacy")
                self._organ_items[organ_id]["sdf_sigma_mm"] = self._displayed_sigma.get(organ_id)
                self._organ_items[organ_id]["compute_backend"] = self._displayed_compute_backends.get(organ_id, "cpu")
                self._send_to_page("smoothingBuildFailed", organ_id, message)
            self._start_next_mesh()

        def cancelled() -> None:
            if self._active_organ_id == organ_id and self._active_version == version:
                self._mesh_task = None
                self._active_organ_id = None
            if current():
                if organ_id in self._displayed_options:
                    self._organ_items[organ_id]["options"] = self._displayed_options[organ_id]
                self._organ_items[organ_id]["pipeline_profile"] = self._displayed_profiles.get(organ_id, "legacy")
                self._organ_items[organ_id]["sdf_sigma_mm"] = self._displayed_sigma.get(organ_id)
                self._organ_items[organ_id]["compute_backend"] = self._displayed_compute_backends.get(organ_id, "cpu")
                self._send_to_page("smoothingBuildFailed", organ_id, "Update cancelled")
                self.statusMessage.emit(f"{item['name']} surface update cancelled; previous surface retained.")
            self._start_next_mesh()

        self._mesh_task = run_background_task(
            self,
            title="Build Three.js Organ Mesh",
            label=f"Preparing {item['name']} GLB mesh…",
            fn=work,
            on_done=done,
            on_error=failed,
            on_cancel=cancelled,
            maximum=5,
            cancellable=True,
            modal=False,
            minimum_duration_ms=300,
        )

    def _remember_viewer_visibility(self, organ_id: str, visible: bool) -> None:
        item = self._organ_items.get(str(organ_id))
        if item is not None:
            item["visible"] = bool(visible)

    def _remember_viewer_style(self, organ_id: str, color: str, opacity: float) -> None:
        item = self._organ_items.get(str(organ_id))
        if item is not None:
            item["color"] = self._color_hex(color)
            item["opacity"] = self._opacity_value(opacity)

    def set_organ_smoothing(self, organ_id: str, iterations: int) -> None:
        """Queue a fresh display mesh from the original snapshot; never smooth a mesh twice."""
        if self._closing:
            return
        key = str(organ_id)
        item = self._organ_items.get(key)
        if item is None:
            return
        if item.get("pipeline_profile", "legacy") != "legacy":
            self._send_to_page("smoothingBuildFailed", key, "Use the SDF profile selector for this organ")
            return
        try:
            count = int(iterations)
            if count < 0 or count > 30:
                raise ValueError("Choose a smoothing level between 0 and 30")
            old_options = item["options"]
            if old_options.smoothing_iterations == count:
                return
            updated = dict(item)
            # The user moved the smoothing control deliberately: do not let the
            # automatic detail guard silently reset the requested value to the
            # raw surface. Keep the unsmoothed source mask immutable and report
            # any topology/component change in asset QA warnings instead.
            updated["options"] = replace(old_options, smoothing_iterations=count,
                                         detail_protection=False,
                                         smoothing_sigma_max_mm=0.5,
                                         taubin_iterations=min(120, count * 4),
                                         reject_topology_regression=True)
        except (TypeError, ValueError) as exc:
            self._send_to_page("smoothingBuildFailed", key, str(exc))
            return
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = updated
        self._pending_organs[key] = updated
        # Any earlier GLB parse in the page must not install after this request.
        self._discard_pending_transfer(key)
        self._send_to_page("invalidateOrganLoad", key)
        if self._active_organ_id == key and self._mesh_task is not None:
            self._mesh_task.cancel()
        self.statusMessage.emit(f"Updating {updated['name']} surface smoothing (level {count}/30)…")
        self._start_next_mesh()

    def set_organ_profile(self, organ_id: str, profile: str) -> None:
        """Rebuild from the source snapshot; legacy path stays available."""
        if self._closing:
            return
        key = str(organ_id)
        item = self._organ_items.get(key)
        if item is None:
            return
        profile = str(profile)
        if profile not in ("legacy", "preview", "high_quality", "ultra_quality"):
            self._send_to_page("smoothingBuildFailed", key, "Unknown reconstruction profile")
            return
        if item.get("pipeline_profile", "legacy") == profile:
            return
        updated = dict(item)
        updated["pipeline_profile"] = profile
        updated["sdf_sigma_mm"] = None  # Selecting a profile restores its suggested default.
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = updated
        self._pending_organs[key] = updated
        self._discard_pending_transfer(key)
        self._send_to_page("invalidateOrganLoad", key)
        if self._active_organ_id == key and self._mesh_task is not None:
            self._mesh_task.cancel()
        self.statusMessage.emit(f"Reconstructing {updated['name']} with {profile}…")
        self._start_next_mesh()

    def set_organ_sdf_sigma(self, organ_id: str, sigma_mm: float) -> None:
        """Explicitly adjust physical SDF smoothing from the original snapshot."""
        key = str(organ_id)
        item = self._organ_items.get(key)
        if self._closing or item is None:
            return
        try:
            value = float(sigma_mm)
            if not np.isfinite(value) or not 0 <= value <= 3:
                raise ValueError("SDF smoothing must be between 0 and 3 mm")
            if item.get("pipeline_profile", "legacy") == "legacy":
                raise ValueError("Choose an SDF profile before adjusting its smoothing")
        except (TypeError, ValueError) as exc:
            self._send_to_page("smoothingBuildFailed", key, str(exc))
            return
        updated = dict(item)
        updated["sdf_sigma_mm"] = value
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = updated
        self._pending_organs[key] = updated
        self._discard_pending_transfer(key)
        self._send_to_page("invalidateOrganLoad", key)
        if self._active_organ_id == key and self._mesh_task is not None:
            self._mesh_task.cancel()
        self.statusMessage.emit(f"Reconstructing {updated['name']} with SDF sigma {value:.1f} mm…")
        self._start_next_mesh()

    def set_organ_compute_backend(self, organ_id: str, backend: str) -> None:
        """Request CPU or opt-in CUDA SDF work from the original snapshot."""
        key = str(organ_id)
        item = self._organ_items.get(key)
        if self._closing or item is None:
            return
        if backend not in ("cpu", "cuda") or item.get("pipeline_profile", "legacy") == "legacy":
            self._send_to_page("smoothingBuildFailed", key, "Choose an SDF profile and a valid compute backend")
            return
        if item.get("compute_backend", "cpu") == backend:
            return
        updated = dict(item)
        updated["compute_backend"] = backend
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._organ_items[key] = updated
        self._pending_organs[key] = updated
        self._discard_pending_transfer(key)
        self._send_to_page("invalidateOrganLoad", key)
        if self._active_organ_id == key and self._mesh_task is not None:
            self._mesh_task.cancel()
        self.statusMessage.emit(f"Reconstructing {updated['name']} with {backend.upper()} compute…")
        self._start_next_mesh()

    def export_organ_glb(self, organ_id: str, mode: str) -> None:
        """Export the displayed single-organ GLB with the current display color."""
        import os
        import re
        import tempfile
        from ..segmentation.colored_glb import color_glb
        key = str(organ_id)
        item = self._organ_items.get(key)
        if self._closing or item is None or mode not in ("reference", "refined"):
            return
        if key in self._pending_transfers or key in self._pending_organs or self._active_organ_id == key:
            self.statusMessage.emit("Wait for the current surface update before exporting.")
            return
        path = self._reference_paths.get(key) if mode == "reference" else self._mesh_paths.get(key)
        payload = self._asset_server.mesh_bytes(path) if self._asset_server and path else None
        if payload is None:
            self.statusMessage.emit("The requested surface is not available for export.")
            return
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", str(item.get("name", "organ"))).strip("-")[:60] or "organ"
        destination, _ = QFileDialog.getSaveFileName(self, "Export colored organ GLB", stem + ".glb", "glTF binary (*.glb)")
        if not destination:
            return
        target = Path(destination)
        if target.suffix.lower() != ".glb":
            target = target.with_name(target.name + ".glb")
        temporary = None
        try:
            output = color_glb(payload, item["color"], item["opacity"])
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".medview-", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                f.write(output)
            os.replace(temporary, target)
            self.statusMessage.emit("Colored GLB exported. Coordinates are Y-up millimetres; some viewers interpret glTF units as metres.")
        except (OSError, ValueError, TypeError, MemoryError) as exc:
            self.statusMessage.emit(f"GLB export failed: {exc}")
            self.viewerError.emit(f"GLB export failed: {exc}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def set_organ_comparison(self, organ_id: str, mode: str) -> None:
        """Switch reference/refined GLBs without changing their patient coordinates."""
        import json
        key = str(organ_id)
        item = self._organ_items.get(key)
        asset = self._sdf_assets.get(key)
        if (self._closing or item is None or asset is None or mode not in ("refined", "reference")
                or key in self._pending_transfers or key in self._pending_organs
                or self._active_organ_id == key):
            return
        path = self._reference_paths.get(key) if mode == "reference" else self._mesh_paths.get(key)
        if not path:
            return
        metadata = json.loads(asset.metadata_json())
        metadata["comparison_mode"] = mode
        if mode == "reference":
            info = metadata["sdf_qa"]["reference"]
            metadata["mesh_face_count"] = info["faces"]
            metadata["mesh_vertex_count"] = info["vertices"]
        self._send_to_page("invalidateOrganLoad", key)
        self._send_to_page("loadOrgan", key, item["name"], path, item["color"],
                           float(item["opacity"]), bool(item["visible"]), json.dumps(metadata))
        self.statusMessage.emit(f"{item['name']}: showing {mode} surface")

    def set_organ_reference_overlay(self, organ_id: str, enabled: bool) -> None:
        """Toggle an additional original-mask translucent surface without moving geometry."""
        key = str(organ_id)
        path = self._reference_paths.get(key)
        if self._closing or key not in self._organ_items or not path:
            return
        if key in self._pending_transfers or key in self._pending_organs or self._active_organ_id == key:
            return
        self._send_to_page("setReferenceOverlay", key, path, bool(enabled))

    def remove_organ(self, organ_id: str) -> None:
        key = str(organ_id)
        self._organ_versions[key] = self._organ_versions.get(key, 0) + 1
        self._discard_pending_transfer(key)
        self._pending_organs.pop(key, None)
        self._organ_items.pop(key, None)
        self._viewer_confirmed.pop(key, None)
        self._sent_options.pop(key, None)
        self._displayed_options.pop(key, None)
        self._sent_profiles.pop(key, None)
        self._displayed_profiles.pop(key, None)
        self._displayed_sigma.pop(key, None)
        self._displayed_compute_backends.pop(key, None)
        self._sdf_assets.pop(key, None)
        self._reference_glbs.pop(key, None)
        reference = self._reference_paths.pop(key, None)
        if reference and self._asset_server is not None:
            self._asset_server.revoke_mesh(reference)
        path = self._mesh_paths.pop(key, None)
        if path and self._asset_server is not None:
            self._asset_server.revoke_mesh(path)
        if self._active_organ_id == key and self._mesh_task is not None:
            self._mesh_task.cancel()
        self._send_to_page("removeOrgan", key)

    def set_organ_visibility(self, organ_id: str, visible: bool) -> None:
        item = self._organ_items.get(str(organ_id))
        if item is not None:
            item["visible"] = bool(visible)
        self._send_to_page("setOrganVisibility", str(organ_id), bool(visible))

    def set_organ_style(self, organ_id: str, *, color=None, opacity=None) -> None:
        item = self._organ_items.get(str(organ_id))
        if item is not None:
            if color is not None:
                item["color"] = self._color_hex(color)
            if opacity is not None:
                item["opacity"] = self._opacity_value(opacity)
            color_value = item["color"]
            opacity_value = item["opacity"]
        else:
            color_value = self._color_hex("#d47a61" if color is None else color)
            opacity_value = self._opacity_value(0.95 if opacity is None else opacity)
        self._send_to_page("setOrganStyle", str(organ_id), color_value, opacity_value)

    def select_organ(self, organ_id: str) -> None:
        self._send_to_page("selectOrgan", str(organ_id))

    def focus_organ(self, organ_id: str) -> None:
        self._send_to_page("focusOrgan", str(organ_id))

    def reset_camera(self) -> None:
        self._send_to_page("resetCamera")

    def set_camera_preset(self, preset: str) -> None:
        self._send_to_page("setCameraPreset", str(preset))

    def set_axes_visible(self, visible: bool) -> None:
        self._send_to_page("setAxesVisible", bool(visible))

    def set_grid_visible(self, visible: bool) -> None:
        self._send_to_page("setGridVisible", bool(visible))

    def set_shadows_enabled(self, visible: bool) -> None:
        self._send_to_page("setShadowsEnabled", bool(visible))

    def shutdown_background(self) -> None:
        if self._closing:
            return
        self._closing = True
        task, self._mesh_task = self._mesh_task, None
        if task is not None:
            task.cancel()
            try:
                from ..background import stop_thread

                stop_thread(task.thread, timeout_ms=0)
            except (ImportError, RuntimeError):
                pass
        self._pending_organs.clear()
        self._pending_commands.clear()
        # Release references to potentially large source snapshots and GLB
        # payloads immediately; an in-flight worker retains only what it needs
        # until its cooperative cancellation reaches the next stage boundary.
        self._mesh_paths.clear()
        self._reference_paths.clear()
        self._reference_glbs.clear()
        self._pending_transfers.clear()
        self._sdf_assets.clear()
        self._organ_items.clear()
        self._organ_versions.clear()
        self._viewer_confirmed.clear()
        self._sent_options.clear()
        self._displayed_options.clear()
        self._sent_profiles.clear()
        self._displayed_profiles.clear()
        self._displayed_sigma.clear()
        self._displayed_compute_backends.clear()
        if self._asset_server is not None:
            self._asset_server.close()
            self._asset_server = None

    def closeEvent(self, event) -> None:
        self.shutdown_background()
        super().closeEvent(event)


class ThreeJSOrganWindow(QMainWindow):
    """Independent migration-stage popup hosting the local Three.js WebGL app."""

    def __init__(self, parent=None, *, mesh_options: MeshBuildOptions | None = None):
        super().__init__(parent, Qt.WindowType.Window)
        self._screen_fit_done = False
        self.setWindowTitle("Three.js 3D Anatomy — MedView (Experimental)")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.view = ThreeJSViewWidget(self, mesh_options=mesh_options)
        self.setCentralWidget(self.view)
        self.view.statusMessage.connect(self.statusBar().showMessage)
        self.statusBar().showMessage(
            "Three.js preview is experimental; the VTK view remains available until validation is complete."
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._screen_fit_done:
            self._screen_fit_done = True
            QTimer.singleShot(0, self._fit_initial_screen)

    def _fit_initial_screen(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        bounds = screen.availableGeometry()
        self.resize(max(1, int(bounds.width() * 0.90)), max(1, int(bounds.height() * 0.88)))
        self.move(bounds.x() + (bounds.width() - self.width()) // 2,
                  bounds.y() + (bounds.height() - self.height()) // 2)

    def load_organ_records(
        self,
        records: dict[str, OrganMaskData],
        specs: dict[str, dict[str, Any]],
        *,
        organ_ids: list[str] | None = None,
    ) -> None:
        selected_ids = list(organ_ids) if organ_ids is not None else list(records)
        self.view.load_organ_records(
            [records[key] for key in selected_ids if key in records],
            specs,
        )

    def shutdown_background(self) -> None:
        self.view.shutdown_background()

    def closeEvent(self, event) -> None:
        self.shutdown_background()
        super().closeEvent(event)
