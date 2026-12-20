"""Main application window."""
from __future__ import annotations

from . import notifications
import logging
import threading


from collections import OrderedDict
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QSize, QTimer, QObject, Signal, QThread, QSettings
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QDragEnterEvent, QDropEvent, QIcon
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QFileDialog,
    QMessageBox,
    QDockWidget,
    QToolBar,
    QStatusBar,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QSlider,
    QSpinBox,
    QTabWidget,
    QSizePolicy,
    QFrame,
    QToolButton,
    QMenu,
    QButtonGroup,
    QComboBox,
    QGroupBox,
    QFormLayout,
)

from .dicom_loader import DicomImage, load_dicom_frames, ensure_pixels_loaded, value_units_label
from .series_model import SeriesManager, SeriesNode, collect_dicom_files
from .viewport import DicomViewport
from .widgets import StudyBrowser, MetadataPanel, WindowLevelPanel
from .widgets.mpr_workstation import MPRWorkstation
from .widgets.pacs_dialog import PacsDialog
from .widgets.tools_panel import ToolsPanel
from .widgets.segmentation_dialog import (
    ROTATION_BEHAVIOR_ASK,
    ROTATION_BEHAVIOR_KEEP,
    ROTATION_BEHAVIOR_PHYSICAL,
    SegmentationDialog,
)
from .widgets.body_localizer import BodyLocalizerWidget
from .volume_preparation import PreparedVolume, prepare_series_volume
from .nrrd_series import is_nrrd_file, load_nrrd_series
from .qt_tasks import run_background_task
from . import icons as app_icons


class _PrefetchWorker(QObject):
    """Decode upcoming cine slices off the GUI thread.

    Once the pixel cache starts evicting (it holds only 128 decoded slices),
    every cine frame beyond that point would otherwise be a fresh
    file-read + decode on the GUI thread.  Decoding a window of upcoming
    slices ahead of time keeps playback smooth for the whole series.
    """

    def __init__(self):
        super().__init__()
        self._jobs: list = []
        self._lock = threading.Lock()
        self._generation = 0
        self._stop = False
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def request(self, images) -> None:
        """Replace the pending decode list with ``images`` (ordered)."""
        with self._lock:
            self._jobs = list(images)
            self._generation += 1
        self._kick()

    def cancel(self) -> None:
        with self._lock:
            self._jobs = []
            self._generation += 1

    def stop(self) -> None:
        self._stop = True
        self.cancel()
        self._wake.set()

    def _kick(self) -> None:
        t = self._thread
        if t is None or not t.is_alive():
            self._thread = threading.Thread(target=self._run, name="medview-cine-prefetch", daemon=True)
            self._thread.start()
        else:
            self._wake.set()

    def _run(self) -> None:
        while not self._stop:
            with self._lock:
                jobs, self._jobs = self._jobs, []
                generation = self._generation
            if not jobs:
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            for image in jobs:
                if self._stop:
                    break
                # A newer request for a different slice window supersedes the
                # rest of this batch; move on to it immediately.
                with self._lock:
                    if self._generation != generation:
                        break
                try:
                    if not (image.pixels_loaded and image.modality_pixels is not None):
                        ensure_pixels_loaded(image)
                except Exception:
                    # A slice that cannot be decoded is reported (not raised)
                    # when the GUI tries to display it.
                    pass


class _LoadWorker(QObject):
    """Background worker to load DICOM files without freezing the UI."""

    progress = Signal(int, int, str)   # index, total, filename
    file_loaded = Signal(object)       # DicomImage
    error = Signal(str, str)           # path, error message
    finished = Signal()

    def __init__(self, paths: list[Path]):
        super().__init__()
        self.paths = paths
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        total = len(self.paths)
        for i, path in enumerate(self.paths, start=1):
            if self._cancelled:
                break
            self.progress.emit(i, total, path.name)
            try:
                # Defer pixel decoding for fast indexing; pixels are loaded on demand.
                # Multi-frame files (PET, NM/SPECT, enhanced CT/MR) yield one
                # image per frame so every frame is browsable and sliceable.
                for img in load_dicom_frames(path, defer_pixels=True):
                    if self._cancelled:
                        break
                    self.file_loaded.emit(img)
            except Exception as e:
                self.error.emit(str(path), str(e))
        self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MedView — DICOM Viewer")
        self.resize(1500, 920)
        self.setMinimumSize(1100, 700)
        self.setAcceptDrops(True)
        self._settings_store = QSettings("MedView", "MedView")
        stored_rotation_behavior = self._settings_store.value(
            "segmentation/rotation_behavior", ROTATION_BEHAVIOR_ASK
        )
        stored_rotation_behavior = str(stored_rotation_behavior or ROTATION_BEHAVIOR_ASK)
        self._rotation_behavior = (
            stored_rotation_behavior
            if stored_rotation_behavior in (
                ROTATION_BEHAVIOR_ASK,
                ROTATION_BEHAVIOR_KEEP,
                ROTATION_BEHAVIOR_PHYSICAL,
            )
            else ROTATION_BEHAVIOR_ASK
        )
        # Window icon
        try:
            icon_path = Path(__file__).resolve().parent / "resources" / "app_icon.png"
            if icon_path.exists():
                self.setWindowIcon(QIcon(str(icon_path)))
        except Exception:
            pass

        self.manager = SeriesManager()
        self._current_series: Optional[SeriesNode] = None
        self._current_index: int = 0

        # Recent files/directories store (SQLite)
        self._recent_store = None
        try:
            from .recent_files import RecentFilesStore
            self._recent_store = RecentFilesStore()
        except Exception:
            self._recent_store = None

        # Cine
        self._cine_timer = QTimer(self)
        self._cine_timer.timeout.connect(self._cine_step)
        self._cine_fps = 10
        self._cine_playing = False
        # Consecutive slices that failed to display during playback; playback
        # stops once this many fail in a row so a bad file cannot loop forever.
        self._cine_decode_failures = 0
        self._cine_max_failures = 3
        self._cine_session_generation = 0
        # Background decoder that keeps the next slices ready for cine.
        self._cine_prefetch = _PrefetchWorker()

        # Loader thread state
        self._loader_thread: Optional[QThread] = None
        self._loader_worker: Optional[_LoadWorker] = None
        self._load_generation: int = 0
        self._pending_load_count = 0
        self._pending_load_paths: set[str] = set()
        self._pending_errors: list[tuple[str, str]] = []
        self._last_loaded_image: Optional[DicomImage] = None
        self._path_discovery_task = None
        self._path_discovery_generation = 0
        self._load_task = None
        self._load_commit_generation = 0
        self._display_generation = 0
        self._display_decode_task = None
        self._display_decode_request = None
        self._display_decode_generation = 0
        self._closing = False

        # The full prepared volume is shared by inline MPR, the MPR workspace,
        # and Segmentation so opening a second view does not decode/stack again.
        self._prepared_volume_cache: tuple[SeriesNode, PreparedVolume] | None = None
        self._mpr2d_volume = None
        self._mpr2d_volume_series_id = None
        self._mpr2d_volume_task = None
        self._mpr2d_generation = 0
        self._mpr2d_refresh_task = None
        self._mpr2d_pending_request = None
        self._mpr2d_refresh_generation = 0
        self._mpr2d_refresh_timer = QTimer(self)
        self._mpr2d_refresh_timer.setSingleShot(True)
        self._mpr2d_refresh_timer.setInterval(25)
        self._mpr2d_refresh_timer.timeout.connect(self._start_pending_mpr2d_refresh)

        # MPR window
        self._mpr_dialog: Optional[MPRWorkstation] = None
        self._mpr_tab_series_id = None
        self._pacs_dialog: Optional[PacsDialog] = None
        self._slicer3d_window = None
        self._segmentation_window: Optional[SegmentationDialog] = None
        self._segmentation_window_series_id = None
        self._seg_tab_widget = None
        self._seg_tab_series_id = None
        self._segmentation_mask = None
        self._segmentation_mask_series_id = None

        # Pixel LRU cache (lazy loading for large series)
        self._pixel_cache: OrderedDict[str, DicomImage] = OrderedDict()
        self._pixel_cache_max = 128  # number of slices to keep decoded in memory

        self._theme = "light"
        self._build_ui()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_status_bar()
        self._connect_signals()
        self._apply_style()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(2)

        self.viewport = DicomViewport()
        self.viewport.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        central_layout.addWidget(self.viewport, 1)

        # Slice / cine navigation bar
        slice_bar = QWidget()
        slice_layout = QHBoxLayout(slice_bar)
        slice_layout.setContentsMargins(6, 2, 6, 2)
        slice_layout.setSpacing(6)

        slice_layout.addWidget(QLabel("Slice:"))
        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.setEnabled(False)
        slice_layout.addWidget(self.slice_slider, 1)

        self.slice_spin = QSpinBox()
        self.slice_spin.setRange(0, 0)
        self.slice_spin.setEnabled(False)
        self.slice_spin.setMinimumWidth(70)
        slice_layout.addWidget(self.slice_spin)

        self.slice_count_label = QLabel("/ 0")
        self.slice_count_label.setStyleSheet("color: #9aa3af;")
        slice_layout.addWidget(self.slice_count_label)

        self.cine_label = QLabel("Cine FPS:")
        self.cine_label.setStyleSheet("color: #9aa3af; margin-left: 8px;")
        slice_layout.addWidget(self.cine_label)
        self.cine_fps_spin = QSpinBox()
        self.cine_fps_spin.setRange(1, 60)
        self.cine_fps_spin.setValue(self._cine_fps)
        self.cine_fps_spin.setSuffix(" fps")
        self.cine_fps_spin.setToolTip("Cine playback speed (frames per second)")
        self.cine_fps_spin.valueChanged.connect(self._on_cine_fps_changed)
        slice_layout.addWidget(self.cine_fps_spin)

        central_layout.addWidget(slice_bar)

        # Center tabs: 2D view + MPR/3D + Segmentation
        self.center_tabs = QTabWidget()
        self.center_tabs.setDocumentMode(True)
        # Navigation remains available from the icon rail; hide duplicate tabs.
        self.center_tabs.tabBar().hide()
        self.center_tabs.addTab(central, app_icons.icon_series(), "2D View")

        self._mpr_tab_container = QWidget()
        self._mpr_tab_layout = QVBoxLayout(self._mpr_tab_container)
        self._mpr_tab_layout.setContentsMargins(0, 0, 0, 0)
        self._mpr_placeholder = QLabel("Open a multi-slice series and switch to this tab for the Advanced MPR Workstation (Axial/Coronal/Sagittal/Oblique, MIP/MinIP, CPR, measurements).")
        self._mpr_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._mpr_placeholder.setStyleSheet("color: #9aa3af; padding: 20px;")
        self._mpr_tab_layout.addWidget(self._mpr_placeholder)
        self.center_tabs.addTab(self._mpr_tab_container, app_icons.icon_mpr(), "MPR Workstation")


        self._seg_tab_container = QWidget()
        self._seg_tab_layout = QVBoxLayout(self._seg_tab_container)
        self._seg_tab_layout.setContentsMargins(0, 0, 0, 0)
        self._seg_placeholder = QLabel("Open a multi-slice series and switch to this tab for segmentation workspace.")
        self._seg_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._seg_placeholder.setStyleSheet("color: #9aa3af; padding: 20px;")
        self._seg_tab_layout.addWidget(self._seg_placeholder)
        self.center_tabs.addTab(self._seg_tab_container, app_icons.icon_ellipse_roi(), "Segmentation")

        self._slicer_tab_container = QWidget()
        self._slicer_tab_layout = QVBoxLayout(self._slicer_tab_container)
        self._slicer_tab_layout.setContentsMargins(0, 0, 0, 0)
        self._slicer_placeholder = QLabel("Open a multi-slice study and select a segment to use the 3D workspace.")
        self._slicer_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._slicer_tab_layout.addWidget(self._slicer_placeholder)
        self._slicer_tab_widget = None
        self._slicer_tab_series_id = None
        self.center_tabs.addTab(self._slicer_tab_container, app_icons.icon_3d(), "3D + Slices")
        self.center_tabs.currentChanged.connect(self._on_center_tab_changed)

        # Left navigation rail
        rail = QFrame()
        rail.setObjectName("leftRail")
        rail.setFixedWidth(42)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(4, 8, 4, 8)
        rail_layout.setSpacing(6)

        def rail_btn(text, icon, tip, checked=False):
            b = QToolButton()
            b.setText(text)
            b.setIcon(icon)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setCheckable(True)
            b.setChecked(checked)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.setMinimumSize(32, 36)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            rail_layout.addWidget(b)
            return b

        self.rail_btn_browse = rail_btn("Browse", app_icons.icon_open_folder(), "Show/hide Study Browser", True)
        self.rail_btn_2d = rail_btn("2D", app_icons.icon_series(), "2D View")
        self.rail_btn_mpr = rail_btn("MPR", app_icons.icon_mpr(), "MPR Workstation")
        self.rail_btn_seg = rail_btn("Segment", app_icons.icon_ellipse_roi(), "Segmentation")
        self.rail_btn_3d = rail_btn("3D", app_icons.icon_3d(), "3D + linked slices")
        self.rail_btn_pacs = rail_btn("PACS", app_icons.icon_open_file(), "PACS Query/Retrieve")
        rail_layout.addStretch(1)
        self.rail_btn_panels = rail_btn("Panels", app_icons.icon_metadata(), "Reset/show side panels")

        self._rail_group = QButtonGroup(self)
        self._rail_group.setExclusive(False)
        # tab-like ones are exclusive among themselves
        self._rail_tab_group = QButtonGroup(self)
        self._rail_tab_group.setExclusive(True)
        for b in (self.rail_btn_2d, self.rail_btn_mpr, self.rail_btn_seg, self.rail_btn_3d):
            self._rail_tab_group.addButton(b)
        self.rail_btn_2d.setChecked(True)

        self.rail_btn_browse.clicked.connect(lambda checked: self.browser_dock.setVisible(checked))
        self.rail_btn_2d.clicked.connect(lambda: self.center_tabs.setCurrentIndex(0))
        self.rail_btn_mpr.clicked.connect(lambda: self.center_tabs.setCurrentIndex(1))
        self.rail_btn_seg.clicked.connect(lambda: self.center_tabs.setCurrentIndex(2))
        self.rail_btn_3d.clicked.connect(lambda: self.center_tabs.setCurrentIndex(3))
        self.rail_btn_pacs.clicked.connect(self.open_pacs)
        self.rail_btn_panels.clicked.connect(self._reset_layout)

        # Central wrapper (rail + tabs)
        center_wrap = QWidget()
        center_wrap_layout = QHBoxLayout(center_wrap)
        center_wrap_layout.setContentsMargins(0, 0, 0, 0)
        center_wrap_layout.setSpacing(0)
        center_wrap_layout.addWidget(rail)
        center_wrap_layout.addWidget(self.center_tabs, 1)
        self.setCentralWidget(center_wrap)

        # Left dock: study browser + tools/properties (right panel removed; merged into left)
        self.study_browser = StudyBrowser()
        self.study_browser.set_manager(self.manager)

        self.tools_panel = ToolsPanel()
        self.wl_panel = WindowLevelPanel()
        self.metadata_panel = MetadataPanel()
        self.body_localizer = BodyLocalizerWidget()

        left_tabs = QTabWidget()
        left_tabs.addTab(self.study_browser, app_icons.icon_open_folder(), "Studies")
        left_tabs.addTab(self.tools_panel, app_icons.icon_length(), "Tools")
        left_tabs.addTab(self.wl_panel, app_icons.icon_wl(), "W/L")
        left_tabs.addTab(self.body_localizer, app_icons.icon_series(), "Localizer")
        left_tabs.addTab(self.metadata_panel, app_icons.icon_metadata(), "Tags")
        self.settings_panel = self._build_settings_panel()
        left_tabs.addTab(self.settings_panel, app_icons.icon_info(), "Settings")
        self._left_tabs = left_tabs
        self._right_tabs = left_tabs  # compatibility

        self.browser_dock = QDockWidget("Browser / Tools", self)
        self.browser_dock.setObjectName("dock_study_browser")
        self.browser_dock.setWidget(left_tabs)
        self.browser_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.browser_dock)

        # Right dock removed (requested) — keep alias for compatibility.
        self.right_dock = self.browser_dock
        self._right_dock_removed = True

        # Keep rail browse button in sync with dock visibility
        self.browser_dock.visibilityChanged.connect(lambda v: self.rail_btn_browse.setChecked(v))
        # Start in a slice-focused layout; the Browse rail button restores it.
        self.browser_dock.hide()
        self.rail_btn_browse.setChecked(False)

        # Initialize inline MPR panel visibility
        try:
            self._update_mpr2d_visibility()
        except Exception:
            pass

    def _build_actions(self) -> None:
        # ---- File ----
        self.act_open_file = QAction("Open File...", self)
        self.act_open_file.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open_file.setStatusTip("Open a DICOM series or a 3-D NRRD volume")
        self.act_open_file.triggered.connect(self.open_file_dialog)

        self.act_open_folder = QAction("Open Folder...", self)
        self.act_open_folder.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_folder.setStatusTip("Open a folder containing DICOM files")
        self.act_open_folder.triggered.connect(self.open_folder_dialog)

        self.act_open_sample = QAction("Open Sample Image", self)
        self.act_open_sample.setStatusTip("Load the bundled sample CT image")
        self.act_open_sample.triggered.connect(self.open_sample)

        self.act_close_study = QAction("Close Current Study", self)
        self.act_close_study.setShortcut(QKeySequence("Ctrl+W"))
        self.act_close_study.setStatusTip("Close currently opened DICOM files/series and clear the viewer")
        self.act_close_study.triggered.connect(self.close_current_study)

        self.act_clear_recent = QAction("Clear Recent Files", self)
        self.act_clear_recent.setStatusTip("Clear the recent files/folders list")
        self.act_clear_recent.triggered.connect(self.clear_recent_files)

        self.act_export_png = QAction("Export View as PNG...", self)
        self.act_export_png.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export_png.setStatusTip("Export the current view (with overlays) as a PNG image")
        self.act_export_png.triggered.connect(self.export_png)

        self.act_export_image = QAction("Export Image (no overlays)...", self)
        self.act_export_image.setStatusTip("Export the rendered image only (no overlays) as PNG")
        self.act_export_image.triggered.connect(self.export_image_only)

        self.act_export_jpeg = QAction("Export View as JPEG...", self)
        self.act_export_jpeg.setStatusTip("Export the current view as a JPEG image")
        self.act_export_jpeg.triggered.connect(self.export_jpeg)

        self.act_export_dicom = QAction("Export DICOM Copy...", self)
        self.act_export_dicom.setStatusTip("Save a copy of the current DICOM file")
        self.act_export_dicom.triggered.connect(self.export_dicom_copy)

        self.act_anonymize = QAction("Anonymize && Export DICOM...", self)
        self.act_anonymize.setStatusTip("Anonymize the current DICOM and save as a new file")
        self.act_anonymize.triggered.connect(self.anonymize_current)

        self.act_exit = QAction("Exit", self)
        self.act_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)

        # ---- Tools (mutually exclusive) ----
        self.act_tool_select = QAction("Select / Move", self)
        self.act_tool_select.setCheckable(True)
        self.act_tool_select.setShortcut(QKeySequence("V"))
        self.act_tool_select.setStatusTip("Select and move/edit measurements")

        self.act_tool_wl = QAction("Window/Level", self)
        self.act_tool_wl.setCheckable(True)
        self.act_tool_wl.setChecked(True)
        self.act_tool_wl.setShortcut(QKeySequence("W"))
        self.act_tool_wl.setStatusTip("Adjust window/level by dragging")

        self.act_tool_pan = QAction("Pan", self)
        self.act_tool_pan.setCheckable(True)
        self.act_tool_pan.setShortcut(QKeySequence("P"))
        self.act_tool_pan.setStatusTip("Pan the image by dragging")

        self.act_tool_zoom = QAction("Zoom", self)
        self.act_tool_zoom.setCheckable(True)
        self.act_tool_zoom.setShortcut(QKeySequence("Z"))
        self.act_tool_zoom.setStatusTip("Zoom the image")

        self.act_tool_length = QAction("Length", self)
        self.act_tool_length.setCheckable(True)
        self.act_tool_length.setShortcut(QKeySequence("L"))
        self.act_tool_length.setStatusTip("Measure distance (click two points)")

        self.act_tool_angle = QAction("Angle", self)
        self.act_tool_angle.setCheckable(True)
        self.act_tool_angle.setShortcut(QKeySequence("A"))
        self.act_tool_angle.setStatusTip("Measure angle (click three points)")

        self.act_tool_rect = QAction("Rect ROI", self)
        self.act_tool_rect.setCheckable(True)
        self.act_tool_rect.setShortcut(QKeySequence("G"))
        self.act_tool_rect.setStatusTip("Rectangle ROI (mean/min/max/std)")

        self.act_tool_ellipse = QAction("Ellipse ROI", self)
        self.act_tool_ellipse.setCheckable(True)
        self.act_tool_ellipse.setShortcut(QKeySequence("E"))
        self.act_tool_ellipse.setStatusTip("Ellipse ROI (mean/min/max/std)")

        self.tool_group = QActionGroup(self)
        self.tool_group.setExclusive(True)
        for a in [self.act_tool_select, self.act_tool_wl, self.act_tool_pan, self.act_tool_zoom,
                  self.act_tool_length, self.act_tool_angle, self.act_tool_rect, self.act_tool_ellipse]:
            self.tool_group.addAction(a)
        self.tool_group.triggered.connect(self._on_tool_action)

        # ---- View ----
        self.act_invert = QAction("Invert", self)
        self.act_invert.setShortcut(QKeySequence("I"))
        self.act_invert.setStatusTip("Invert grayscale")
        self.act_invert.triggered.connect(self._on_invert)

        self.act_reset = QAction("Reset View", self)
        self.act_reset.setShortcut(QKeySequence("R"))
        self.act_reset.setStatusTip("Reset window/level, zoom, and pan")
        self.act_reset.triggered.connect(self._on_reset)

        self.act_fit = QAction("Fit to Window", self)
        self.act_fit.setShortcut(QKeySequence("F"))
        self.act_fit.setStatusTip("Fit image to viewport")
        self.act_fit.triggered.connect(self._on_fit)

        self.act_zoom_1_1 = QAction("Actual Size (1:1)", self)
        self.act_zoom_1_1.setShortcut(QKeySequence("1"))
        self.act_zoom_1_1.triggered.connect(self.viewport.zoom_1_to_1)

        self.act_zoom_in = QAction("Zoom In", self)
        self.act_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.act_zoom_in.triggered.connect(self._zoom_in_active)

        self.act_zoom_out = QAction("Zoom Out", self)
        self.act_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.act_zoom_out.triggered.connect(self._zoom_out_active)

        self.act_rotate_cw = QAction("Rotate 90° CW", self)
        self.act_rotate_cw.setShortcut(QKeySequence("Ctrl+]"))
        self.act_rotate_cw.triggered.connect(self.viewport.rotate_cw)

        self.act_rotate_ccw = QAction("Rotate 90° CCW", self)
        self.act_rotate_ccw.setShortcut(QKeySequence("Ctrl+["))
        self.act_rotate_ccw.triggered.connect(self.viewport.rotate_ccw)

        self.act_flip_h = QAction("Flip Horizontal", self)
        self.act_flip_h.setShortcut(QKeySequence("Ctrl+H"))
        self.act_flip_h.triggered.connect(self.viewport.flip_horizontal)

        self.act_flip_v = QAction("Flip Vertical", self)
        self.act_flip_v.setShortcut(QKeySequence("Ctrl+Shift+H"))
        self.act_flip_v.triggered.connect(self.viewport.flip_vertical)

        self.act_toggle_overlays = QAction("Show Overlays", self)
        self.act_toggle_overlays.setCheckable(True)
        self.act_toggle_overlays.setChecked(True)
        self.act_toggle_overlays.triggered.connect(self._toggle_overlays)

        # ---- Slice / Cine ----
        self.act_next_slice = QAction("Next Slice", self)
        self.act_next_slice.setShortcut(QKeySequence(Qt.Key.Key_PageDown))
        self.act_next_slice.triggered.connect(self.next_slice)

        self.act_prev_slice = QAction("Previous Slice", self)
        self.act_prev_slice.setShortcut(QKeySequence(Qt.Key.Key_PageUp))
        self.act_prev_slice.triggered.connect(self.prev_slice)

        self.act_cine_toggle = QAction("Play/Pause Cine", self)
        self.act_cine_toggle.setShortcut(QKeySequence(Qt.Key.Key_Space))
        self.act_cine_toggle.setStatusTip("Play/pause cine loop for multi-slice series")
        self.act_cine_toggle.triggered.connect(self.toggle_cine)

        # ---- Measurements ----
        self.act_delete_measurement = QAction("Delete Selected Measurement", self)
        self.act_delete_measurement.setShortcut(QKeySequence.StandardKey.Delete)
        self.act_delete_measurement.triggered.connect(self.viewport.delete_selected_measurements)

        self.act_clear_measurements = QAction("Clear All Measurements", self)
        self.act_clear_measurements.setShortcut(QKeySequence("Ctrl+Shift+X"))
        self.act_clear_measurements.triggered.connect(self.viewport.clear_measurements)

        # ---- Advanced ----
        self.act_mpr = QAction("Open MPR View...", self)
        self.act_mpr.setShortcut(QKeySequence("Ctrl+M"))
        self.act_mpr.setStatusTip("Open multi-planar reconstruction (axial/coronal/sagittal) for the current series")
        self.act_mpr.triggered.connect(self.open_mpr)


        self.act_segmentation = QAction("Segmentation...", self)
        self.act_segmentation.setShortcut(QKeySequence("Ctrl+G"))
        self.act_segmentation.setStatusTip("Open segmentation workspace (threshold, region grow, mask, 3D preview)")
        self.act_segmentation.triggered.connect(self.open_segmentation)



        self.act_pacs = QAction("PACS Query/Retrieve...", self)
        self.act_pacs.setShortcut(QKeySequence("Ctrl+P"))
        self.act_pacs.setStatusTip("Query and retrieve studies from a PACS server (C-ECHO/C-FIND/C-GET/C-MOVE)")
        self.act_pacs.triggered.connect(self.open_pacs)

        self.act_store_pacs = QAction("Send Current DICOM to PACS (C-STORE)...", self)
        self.act_store_pacs.setStatusTip("Send the current DICOM file to a PACS server via C-STORE")
        self.act_store_pacs.triggered.connect(self.store_current_to_pacs)

        # ---- Panels ----
        self.act_toggle_browser = QAction("Show Browser / Tools Panel", self)
        self.act_toggle_browser.setShortcut(QKeySequence("Ctrl+B"))
        self.act_toggle_browser.setCheckable(True)
        self.act_toggle_browser.setChecked(True)
        self.act_toggle_browser.setStatusTip("Show/hide the left Browser/Tools panel")
        self.act_toggle_browser.triggered.connect(lambda checked: self.browser_dock.setVisible(checked))
        self.browser_dock.visibilityChanged.connect(self.act_toggle_browser.setChecked)

        self.act_toggle_tools = QAction("Show Tools Tab", self)
        self.act_toggle_tools.setShortcut(QKeySequence("Ctrl+T"))
        self.act_toggle_tools.setStatusTip("Show the Tools tab in the left panel")
        self.act_toggle_tools.triggered.connect(self._show_tools_tab)

        self.act_reset_layout = QAction("Reset Panel Layout", self)
        self.act_reset_layout.setStatusTip("Show and reset side panels to default positions")
        self.act_reset_layout.triggered.connect(self._reset_layout)

        # ---- Settings ----
        self.act_settings = QAction("Settings...", self)
        self.act_settings.setStatusTip("Open application settings (theme, preferences)")
        self.act_settings.triggered.connect(self._show_settings_tab)

        # ---- Help ----
        self.act_about = QAction("About MedView", self)
        self.act_about.setIcon(app_icons.icon_info())
        self.act_about.triggered.connect(self._show_about)

        # ---- Icons ----
        self._refresh_icons()

    def _build_menus(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        file_menu.addAction(self.act_open_file)
        file_menu.addAction(self.act_open_folder)
        file_menu.addAction(self.act_open_sample)
        self.recent_menu = file_menu.addMenu("Open Recent")
        try:
            self.recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        except Exception:
            pass
        self._rebuild_recent_menu()
        file_menu.addSeparator()
        file_menu.addAction(self.act_close_study)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export_png)
        file_menu.addAction(self.act_export_image)
        file_menu.addAction(self.act_export_jpeg)
        file_menu.addAction(self.act_export_dicom)
        file_menu.addSeparator()
        file_menu.addAction(self.act_anonymize)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        view_menu = mb.addMenu("&View")
        view_menu.addAction(self.act_invert)
        view_menu.addAction(self.act_reset)
        view_menu.addAction(self.act_fit)
        view_menu.addAction(self.act_zoom_1_1)
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addSeparator()
        view_menu.addAction(self.act_rotate_cw)
        view_menu.addAction(self.act_rotate_ccw)
        view_menu.addAction(self.act_flip_h)
        view_menu.addAction(self.act_flip_v)
        view_menu.addSeparator()
        view_menu.addAction(self.act_next_slice)
        view_menu.addAction(self.act_prev_slice)
        view_menu.addAction(self.act_cine_toggle)
        view_menu.addSeparator()
        view_menu.addAction(self.act_toggle_overlays)
        view_menu.addSeparator()
        view_menu.addAction(self.act_toggle_browser)
        view_menu.addAction(self.act_toggle_tools)
        view_menu.addAction(self.act_reset_layout)

        tools_menu = mb.addMenu("&Tools")
        tools_menu.addAction(self.act_tool_select)
        tools_menu.addAction(self.act_tool_wl)
        tools_menu.addAction(self.act_tool_pan)
        tools_menu.addAction(self.act_tool_zoom)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_tool_length)
        tools_menu.addAction(self.act_tool_angle)
        tools_menu.addAction(self.act_tool_rect)
        tools_menu.addAction(self.act_tool_ellipse)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_delete_measurement)
        tools_menu.addAction(self.act_clear_measurements)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_mpr)
        tools_menu.addAction(self.act_pacs)
        tools_menu.addAction(self.act_store_pacs)

        seg_menu = mb.addMenu("&Segmentation")
        seg_menu.addAction(self.act_segmentation)
        seg_menu.addSeparator()

        ai_menu = mb.addMenu("&AI Service")
        self.act_ai_start = QAction("Start Local AI Service", self)
        self.act_ai_start.triggered.connect(self._ai_service_start)
        self.act_ai_stop = QAction("Stop Local AI Service", self)
        self.act_ai_stop.triggered.connect(self._ai_service_stop)
        self.act_ai_status = QAction("Check AI Service Status", self)
        self.act_ai_status.triggered.connect(self._ai_service_check)
        ai_menu.addAction(self.act_ai_start)
        ai_menu.addAction(self.act_ai_stop)
        ai_menu.addAction(self.act_ai_status)

        window_menu = mb.addMenu("&Window")
        window_menu.addAction(self.act_toggle_browser)
        window_menu.addAction(self.act_toggle_tools)
        window_menu.addSeparator()
        window_menu.addAction(self.act_reset_layout)
        window_menu.addSeparator()
        window_menu.addAction(self.act_settings)

        help_menu = mb.addMenu("&Help")
        copy_logs = help_menu.addAction("Copy session logs…")
        copy_logs.triggered.connect(lambda: notifications.copy_session_logs(self))
        help_menu.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        # One icon-first row leaves more vertical space for image slices.
        tb = QToolBar("Main Toolbar")
        tb.setObjectName("main_toolbar")
        tb.setIconSize(QSize(20, 20))
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        tb.setStyleSheet("QToolBar { padding: 1px 3px; spacing: 2px; } "
                         "QToolBar QToolButton { padding: 2px 4px; }")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self.application_menu_button = QToolButton(self)
        self.application_menu_button.setToolTip("Application menus")
        self.application_menu_button.setAccessibleName("Application menus")
        self.application_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        application_menu = QMenu(self.application_menu_button)
        for action in self.menuBar().actions():
            if action.menu() is not None:
                application_menu.addMenu(action.menu())
        self.application_menu_button.setMenu(application_menu)
        tb.addWidget(self.application_menu_button)
        self.menuBar().hide()
        for action in (self.act_open_file, self.act_open_folder):
            tb.addAction(action)
        tb.addSeparator()
        for action in (self.act_tool_select, self.act_tool_wl, self.act_tool_pan, self.act_tool_zoom):
            tb.addAction(action)

        # Reuse the existing actions so shortcuts, checked state and signals
        # remain identical regardless of whether the menu or main menu is used.
        self.measure_menu_button = QToolButton(self)
        self.measure_menu_button.setObjectName("measure_menu_button")
        self.measure_menu_button.setToolTip("Measurement tools")
        self.measure_menu_button.setAccessibleName("Measurement tools")
        self.measure_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        measure_menu = QMenu(self.measure_menu_button)
        for action in (self.act_tool_length, self.act_tool_angle, self.act_tool_rect, self.act_tool_ellipse):
            measure_menu.addAction(action)
        self.measure_menu_button.setMenu(measure_menu)
        tb.addWidget(self.measure_menu_button)
        for action in (self.act_invert, self.act_reset, self.act_fit):
            tb.addAction(action)
        tb.addSeparator()
        for action in (self.act_cine_toggle, self.act_mpr, self.act_segmentation):
            tb.addAction(action)
        tb.addSeparator()
        tb2 = tb

        wl_label = QLabel(" W/L: ")
        wl_label.setObjectName("toolbarWlLabel")
        wl_label.setStyleSheet("font-size: 11px; padding-left: 4px;")
        tb2.addWidget(wl_label)
        self.wl_preset_combo = QComboBox()
        self.wl_preset_combo.setToolTip("Window/Level preset")
        self.wl_preset_combo.addItem("Soft Tissue", (40, 400))
        self.wl_preset_combo.addItem("Bone", (400, 1800))
        self.wl_preset_combo.addItem("Brain", (40, 80))
        self.wl_preset_combo.addItem("Lung", (-600, 1500))
        self.wl_preset_combo.addItem("Liver", (60, 150))
        self.wl_preset_combo.addItem("Subdural", (75, 215))
        self.wl_preset_combo.setCurrentIndex(0)
        self.wl_preset_combo.setFixedWidth(120)
        self.wl_preset_combo.setStyleSheet("font-size: 11px; padding: 2px 4px;")
        self.wl_preset_combo.currentIndexChanged.connect(self._on_wl_preset_selected)
        tb2.addWidget(self.wl_preset_combo)

        tb2.addSeparator()
        tb2.addAction(self.act_settings)

    def _build_status_bar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)

        self.status_left = QLabel("Ready. Open a DICOM file or folder to begin.")
        self.status_pixel = QLabel("X: -  Y: -  Value: -")
        self.status_zoom = QLabel("Zoom: 100%")
        self.status_slice = QLabel("Slice: 0 / 0")

        self.status_pixel.setMinimumWidth(280)
        self.status_zoom.setMinimumWidth(100)
        self.status_slice.setMinimumWidth(110)

        sb.addWidget(self.status_left, 1)
        sb.addPermanentWidget(self.status_pixel)
        sb.addPermanentWidget(self.status_zoom)
        sb.addPermanentWidget(self.status_slice)

    def _connect_signals(self) -> None:
        # Study browser
        self.study_browser.seriesSelected.connect(self._on_series_selected)
        self.study_browser.imageSelected.connect(self._on_image_selected)

        # Viewport
        self.viewport.windowLevelChanged.connect(self._on_viewport_window_level)
        self.viewport.cursorMoved.connect(self._on_cursor_moved)
        self.viewport.zoomChanged.connect(self._on_zoom_changed)
        self.viewport.sliceScrollRequested.connect(self._on_slice_scroll_requested)
        self.viewport.measurementChanged.connect(self._on_measurement_changed)

        # W/L panel
        self.wl_panel.windowLevelChanged.connect(self._on_panel_window_level)
        self.wl_panel.invertToggled.connect(self._on_invert)
        self.wl_panel.resetRequested.connect(self._on_reset)
        self.wl_panel.fitRequested.connect(self._on_fit)
        self.wl_panel.zoomInRequested.connect(self.viewport.zoom_in)
        self.wl_panel.zoomOutRequested.connect(self.viewport.zoom_out)

        # Tools panel
        self.tools_panel.toolSelected.connect(self._set_tool_by_name)
        self.tools_panel.invertRequested.connect(self._on_invert)
        self.tools_panel.resetRequested.connect(self._on_reset)
        self.tools_panel.fitRequested.connect(self._on_fit)
        self.tools_panel.rotateCWRequested.connect(self.viewport.rotate_cw)
        self.tools_panel.rotateCCWRequested.connect(self.viewport.rotate_ccw)
        self.tools_panel.flipHRequested.connect(self.viewport.flip_horizontal)
        self.tools_panel.flipVRequested.connect(self.viewport.flip_vertical)
        self.tools_panel.cineToggleRequested.connect(self.toggle_cine)
        self.tools_panel.mprRequested.connect(self.open_mpr)
        self.tools_panel.exportRequested.connect(self.export_png)
        self.tools_panel.deleteMeasurementRequested.connect(self.viewport.delete_selected_measurements)
        self.tools_panel.clearMeasurementsRequested.connect(self.viewport.clear_measurements)

        # Slice controls
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        self.slice_spin.valueChanged.connect(self._on_slice_spin_changed)

    # ------------------------------------------------------------------ Settings / Theme
    def _build_settings_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        title = QLabel("Settings")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        layout.addWidget(title)

        theme_group = QGroupBox("Appearance")
        form = QFormLayout(theme_group)
        form.setContentsMargins(10, 12, 10, 10)
        form.setSpacing(8)

        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Light", "light")
        self.theme_combo.addItem("Dark", "dark")
        # set current
        current = getattr(self, "_theme", "light")
        idx = self.theme_combo.findData(current)
        self.theme_combo.setCurrentIndex(max(0, idx))
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        form.addRow("Theme:", self.theme_combo)

        hint = QLabel("Theme applies to the main application UI.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888; font-size: 11px;")
        form.addRow("", hint)
        layout.addWidget(theme_group)

        segmentation_group = QGroupBox("Segmentation Views")
        segmentation_form = QFormLayout(segmentation_group)
        segmentation_form.setContentsMargins(10, 12, 10, 10)
        segmentation_form.setSpacing(8)

        self.rotation_behavior_combo = QComboBox()
        self.rotation_behavior_combo.addItem("Ask on every rotation", ROTATION_BEHAVIOR_ASK)
        self.rotation_behavior_combo.addItem("Keep current sizing", ROTATION_BEHAVIOR_KEEP)
        self.rotation_behavior_combo.addItem(
            "Preserve physical scale", ROTATION_BEHAVIOR_PHYSICAL
        )
        rotation_index = self.rotation_behavior_combo.findData(
            getattr(self, "_rotation_behavior", ROTATION_BEHAVIOR_ASK)
        )
        self.rotation_behavior_combo.setCurrentIndex(max(0, rotation_index))
        self.rotation_behavior_combo.setToolTip(
            "Choose whether segmentation views ask, keep their current sizing, "
            "or preserve physical scale when rotated."
        )
        self.rotation_behavior_combo.currentIndexChanged.connect(
            self._on_rotation_behavior_changed
        )
        segmentation_form.addRow("Rotation behavior:", self.rotation_behavior_combo)

        rotation_hint = QLabel(
            "When asked, Yes keeps the current view sizing; No adjusts for voxel "
            "spacing at the same displayed scale. Flips retain scale. Independent "
            "width/height changes remain available through Adjust Size."
        )
        rotation_hint.setWordWrap(True)
        rotation_hint.setStyleSheet("color: #888; font-size: 11px;")
        segmentation_form.addRow("", rotation_hint)
        layout.addWidget(segmentation_group)

        layout.addStretch(1)
        return w

    def _show_settings_tab(self):
        # Settings tab is the last tab in left dock tabs
        try:
            tabs = getattr(self, "_left_tabs", None)
            if tabs is None:
                return
            for i in range(tabs.count()):
                if tabs.tabText(i).lower() == "settings":
                    tabs.setCurrentIndex(i)
                    self.browser_dock.setVisible(True)
                    return
            # fallback: show last
            tabs.setCurrentIndex(tabs.count() - 1)
            self.browser_dock.setVisible(True)
        except Exception:
            pass

    def _on_theme_changed(self, _index: int = 0):
        try:
            theme = self.theme_combo.currentData()
        except Exception:
            theme = "light"
        if not theme:
            theme = "light"
        self._theme = theme
        self._apply_style()

    def _on_rotation_behavior_changed(self, _index: int = 0) -> None:
        try:
            behavior = self.rotation_behavior_combo.currentData()
        except Exception:
            behavior = ROTATION_BEHAVIOR_ASK
        if behavior not in (
            ROTATION_BEHAVIOR_ASK,
            ROTATION_BEHAVIOR_KEEP,
            ROTATION_BEHAVIOR_PHYSICAL,
        ):
            behavior = ROTATION_BEHAVIOR_ASK
        self._rotation_behavior = behavior
        self._settings_store.setValue("segmentation/rotation_behavior", behavior)
        self._settings_store.sync()

        # Apply the preference immediately to an open standalone or embedded
        # segmentation workspace; newly opened workspaces receive it as well.
        for name in ("_segmentation_window", "_seg_tab_widget"):
            dialog = getattr(self, name, None)
            if dialog is None:
                continue
            try:
                dialog.set_rotation_behavior(behavior)
            except Exception:
                pass

    # ------------------------------------------------------------------ Style
    def _apply_style(self) -> None:
        theme = getattr(self, "_theme", "light")
        try:
            app_icons.set_theme(theme)
        except Exception:
            pass
        if theme == "light":
            self._apply_light_style()
        else:
            self._apply_dark_style()
        self._style_tab_scroll_arrows(theme)
        try:
            self._refresh_icons()
        except Exception:
            pass
        try:
            self._propagate_theme_to_widgets()
        except Exception:
            pass

    def _style_tab_scroll_arrows(self, theme: str) -> None:
        """QTabBar scroll arrows are QToolButtons and lose their glyph to the
        generic QToolButton stylesheet; give them themed styling/icons."""
        try:
            from .widgets.tab_scroll import style_tab_scroll_buttons
            style_tab_scroll_buttons(self, theme)
        except Exception:
            pass

    def _propagate_theme_to_widgets(self) -> None:
        theme = getattr(self, "_theme", "light")
        for name in ("_segmentation_window", "_seg_tab_widget", "_mpr_dialog", "body_localizer"):
            w = getattr(self, name, None)
            if w is None:
                continue
            try:
                if hasattr(w, "apply_theme"):
                    w.apply_theme(theme)
            except Exception:
                pass

    def _apply_dark_style(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #2f333b;
                color: #e4e8ee;
                font-size: 12px;
            }
            QMenuBar {
                background-color: #2a2e36;
                color: #e4e8ee;
                border-bottom: 1px solid #55606d;
                padding: 2px;
            }
            QMenuBar::item { padding: 6px 10px; background: transparent; border-radius: 4px; }
            QMenuBar::item:selected { background: #3d4450; }
            QMenu {
                background-color: #353a43;
                color: #e4e8ee;
                border: 1px solid #5d6877;
                padding: 4px;
            }
            QMenu::item { padding: 6px 28px; border-radius: 4px; }
            QMenu::item:selected { background-color: #55789d; color: #ffffff; }
            QMenu::separator { height: 1px; background: #5d6877; margin: 4px 8px; }
            QToolBar {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #404752, stop:1 #353b44);
                border-bottom: 1px solid #55606d;
                spacing: 4px;
                padding: 4px 6px;
            }
            QToolButton {
                background: transparent;
                color: #e4e8ee;
                border: 1px solid transparent;
                padding: 4px 8px;
                border-radius: 4px;
                min-width: 0px;
            }
            QToolButton:hover { background: #545d6a; border-color: #7b8a9c; }
            QToolButton:checked { background: #55789d; border-color: #7fb2e8; color: #ffffff; }
            QDockWidget { font-weight: 600; titlebar-close-icon: none; titlebar-normal-icon: none; }
            QDockWidget::title {
                background: #3a404a;
                padding: 8px 10px;
                border-bottom: 1px solid #55606d;
                color: #e9edf2;
            }
            QTreeWidget, QTableWidget {
                background-color: #272b32;
                alternate-background-color: #2f343c;
                border: 1px solid #596373;
                gridline-color: #596373;
                outline: none;
                selection-background-color: #55789d;
                color: #e4e8ee;
            }
            QTreeWidget::item { padding: 4px; }
            QTreeWidget::item:selected, QTableWidget::item:selected {
                background-color: #55789d;
                color: #ffffff;
            }
            QHeaderView::section {
                background-color: #3a404a;
                color: #e4e8ee;
                border: none;
                border-right: 1px solid #596373;
                border-bottom: 1px solid #596373;
                padding: 5px 6px;
                font-weight: 600;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #24282f;
                color: #e6eaef;
                border: 1px solid #5f6978;
                border-radius: 4px;
                padding: 5px 6px;
                selection-background-color: #5f8fc2;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #7fb2e8; }
            QComboBox::drop-down { border: none; width: 20px; }
            QComboBox QAbstractItemView {
                background-color: #353a43;
                color: #e4e8ee;
                selection-background-color: #55789d;
                border: 1px solid #5d6877;
            }
            QPushButton {
                background-color: #3d4450;
                color: #e6eaef;
                border: 1px solid #6a7585;
                border-radius: 5px;
                padding: 7px 10px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #4a5260; border-color: #8ab7e6; }
            QPushButton:pressed { background-color: #333840; }
            QPushButton:disabled { background-color: #2f333b; color: #a8b2bf; border-color: #5a6370; }
            QSlider::groove:horizontal { height: 5px; background: #5e6875; border-radius: 2px; }
            QSlider::handle:horizontal {
                background: #f3f7fb; border: 2px solid #7fb2e8; width: 12px; margin: -5px 0; border-radius: 7px;
            }
            QGroupBox {
                border: 1px solid #5d6776; border-radius: 8px; margin-top: 10px; padding-top: 10px; font-weight: 600;
                background-color: #2b2f37;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #e9edf2; }
            QStatusBar { background-color: #3f6a5b; color: #f2fbf8; border-top: 1px solid #6fa48d; min-height: 22px; }
            QStatusBar QLabel { background: transparent; color: #f2fbf8; padding: 0 4px; font-size: 11px; }
            QTabWidget::pane { border: 1px solid #596373; background: #2f333b; top: -1px; }
            QTabBar::tab {
                background: #3a404a; color: #d8dee7; padding: 8px 14px;
                border: 1px solid #596373; border-bottom: none; margin-right: 2px;
                border-top-left-radius: 6px; border-top-right-radius: 6px;
            }
            QTabBar::tab:selected { background: #454d59; color: #ffffff; border-color: #7fb2e8; }
            QTabBar::tab:hover { background: #4c5562; color: #ffffff; }
            QScrollBar:vertical { background: #272b32; width: 12px; margin: 0; }
            QScrollBar::handle:vertical { background: #6a7585; min-height: 20px; border-radius: 5px; margin: 2px; }
            QScrollBar::handle:vertical:hover { background: #8f9cad; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar:horizontal { background: #272b32; height: 12px; margin: 0; }
            QScrollBar::handle:horizontal { background: #6a7585; min-width: 20px; border-radius: 5px; margin: 2px; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
            QSplitter::handle { background: #596373; }
            QFrame#leftRail {
                background-color: #2a2e36;
                border-right: 1px solid #596373;
            }
            QFrame#leftRail QToolButton {
                background: transparent;
                color: #dce2ea;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 6px 4px;
                font-size: 10px;
                min-width: 0px;
            }
            QFrame#leftRail QToolButton:hover {
                background: #3d4450;
                border-color: #6a7585;
                color: #ffffff;
            }
            QFrame#leftRail QToolButton:checked {
                background: #55789d;
                border-color: #7fb2e8;
                color: #ffffff;
            }
        """)
        self._apply_theme_extras("dark")

    def _apply_light_style(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #f5f7fa;
                color: #1f2a33;
                font-size: 12px;
            }
            QMenuBar {
                background-color: #eef2f6;
                color: #1f2a33;
                border-bottom: 1px solid #cfd8e3;
                padding: 2px;
            }
            QMenuBar::item { padding: 6px 10px; background: transparent; border-radius: 4px; }
            QMenuBar::item:selected { background: #dbe7f5; }
            QMenu {
                background-color: #ffffff;
                color: #1f2a33;
                border: 1px solid #c7d3df;
                padding: 4px;
            }
            QMenu::item { padding: 6px 28px; border-radius: 4px; }
            QMenu::item:selected { background-color: #dcecff; color: #102030; }
            QMenu::separator { height: 1px; background: #d3dbe5; margin: 4px 8px; }
            QToolBar {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #f7f9fc, stop:1 #e9eef4);
                border-bottom: 1px solid #cfd8e3;
                spacing: 4px;
                padding: 4px 6px;
            }
            QToolButton {
                background: transparent;
                color: #1f2a33;
                border: 1px solid transparent;
                padding: 4px 8px;
                border-radius: 4px;
                min-width: 0px;
            }
            QToolButton:hover { background: #e2ebf6; border-color: #9db7d6; }
            QToolButton:checked { background: #d3e6fb; border-color: #4a90e2; color: #0f2238; }
            QDockWidget { font-weight: 600; titlebar-close-icon: none; titlebar-normal-icon: none; }
            QDockWidget::title {
                background: #e9eef4;
                padding: 8px 10px;
                border-bottom: 1px solid #cfd8e3;
                color: #1f2a33;
            }
            QTreeWidget, QTableWidget {
                background-color: #ffffff;
                alternate-background-color: #f6f8fb;
                border: 1px solid #ccd7e3;
                gridline-color: #d6dde6;
                outline: none;
                selection-background-color: #cfe3fb;
                color: #1f2a33;
            }
            QTreeWidget::item { padding: 4px; }
            QTreeWidget::item:selected, QTableWidget::item:selected {
                background-color: #cfe3fb;
                color: #102030;
            }
            QHeaderView::section {
                background-color: #eef2f7;
                color: #243242;
                border: none;
                border-right: 1px solid #d3dce7;
                border-bottom: 1px solid #ccd7e3;
                padding: 5px 6px;
                font-weight: 600;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #ffffff;
                color: #1f2a33;
                border: 1px solid #bfcad7;
                border-radius: 4px;
                padding: 5px 6px;
                selection-background-color: #b9d7fb;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #4a90e2; }
            QComboBox::drop-down { border: none; width: 20px; }
            QPushButton {
                background-color: #f2f5f8;
                color: #1f2a33;
                border: 1px solid #bfcad7;
                border-radius: 5px;
                padding: 7px 10px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #e6eef8; border-color: #4a90e2; }
            QPushButton:pressed { background-color: #dbe7f5; }
            QSlider::groove:horizontal { height: 5px; background: #c8d5e3; border-radius: 2px; }
            QSlider::handle:horizontal {
                background: #ffffff; border: 2px solid #4a90e2; width: 12px; margin: -5px 0; border-radius: 7px;
            }
            QGroupBox {
                border: 1px solid #ccd7e3; border-radius: 8px; margin-top: 10px; padding-top: 10px; font-weight: 600;
                background-color: #fbfcfe;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #243242; }
            QStatusBar { background-color: #e7f3ee; color: #1f3b2f; border-top: 1px solid #b9d8ca; min-height: 22px; }
            QStatusBar QLabel { background: transparent; color: #1f3b2f; padding: 0 4px; font-size: 11px; }
            QTabWidget::pane { border: 1px solid #ccd7e3; background: #f5f7fa; top: -1px; }
            QTabBar::tab {
                background: #e9eef4; color: #415266; padding: 8px 14px;
                border: 1px solid #ccd7e3; border-bottom: none; margin-right: 2px;
                border-top-left-radius: 6px; border-top-right-radius: 6px;
            }
            QTabBar::tab:selected { background: #f7f9fc; color: #1f2a33; border-color: #8fb3dd; }
            QTabBar::tab:hover { background: #f0f4f9; color: #1f2a33; }
            QScrollBar:vertical { background: #eef2f6; width: 12px; margin: 0; }
            QScrollBar::handle:vertical { background: #b8c7d8; min-height: 20px; border-radius: 5px; margin: 2px; }
            QScrollBar::handle:vertical:hover { background: #93aaca; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar:horizontal { background: #eef2f6; height: 12px; margin: 0; }
            QScrollBar::handle:horizontal { background: #b8c7d8; min-width: 20px; border-radius: 5px; margin: 2px; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
            QSplitter::handle { background: #ccd7e3; }
            QFrame#leftRail {
                background-color: #e9eef4;
                border-right: 1px solid #ccd7e3;
            }
            QFrame#leftRail QToolButton {
                background: transparent;
                color: #44566b;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 6px 4px;
                font-size: 10px;
                min-width: 0px;
            }
            QFrame#leftRail QToolButton:hover {
                background: #dde8f5;
                border-color: #b7cbe2;
                color: #1f2a33;
            }
            QFrame#leftRail QToolButton:checked {
                background: #d3e6fb;
                border-color: #4a90e2;
                color: #102030;
            }
        """)
        self._apply_theme_extras("light")

    def _refresh_icons(self) -> None:
        """(Re)apply icons so they match the active theme."""
        try:
            # Actions
            if hasattr(self, 'act_open_file'): self.act_open_file.setIcon(app_icons.icon_open_file())
            if hasattr(self, 'act_open_folder'): self.act_open_folder.setIcon(app_icons.icon_open_folder())
            if hasattr(self, 'act_open_sample'): self.act_open_sample.setIcon(app_icons.icon_open_file())
            if hasattr(self, 'act_export_png'): self.act_export_png.setIcon(app_icons.icon_export())
            if hasattr(self, 'act_export_image'): self.act_export_image.setIcon(app_icons.icon_export())
            if hasattr(self, 'act_export_jpeg'): self.act_export_jpeg.setIcon(app_icons.icon_export())
            if hasattr(self, 'act_export_dicom'): self.act_export_dicom.setIcon(app_icons.icon_export())
            if hasattr(self, 'act_anonymize'): self.act_anonymize.setIcon(app_icons.icon_info())

            if hasattr(self, 'act_tool_select'): self.act_tool_select.setIcon(app_icons.icon_select())
            if hasattr(self, 'act_tool_wl'): self.act_tool_wl.setIcon(app_icons.icon_wl())
            if hasattr(self, 'act_tool_pan'): self.act_tool_pan.setIcon(app_icons.icon_pan())
            if hasattr(self, 'act_tool_zoom'): self.act_tool_zoom.setIcon(app_icons.icon_zoom())
            if hasattr(self, 'act_tool_length'): self.act_tool_length.setIcon(app_icons.icon_length())
            if hasattr(self, 'act_tool_angle'): self.act_tool_angle.setIcon(app_icons.icon_angle())
            if hasattr(self, 'act_tool_rect'): self.act_tool_rect.setIcon(app_icons.icon_rect_roi())
            if hasattr(self, 'act_tool_ellipse'): self.act_tool_ellipse.setIcon(app_icons.icon_ellipse_roi())

            if hasattr(self, 'act_invert'): self.act_invert.setIcon(app_icons.icon_invert())
            if hasattr(self, 'act_reset'): self.act_reset.setIcon(app_icons.icon_reset())
            if hasattr(self, 'act_fit'): self.act_fit.setIcon(app_icons.icon_fit())
            if hasattr(self, 'act_zoom_1_1'): self.act_zoom_1_1.setIcon(app_icons.icon_zoom())
            if hasattr(self, 'act_zoom_in'): self.act_zoom_in.setIcon(app_icons.icon_zoom_in())
            if hasattr(self, 'act_zoom_out'): self.act_zoom_out.setIcon(app_icons.icon_zoom_out())
            if hasattr(self, 'act_rotate_cw'): self.act_rotate_cw.setIcon(app_icons.icon_rotate_cw())
            if hasattr(self, 'act_rotate_ccw'): self.act_rotate_ccw.setIcon(app_icons.icon_rotate_ccw())
            if hasattr(self, 'act_flip_h'): self.act_flip_h.setIcon(app_icons.icon_flip_h())
            if hasattr(self, 'act_flip_v'): self.act_flip_v.setIcon(app_icons.icon_flip_v())
            if hasattr(self, 'act_toggle_overlays'): self.act_toggle_overlays.setIcon(app_icons.icon_brightness())

            if hasattr(self, 'act_next_slice'): self.act_next_slice.setIcon(app_icons.icon_pan())  # fallback
            if hasattr(self, 'act_prev_slice'): self.act_prev_slice.setIcon(app_icons.icon_pan())
            if hasattr(self, 'act_cine_toggle'): self.act_cine_toggle.setIcon(app_icons.icon_cine_pause() if getattr(self, '_cine_playing', False) else app_icons.icon_cine_play())

            if hasattr(self, 'act_delete_measurement'): self.act_delete_measurement.setIcon(app_icons.icon_delete())
            if hasattr(self, 'act_clear_measurements'): self.act_clear_measurements.setIcon(app_icons.icon_delete())
            if hasattr(self, 'act_mpr'): self.act_mpr.setIcon(app_icons.icon_mpr())
            if hasattr(self, 'act_segmentation'): self.act_segmentation.setIcon(app_icons.icon_ellipse_roi())
            if hasattr(self, 'act_pacs'): self.act_pacs.setIcon(app_icons.icon_open_folder())
            if hasattr(self, 'act_settings'):
                try:
                    self.act_settings.setIcon(app_icons.icon_settings())
                except Exception:
                    self.act_settings.setIcon(app_icons.icon_info())
            if hasattr(self, 'act_about'): self.act_about.setIcon(app_icons.icon_info())

            if hasattr(self, "application_menu_button"):
                self.application_menu_button.setIcon(app_icons.icon_menu())
            if hasattr(self, "measure_menu_button"):
                self.measure_menu_button.setIcon(app_icons.icon_length())

            # Rail buttons
            if hasattr(self, 'rail_btn_browse'): self.rail_btn_browse.setIcon(app_icons.icon_open_folder())
            if hasattr(self, 'rail_btn_2d'): self.rail_btn_2d.setIcon(app_icons.icon_series())
            if hasattr(self, 'rail_btn_mpr'): self.rail_btn_mpr.setIcon(app_icons.icon_mpr())
            if hasattr(self, 'rail_btn_seg'): self.rail_btn_seg.setIcon(app_icons.icon_ellipse_roi())
            if hasattr(self, 'rail_btn_3d'): self.rail_btn_3d.setIcon(app_icons.icon_3d())
            if hasattr(self, 'rail_btn_pacs'): self.rail_btn_pacs.setIcon(app_icons.icon_open_file())
            if hasattr(self, 'rail_btn_panels'): self.rail_btn_panels.setIcon(app_icons.icon_metadata())

            # Left tabs
            if hasattr(self, '_left_tabs'):
                tabs = self._left_tabs
                # Order: Studies, Tools, W/L, Localizer, Tags, Settings
                icons = [app_icons.icon_open_folder(), app_icons.icon_length(), app_icons.icon_wl(),
                         app_icons.icon_series(), app_icons.icon_metadata()]
                try:
                    icons.append(app_icons.icon_settings())
                except Exception:
                    icons.append(app_icons.icon_info())
                for i, ic in enumerate(icons):
                    if i < tabs.count():
                        tabs.setTabIcon(i, ic)

            # Center tabs
            if hasattr(self, 'center_tabs'):
                ct = self.center_tabs
                if ct.count() > 0: ct.setTabIcon(0, app_icons.icon_series())
                if ct.count() > 1: ct.setTabIcon(1, app_icons.icon_mpr())
                if ct.count() > 2: ct.setTabIcon(2, app_icons.icon_ellipse_roi())
                if ct.count() > 3: ct.setTabIcon(3, app_icons.icon_3d())
        except Exception:
            pass

    def _apply_theme_extras(self, theme: str) -> None:
        """Update a few hardcoded inline-styled widgets so they remain readable in both themes."""
        muted = "#9aa3af" if theme == "dark" else "#5f6f82"
        try:
            if hasattr(self, "_mpr_placeholder"):
                self._mpr_placeholder.setStyleSheet(f"color: {muted}; padding: 20px;")
            if hasattr(self, "_seg_placeholder"):
                self._seg_placeholder.setStyleSheet(f"color: {muted}; padding: 20px;")
            if hasattr(self, "slice_count_label"):
                self.slice_count_label.setStyleSheet(f"color: {muted};")
            if hasattr(self, "cine_label"):
                self.cine_label.setStyleSheet(f"color: {muted}; margin-left: 8px;")
        except Exception:
            pass

    def _prepared_volume_for_series(self, series: SeriesNode) -> PreparedVolume | None:
        cached = self._prepared_volume_cache
        if cached is not None and cached[0] is series:
            return cached[1]
        return None

    def _remember_prepared_volume(
        self, prepared: PreparedVolume, source_series: SeriesNode
    ) -> None:
        """Cache one current-series volume and share it with workspaces still loading."""
        if (
            self._closing
            or source_series is not self._current_series
            or not isinstance(prepared, PreparedVolume)
        ):
            return
        cached = self._prepared_volume_cache
        if cached is not None and cached[0] is source_series and cached[1] is prepared:
            return
        self._prepared_volume_cache = (source_series, prepared)
        series_id = id(source_series)
        if (
            self._mpr2d_volume is None
            or self._mpr2d_volume_series_id != series_id
        ):
            if self._mpr2d_volume_task is not None:
                self._cancel_mpr2d_preparation()
            self._adopt_mpr2d_prepared_volume(prepared, series_id)
            if hasattr(self, "_mpr2d_panel"):
                self._refresh_mpr2d_views()

        # If two workspaces were opened together, the first one to finish can
        # cancel the other one's duplicate decode/stack job and install this
        # same array instead.
        candidates = (
            (getattr(self, "_mpr_dialog", None), getattr(self, "_mpr_tab_series_id", None)),
            (getattr(self, "_seg_tab_widget", None), getattr(self, "_seg_tab_series_id", None)),
            (
                getattr(self, "_segmentation_window", None),
                getattr(self, "_segmentation_window_series_id", None),
            ),
        )
        for widget, candidate_series_id in candidates:
            if widget is None or candidate_series_id != series_id:
                continue
            needs_volume = (
                hasattr(widget, "engine") and getattr(widget, "engine", None) is None
            ) or (
                hasattr(widget, "volume") and getattr(widget, "volume", None) is None
            )
            if not needs_volume:
                continue
            adopter = getattr(widget, "use_prepared_volume", None)
            if adopter is not None:
                try:
                    adopter(prepared)
                except Exception:
                    pass

    # ------------------------------------------------------------------ Inline 2D MPR panel
    def _update_mpr2d_visibility(self):
        try:
            show_cor = self.chk_mpr2d_coronal.isChecked()
            show_sag = self.chk_mpr2d_sagittal.isChecked()
            show_ax = self.chk_mpr2d_axial.isChecked()
            self._mpr2d_coronal_wrap.setVisible(show_cor)
            self._mpr2d_sagittal_wrap.setVisible(show_sag)
            self._mpr2d_axial_wrap.setVisible(show_ax)
            any_on = show_cor or show_sag or show_ax
            self._mpr2d_panel.setVisible(any_on)
            self._refresh_mpr2d_views()
        except Exception:
            pass

    def _adopt_mpr2d_prepared_volume(
        self, prepared: PreparedVolume, series_id: int
    ) -> None:
        self._mpr2d_volume = prepared.volume
        self._mpr2d_volume_series_id = series_id
        self._mpr2d_ref_imgs = prepared.images
        self._mpr2d_spacing_row = prepared.spacing_row
        self._mpr2d_spacing_col = prepared.spacing_col
        self._mpr2d_slice_spacing = prepared.spacing_slice

    def _ensure_mpr2d_volume(self):
        """Return a cached inline-MPR volume or start cancellable preparation."""
        series = self._current_series
        if series is None or len(series.images) < 2:
            self._cancel_mpr2d_preparation()
            self._mpr2d_volume = None
            self._mpr2d_volume_series_id = None
            return None
        sid = id(series)
        if self._mpr2d_volume is not None and self._mpr2d_volume_series_id == sid:
            return self._mpr2d_volume
        prepared = self._prepared_volume_for_series(series)
        if prepared is not None:
            if self._mpr2d_volume_task is not None:
                self._cancel_mpr2d_preparation()
            self._adopt_mpr2d_prepared_volume(prepared, sid)
            return self._mpr2d_volume
        handle = self._mpr2d_volume_task
        if handle is not None and handle.is_running():
            if getattr(self, '_mpr2d_requested_series_id', None) == sid:
                return None
            self._cancel_mpr2d_preparation()
        self._start_mpr2d_preparation(series)
        return None

    def _start_mpr2d_preparation(self, series: SeriesNode) -> None:
        sid = id(series)
        if self._closing:
            return
        from .qt_tasks import run_background_task

        self._mpr2d_generation += 1
        generation = self._mpr2d_generation
        self._mpr2d_requested_series_id = sid
        images = list(series.images)

        def work(progress=None):
            return prepare_series_volume(
                images,
                progress=progress,
                decode_missing=True,
                min_slices=2,
            )

        def is_current() -> bool:
            return (
                not self._closing
                and generation == self._mpr2d_generation
                and self._current_series is series
            )

        def ready(prepared):
            if not is_current():
                return
            self._mpr2d_volume_task = None
            self._adopt_mpr2d_prepared_volume(prepared, sid)
            self._remember_prepared_volume(prepared, series)
            if prepared.decode_errors:
                self._mpr2d_info.setText(
                    f"MPR ready; {len(prepared.decode_errors)} slice(s) could not be decoded."
                )
            self._refresh_mpr2d_views()

        def failed(message):
            if not is_current():
                return
            self._mpr2d_volume_task = None
            self._mpr2d_info.setText(f"MPR unavailable: {message}")

        def cancelled():
            if not is_current():
                return
            self._mpr2d_volume_task = None
            self._mpr2d_info.setText("MPR preparation cancelled.")

        self._mpr2d_info.setText("Preparing inline MPR volume in the background...")
        self._mpr2d_volume_task = run_background_task(
            self,
            title="Prepare Inline MPR",
            label="Decoding slices and preparing coronal/sagittal views...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=len(images),
            cancellable=True,
            modal=False,
        )

    def _cancel_mpr2d_preparation(self) -> None:
        self._mpr2d_generation += 1
        handle = self._mpr2d_volume_task
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass
        self._mpr2d_volume_task = None
        self._mpr2d_requested_series_id = None
        self._cancel_mpr2d_refresh()

    def _cancel_mpr2d_refresh(self) -> None:
        self._mpr2d_refresh_generation += 1
        self._mpr2d_pending_request = None
        try:
            self._mpr2d_refresh_timer.stop()
        except Exception:
            pass
        handle = self._mpr2d_refresh_task
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass

    @staticmethod
    def _mpr2d_make_qimage(arr2d, spacing_y=1.0, spacing_x=1.0, target_h=260, wc=None, ww=None):
        """Normalize and scale one MPR plane using worker-safe QImage APIs."""
        import numpy as np
        from PySide6.QtGui import QImage

        array = np.asarray(arr2d)
        if wc is None or ww is None or float(ww) <= 0:
            amin, amax = float(np.min(array)), float(np.max(array))
            ww = max(1.0, amax - amin)
            wc = amin + ww / 2.0
        lo = float(wc) - float(ww) / 2.0
        hi = float(wc) + float(ww) / 2.0
        if hi <= lo:
            hi = lo + 1.0
        pixels = np.clip((array - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        height, width = pixels.shape
        image = QImage(
            pixels.data, width, height, width, QImage.Format.Format_Grayscale8
        ).copy()
        sx = max(0.1, float(spacing_x))
        sy = max(0.1, float(spacing_y))
        display_h = max(60, int(target_h))
        display_w = max(60, int(round(display_h * (width * sx) / max(1e-6, height * sy))))
        if display_w > 700:
            scale = 700 / display_w
            display_w = 700
            display_h = max(60, int(display_h * scale))
        return image.scaled(
            display_w,
            display_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _mpr2d_make_qpixmap(self, arr2d, spacing_y=1.0, spacing_x=1.0, target_h=260):
        """Compatibility helper for callers that need a GUI-thread QPixmap."""
        from PySide6.QtGui import QPixmap

        wc = ww = None
        try:
            if self.viewport.image is not None:
                wc = float(self.viewport._state.window_center)
                ww = float(self.viewport._state.window_width)
        except Exception:
            wc = ww = None
        image = self._mpr2d_make_qimage(
            arr2d, spacing_y, spacing_x, target_h, wc=wc, ww=ww
        )
        return QPixmap.fromImage(image)

    def _refresh_mpr2d_views(self):
        """Queue a coalesced inline-MPR render; projections never run on Qt's GUI thread."""
        try:
            if not hasattr(self, "_mpr2d_panel"):
                return
            show_cor = self.chk_mpr2d_coronal.isChecked()
            show_sag = self.chk_mpr2d_sagittal.isChecked()
            show_ax = self.chk_mpr2d_axial.isChecked()
            if not (show_cor or show_sag or show_ax):
                self._cancel_mpr2d_refresh()
                return

            series = self._current_series
            if series is None or len(series.images) < 2:
                self._cancel_mpr2d_refresh()
                self._mpr2d_info.setText("Load a multi-slice series")
                for label in (
                    self._mpr2d_coronal_img,
                    self._mpr2d_sagittal_img,
                    self._mpr2d_axial_img,
                ):
                    label.clear()
                    label.setText("No multi-slice series")
                return

            volume = self._ensure_mpr2d_volume()
            if volume is None:
                handle = getattr(self, "_mpr2d_volume_task", None)
                if handle is None or not handle.is_running():
                    self._mpr2d_info.setText("Preparing inline MPR volume...")
                return

            z_count, rows, cols = volume.shape
            zi = max(0, min(z_count - 1, int(self._current_index)))
            yi = max(0, min(rows - 1, int(getattr(self, "_mpr2d_y", rows // 2))))
            xi = max(0, min(cols - 1, int(getattr(self, "_mpr2d_x", cols // 2))))
            wc = ww = None
            try:
                if self.viewport.image is not None:
                    wc = float(self.viewport._state.window_center)
                    ww = float(self.viewport._state.window_width)
            except Exception:
                wc = ww = None

            self._mpr2d_refresh_generation += 1
            self._mpr2d_pending_request = {
                "generation": self._mpr2d_refresh_generation,
                "series": series,
                "volume": volume,
                "indices": (zi, yi, xi),
                "shape": (z_count, rows, cols),
                "visible": (show_cor, show_sag, show_ax),
                "spacing": (
                    float(getattr(self, "_mpr2d_spacing_row", 1.0)),
                    float(getattr(self, "_mpr2d_spacing_col", 1.0)),
                    float(getattr(self, "_mpr2d_slice_spacing", 1.0)),
                ),
                "window": (wc, ww),
            }
            self._mpr2d_refresh_timer.start()
        except Exception as exc:
            try:
                self._mpr2d_info.setText(f"MPR error: {exc}")
            except Exception:
                pass

    def _start_pending_mpr2d_refresh(self) -> None:
        request = self._mpr2d_pending_request
        if request is None or self._closing:
            return
        if self._mpr2d_refresh_task is not None:
            try:
                self._mpr2d_refresh_task.cancel()
            except Exception:
                pass
            return

        self._mpr2d_pending_request = None
        generation = request["generation"]
        series = request["series"]
        volume = request["volume"]
        zi, yi, xi = request["indices"]
        z_count, rows, cols = request["shape"]
        show_cor, show_sag, show_ax = request["visible"]
        spacing_row, spacing_col, slice_spacing = request["spacing"]
        wc, ww = request["window"]
        make_qimage = self._mpr2d_make_qimage
        handle_ref = {}

        def clear_handle() -> None:
            handle = handle_ref.get("handle")
            if self._mpr2d_refresh_task is handle:
                self._mpr2d_refresh_task = None

        def is_current() -> bool:
            return (
                not self._closing
                and generation == self._mpr2d_refresh_generation
                and self._current_series is series
            )

        def work(progress=None):
            total = int(show_cor) + int(show_sag) + int(show_ax)
            completed = 0
            images = {}

            def prepare(key, plane, spacing_y, spacing_x, text):
                nonlocal completed
                if progress:
                    progress(completed, total, text)
                images[key] = make_qimage(
                    plane,
                    spacing_y=spacing_y,
                    spacing_x=spacing_x,
                    target_h=260,
                    wc=wc,
                    ww=ww,
                )
                completed += 1
                if progress:
                    progress(completed, total, text)

            if show_cor:
                prepare("coronal", volume[:, yi, :], slice_spacing, spacing_col,
                        "Rendering coronal MPR...")
            if show_sag:
                prepare("sagittal", volume[:, :, xi], slice_spacing, spacing_row,
                        "Rendering sagittal MPR...")
            if show_ax:
                prepare("axial", volume[zi, :, :], spacing_row, spacing_col,
                        "Rendering axial MPR...")
            return images

        def ready(images) -> None:
            clear_handle()
            if is_current():
                try:
                    from PySide6.QtGui import QPixmap

                    labels = {
                        "coronal": (self._mpr2d_coronal_img, self._mpr2d_coronal_title,
                                    f"Coronal (Y={yi + 1}/{rows})"),
                        "sagittal": (self._mpr2d_sagittal_img, self._mpr2d_sagittal_title,
                                     f"Sagittal (X={xi + 1}/{cols})"),
                        "axial": (self._mpr2d_axial_img, self._mpr2d_axial_title,
                                  f"Axial (Z={zi + 1}/{z_count})"),
                    }
                    for key, image in images.items():
                        image_label, title_label, title = labels[key]
                        image_label.setPixmap(QPixmap.fromImage(image))
                        title_label.setText(title)
                    self._mpr2d_info.setText(
                        f"Vol {z_count}x{rows}x{cols} | slice {zi + 1}/{z_count}"
                    )
                except Exception as exc:
                    self._mpr2d_info.setText(f"MPR display update failed: {exc}")
            if self._mpr2d_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr2d_refresh)

        def failed(message: str) -> None:
            clear_handle()
            if is_current():
                self._mpr2d_info.setText(f"MPR error: {message}")
            if self._mpr2d_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr2d_refresh)

        def cancelled() -> None:
            clear_handle()
            if self._mpr2d_pending_request is not None:
                QTimer.singleShot(0, self._start_pending_mpr2d_refresh)

        self._mpr2d_refresh_task = run_background_task(
            self,
            title="Refresh Inline MPR",
            label="Rendering orthogonal MPR planes...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=int(show_cor) + int(show_sag) + int(show_ax),
            cancellable=True,
            modal=False,
            minimum_duration_ms=900,
        )
        handle_ref["handle"] = self._mpr2d_refresh_task

    # ------------------------------------------------------------------ Recent files / close
    def _rebuild_recent_menu(self) -> None:
        menu = getattr(self, "recent_menu", None)
        if menu is None:
            return
        menu.clear()
        store = getattr(self, "_recent_store", None)
        items = []
        if store is not None:
            try:
                items = store.get_recent(limit=15, existing_only=False)
            except Exception:
                items = []
        if not items:
            empty = menu.addAction("No recent files")
            empty.setEnabled(False)
        else:
            for item in items:
                label = f"{item.display_name}  [{item.item_type}]"
                act = menu.addAction(label)
                act.setToolTip(item.path)
                act.setStatusTip(item.path)
                act.setData({"path": item.path, "item_type": item.item_type})
                act.triggered.connect(lambda checked=False, p=item.path, t=item.item_type: self.open_recent_item(p, t))
        menu.addSeparator()
        menu.addAction(self.act_clear_recent)

    def _remember_recent(self, path: str | Path, item_type: str) -> None:
        store = getattr(self, "_recent_store", None)
        if store is None:
            return
        try:
            store.add_recent(path, item_type)
        except Exception:
            return
        self._rebuild_recent_menu()

    def _cancel_path_discovery(self) -> None:
        self._path_discovery_generation += 1
        handle = self._path_discovery_task
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass
        self._path_discovery_task = None

    def _discover_paths_async(
        self,
        roots: list[tuple[Path, str]],
        *,
        direct_paths: list[Path] | None = None,
    ) -> None:
        """Scan folders/archives off-thread, then asynchronously load results."""
        roots = [(Path(path), str(kind)) for path, kind in roots]
        direct_paths = [Path(path) for path in (direct_paths or [])]
        if not roots and not direct_paths:
            return
        self._cancel_path_discovery()
        generation = self._path_discovery_generation
        from .qt_tasks import run_background_task

        def work(progress=None):
            found = list(direct_paths)
            for index, (root, _kind) in enumerate(roots, start=1):
                if progress:
                    progress(index - 1, max(1, len(roots)), f"Scanning {root.name or root}...")
                found.extend(
                    collect_dicom_files(
                        root,
                        progress=(
                            (lambda value, maximum, text: progress(0, 0, text))
                            if progress else None
                        ),
                    )
                )
                if progress:
                    progress(index, max(1, len(roots)), f"Scanned {root.name or root}")
            return found

        def is_current() -> bool:
            return not self._closing and generation == self._path_discovery_generation

        def ready(paths):
            if not is_current():
                return
            self._path_discovery_task = None
            unique = list(dict.fromkeys(Path(path) for path in paths))
            if not unique:
                label = roots[0][0] if roots else "the selected items"
                notifications.information(
                    self,
                    "No DICOM files found",
                    f"No readable DICOM files were found in:\n{label}",
                )
                return
            for root, kind in roots:
                self._remember_recent(root, kind)
            self.load_paths(unique)

        def failed(message):
            if not is_current():
                return
            self._path_discovery_task = None
            self.status_left.setText(f"DICOM scan failed: {message}")
            notifications.warning(self, "DICOM scan failed", str(message))

        def cancelled():
            if not is_current():
                return
            self._path_discovery_task = None
            self.status_left.setText("DICOM scan cancelled.")

        self.status_left.setText("Scanning for DICOM files...")
        self._path_discovery_task = run_background_task(
            self,
            title="Find DICOM Files",
            label="Scanning folders and archives for DICOM files...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(roots)),
            cancellable=True,
            modal=False,
        )

    def open_recent_item(self, path: str, item_type: str) -> None:
        p = Path(path)
        if not p.exists():
            notifications.information(self, "Not found", f"This recent item no longer exists:\n{path}")
            store = getattr(self, "_recent_store", None)
            if store is not None:
                try:
                    store.remove(path)
                except Exception:
                    pass
            self._rebuild_recent_menu()
            return
        if str(item_type).lower() == "folder" or p.is_dir():
            self._discover_paths_async([(p, "folder")])
            return
        name = p.name.lower()
        if name.endswith(".zip") or name == "dicomdir":
            self._discover_paths_async([(p, "file")])
            return
        self._remember_recent(p, "file")
        self.load_paths([p])

    def clear_recent_files(self) -> None:
        store = getattr(self, "_recent_store", None)
        if store is None:
            return
        try:
            store.clear()
        except Exception:
            pass
        self._rebuild_recent_menu()
        self.status_left.setText("Recent files cleared.")

    def close_current_study(self) -> None:
        """Close currently loaded DICOM files/series and reset viewer state."""
        # Stop cine
        try:
            if getattr(self, "_cine_playing", False):
                self._stop_cine()
        except Exception:
            pass

        # Cancel in-flight workers without waiting on the GUI thread. Their
        # generation tokens make any late results harmless.
        self._cancel_path_discovery()
        self._load_generation += 1
        load_task = getattr(self, '_load_task', None)
        if load_task is not None:
            try:
                load_task.cancel()
            except Exception:
                pass
        self._load_task = None
        self._loader_thread = None
        self._loader_worker = None
        self._display_generation += 1
        self._display_decode_request = None
        display_task = getattr(self, '_display_decode_task', None)
        if display_task is not None:
            try:
                display_task.cancel()
            except Exception:
                pass
        self._cancel_mpr2d_preparation()
        self._pending_load_count = 0
        self._pending_errors = []
        self._last_loaded_image = None

        # Clear manager / current selection
        try:
            self.manager = SeriesManager()
            if hasattr(self, "study_browser") and self.study_browser is not None:
                self.study_browser.set_manager(self.manager)
                try:
                    self.study_browser.refresh()
                except Exception:
                    pass
        except Exception:
            pass
        self._current_series = None
        self._prepared_volume_cache = None
        self._current_index = 0
        self._segmentation_mask = None
        self._segmentation_mask_series_id = None
        try:
            self._invalidate_mpr_tab()
        except Exception:
            pass
        standalone_seg = getattr(self, '_segmentation_window', None)
        if standalone_seg is not None:
            try:
                standalone_seg.shutdown_background()
                standalone_seg.close()
            except Exception:
                pass
            self._segmentation_window = None
            self._segmentation_window_series_id = None
        try:
            self._pixel_cache.clear()
        except Exception:
            self._pixel_cache = OrderedDict()

        # Reset viewport/UI
        try:
            self.viewport.clear_image()
        except Exception:
            pass
        try:
            self.metadata_panel.clear()
        except Exception:
            pass
        try:
            self.slice_slider.blockSignals(True)
            self.slice_slider.setEnabled(False)
            self.slice_slider.setRange(0, 0)
            self.slice_slider.setValue(0)
            self.slice_slider.blockSignals(False)
            self.slice_count_label.setText("/ 0")
            self.slice_spin.setRange(0, 0)
            self.slice_spin.setEnabled(False)
        except Exception:
            pass
        try:
            self.slice_count_label.setText("/ 0")
            self.status_slice.setText("Slice: 0 / 0")
        except Exception:
            pass
        try:
            self.status_left.setText("Closed current study. Ready to open files.")
            self.status_pixel.setText("X: -  Y: -  Value: -")
            self.status_zoom.setText("Zoom: 100%")
        except Exception:
            pass
        try:
            self._mpr2d_volume = None
            self._mpr2d_volume_series_id = None
            self._mpr2d_ref_imgs = []
        except Exception:
            pass
        # Keep recent store intact (user asked for recent files feature).

    # ------------------------------------------------------------------ File actions
    def open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Medical Image Volume / DICOM",
            str(Path.home()),
            "Medical volumes (*.nrrd *.nhdr);;DICOM Files (*.dcm *.dicom DICOMDIR *.zip);;ZIP Archives (*.zip);;All Files (*)",
        )
        if not path:
            return
        selected = Path(path)
        name = selected.name.lower()
        if name.endswith((".nrrd", ".nhdr")) or is_nrrd_file(selected):
            self._open_nrrd_volume(selected)
            return
        if name.endswith(".zip") or name == "dicomdir":
            self._discover_paths_async([(selected, "file")])
        else:
            self._remember_recent(selected, "file")
            self.load_paths([selected])

    def _open_nrrd_volume(self, path: Path) -> None:
        """Open a 3-D NRRD in the standard slice viewer and linked MPR panes."""
        try:
            series = load_nrrd_series(path)
            self._show_series(series, index=0, reset_view=True)
            self._remember_recent(path, "file")
            self.status_left.setText(
                f"Loaded NRRD volume: {path.name}  |  {len(series.images)} slices  |  "
                f"{series.images[0].cols} × {series.images[0].rows}"
            )
            self.setWindowTitle(f"MedView — {path.name} (NRRD)")
        except Exception as exc:
            logging.getLogger("medview.loading").exception("Could not load NRRD volume %s", path)
            notifications.warning(self, "Could not load NRRD volume", f"{path.name}\\n\\n{exc}")
            self.status_left.setText(f"NRRD load failed: {exc}")

    def open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Open Folder Containing DICOM Files", str(Path.home())
        )
        if folder:
            self._discover_paths_async([(Path(folder), "folder")])

    def open_sample(self) -> None:
        sample = Path(__file__).resolve().parent.parent / "sample_data" / "CT-MONO2-16-brain.dcm"
        if not sample.exists():
            notifications.warning(self, "Sample not found", f"Sample file not found:\n{sample}")
            return
        self.load_paths([sample])

    def export_png(self) -> None:
        if not self.viewport.image:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        default_name = (self.viewport.image.path.stem or "dicom_view") + "_view.png"
        path, _ = QFileDialog.getSaveFileName(self, "Export View as PNG", str(Path.home() / default_name), "PNG Image (*.png)")
        if not path:
            return
        try:
            self.viewport.export_png(path, include_overlays=True)
            self.status_left.setText(f"Exported view to: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def export_image_only(self) -> None:
        if not self.viewport.image:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        default_name = (self.viewport.image.path.stem or "dicom_image") + ".png"
        path, _ = QFileDialog.getSaveFileName(self, "Export Image as PNG", str(Path.home() / default_name), "PNG Image (*.png)")
        if not path:
            return
        try:
            self.viewport.export_png(path, include_overlays=False)
            self.status_left.setText(f"Exported image to: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def export_jpeg(self) -> None:
        if not self.viewport.image:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        default_name = (self.viewport.image.path.stem or "dicom_view") + ".jpg"
        path, _ = QFileDialog.getSaveFileName(self, "Export View as JPEG", str(Path.home() / default_name), "JPEG Image (*.jpg *.jpeg)")
        if not path:
            return
        try:
            pixmap = self.viewport.viewport().grab()
            if not pixmap.save(path, "JPEG", 95):
                raise RuntimeError("Failed to save JPEG.")
            self.status_left.setText(f"Exported JPEG to: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def export_dicom_copy(self) -> None:
        img = self.viewport.image
        if not img:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        default_name = (img.path.stem or "dicom_copy") + "_copy.dcm"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DICOM Copy", str(Path.home() / default_name), "DICOM (*.dcm)"
        )
        if not path:
            return
        source = Path(img.path)
        destination = Path(path)

        def work(progress=None):
            import os
            import pydicom as _pydicom
            temporary = destination.with_name(destination.name + ".tmp")
            try:
                if progress:
                    progress(0, 3, "Reading the complete DICOM file...")
                dataset = _pydicom.dcmread(str(source), force=True)
                if progress:
                    progress(1, 3, "Writing DICOM copy...")
                dataset.save_as(str(temporary), write_like_original=False)
                if progress:
                    progress(2, 3, "Finalizing DICOM copy...")
                os.replace(temporary, destination)
                return {"path": str(destination)}
            except BaseException:
                try:
                    temporary.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        def done(result):
            self.status_left.setText(f"Saved DICOM copy to: {result['path']}")
            notifications.information(self, "DICOM copy saved", f"Saved DICOM copy to:\n{result['path']}")

        run_background_task(
            self,
            title="Export DICOM Copy",
            label="Reading and writing DICOM data...",
            fn=work,
            on_done=done,
            on_error=lambda message: notifications.warning(self, "Export failed", message),
            on_cancel=lambda: self.status_left.setText("DICOM copy export cancelled."),
            maximum=3,
            cancellable=True,
            modal=False,
        )

    def anonymize_current(self) -> None:
        img = self.viewport.image
        if not img:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        default_name = (img.path.stem or "dicom") + "_anon.dcm"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Anonymize & Export DICOM",
            str(Path.home() / default_name),
            "DICOM (*.dcm)",
        )
        if not path:
            return
        source = Path(img.path)
        destination = Path(path)

        def work(progress=None):
            import os
            from .anonymize import anonymize_file
            temporary = destination.with_name(destination.name + ".tmp")
            try:
                if progress:
                    progress(0, 2, "Anonymizing DICOM metadata...")
                anonymize_file(source, temporary)
                if progress:
                    progress(1, 2, "Finalizing anonymized DICOM...")
                os.replace(temporary, destination)
                return {"path": str(destination)}
            except BaseException:
                try:
                    temporary.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        def done(result):
            self.status_left.setText(f"Anonymized DICOM saved to: {result['path']}")
            notifications.information(
                self, "Anonymized", f"Anonymized DICOM saved to:\n{result['path']}"
            )

        run_background_task(
            self,
            title="Anonymize DICOM",
            label="Anonymizing and writing DICOM data...",
            fn=work,
            on_done=done,
            on_error=lambda message: notifications.warning(self, "Anonymization failed", message),
            on_cancel=lambda: self.status_left.setText("Anonymization cancelled."),
            maximum=2,
            cancellable=True,
            modal=False,
        )

    # ------------------------------------------------------------------ Loading
    def load_paths(self, paths: list[Path]) -> None:
        """Load DICOM metadata asynchronously, including single-file requests."""
        normalized = [Path(path) for path in paths]
        if not normalized:
            return
        logging.getLogger("medview.loading").info(
            "DICOM load requested: %d selected item(s)", len(normalized)
        )
        self._start_async_load(normalized)

    def _load_paths_sync(self, paths: list[Path]) -> None:
        before_dupes = self.manager.duplicates_skipped
        loaded, errors = self.manager.load_paths(paths, defer_pixels=True)
        dupes = self.manager.duplicates_skipped - before_dupes
        logging.getLogger("medview.loading").info("DICOM load finished: %d loaded, %d failed, %d duplicates", len(loaded), len(errors), dupes)
        self.study_browser.refresh()
        if loaded:
            last = loaded[-1]
            series = self._find_series_for_image(last)
            if series is not None:
                self._show_series(series, index=series.images.index(last) if last in series.images else 0)
            else:
                self._on_image_selected(last)
            n_files = len({str(im.path) for im in loaded})
            if len(loaded) > n_files:
                msg = f"Loaded {len(loaded)} images (frames) from {n_files} DICOM file(s)."
            else:
                msg = f"Loaded {len(loaded)} DICOM file(s)."
            if dupes:
                msg += f"  ({dupes} duplicate(s) skipped.)"
            if errors:
                msg += f"  ({len(errors)} file(s) could not be read.)"
            self.status_left.setText(msg)
            self._select_series_in_tree(self._current_series)
        else:
            msg = "No DICOM files could be loaded."
            if dupes:
                msg += f" ({dupes} duplicate(s) skipped.)"
            self.status_left.setText(msg)
            if errors:
                detail = "\n".join(f"- {p.name}: {err}" for p, err in errors[:8])
                if len(errors) > 8:
                    detail += f"\n... and {len(errors) - 8} more"
                notifications.warning(self, "Could not load DICOM files", detail)

    def _start_async_load(self, paths: list[Path]) -> None:
        """Read DICOM metadata off-thread and commit it in bounded GUI batches."""
        from .qt_tasks import run_background_task

        paths = [Path(path) for path in paths]
        if not paths or self._closing:
            return
        self._cancel_path_discovery()
        previous = self._load_task
        if previous is not None:
            try:
                previous.cancel()
            except Exception:
                pass

        self._load_generation += 1
        generation = self._load_generation
        self._pending_load_count = 0
        self._pending_load_paths = set()
        self._pending_errors = []
        self._last_loaded_image = None
        self._pending_dupes_before = self.manager.duplicates_skipped
        self.status_left.setText(f"Loading 0 / {len(paths)} files...")

        def work(progress=None):
            images: list[DicomImage] = []
            errors: list[tuple[Path, str]] = []
            total = len(paths)
            for index, path in enumerate(paths, start=1):
                if progress:
                    progress(index - 1, total, f"Reading DICOM metadata {index}/{total}: {path.name}")
                try:
                    images.extend(load_dicom_frames(path, defer_pixels=True))
                except Exception as exc:
                    errors.append((path, str(exc)))
                if progress:
                    progress(index, total, f"Read {index}/{total}: {path.name}")
            return images, errors

        def is_current() -> bool:
            return not self._closing and generation == self._load_generation

        def ready(result):
            if not is_current():
                return
            self._load_task = None
            images, errors = result
            self._pending_errors = list(errors)
            self._commit_loaded_images(images, errors, generation)

        def failed(message):
            if not is_current():
                return
            self._load_task = None
            self._loader_thread = None
            self._loader_worker = None
            self.status_left.setText(f"DICOM loading failed: {message}")
            notifications.warning(self, "Could not load DICOM files", str(message))

        def cancelled():
            if not is_current():
                return
            self._load_task = None
            self._loader_thread = None
            self._loader_worker = None
            self.status_left.setText("DICOM loading cancelled. The current study was left unchanged.")

        handle = run_background_task(
            self,
            title="Load DICOM Files",
            label="Reading DICOM metadata...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=len(paths),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        self._load_task = handle
        self._loader_thread = handle.thread  # retained for compatibility/status tests
        self._loader_worker = handle.worker

    def _commit_loaded_images(
        self,
        images: list[DicomImage],
        errors: list[tuple[Path, str]],
        generation: int,
    ) -> None:
        """Index worker results on the GUI thread without a long event-loop stall."""
        batch_size = 200

        def commit_batch(offset: int = 0) -> None:
            if self._closing or generation != self._load_generation:
                return
            end = min(len(images), offset + batch_size)
            for image in images[offset:end]:
                if self.manager.add_image(image):
                    self._pending_load_count += 1
                    self._pending_load_paths.add(str(image.path))
                    self._last_loaded_image = image
            if end < len(images):
                self.status_left.setText(f"Indexing loaded images {end} / {len(images)}...")
                QTimer.singleShot(0, lambda next_offset=end: commit_batch(next_offset))
                return

            self.manager.sort_all()
            self.study_browser.refresh()
            count = self._pending_load_count
            dupes = self.manager.duplicates_skipped - getattr(
                self, "_pending_dupes_before", self.manager.duplicates_skipped
            )
            logging.getLogger("medview.loading").info(
                "DICOM load finished: %d loaded, %d failed, %d duplicates",
                count, len(errors), dupes,
            )
            if count > 0 and self._last_loaded_image is not None:
                last = self._last_loaded_image
                series = self._find_series_for_image(last)
                if series is not None:
                    self._show_series(
                        series,
                        index=series.images.index(last) if last in series.images else 0,
                    )
                    self._select_series_in_tree(series)
                else:
                    self._on_image_selected(last)
                n_files = len(self._pending_load_paths)
                if count > n_files:
                    msg = f"Loaded {count} images (frames) from {n_files} DICOM file(s)."
                else:
                    msg = f"Loaded {count} DICOM file(s)."
                if dupes:
                    msg += f"  ({dupes} duplicate(s) skipped.)"
                if errors:
                    msg += f"  ({len(errors)} file(s) could not be read.)"
                self.status_left.setText(msg)
            else:
                msg = "No DICOM files could be loaded."
                if dupes:
                    msg += f" ({dupes} duplicate(s) skipped.)"
                self.status_left.setText(msg)
                if errors:
                    detail = "\n".join(
                        f"- {Path(path).name}: {error}" for path, error in errors[:8]
                    )
                    if len(errors) > 8:
                        detail += f"\n... and {len(errors) - 8} more"
                    notifications.warning(self, "Could not load DICOM files", detail)
            self._loader_thread = None
            self._loader_worker = None
            self._load_task = None

        commit_batch()

    def _on_load_progress(self, index: int, total: int, filename: str) -> None:
        sender = self.sender()
        if sender is not None and getattr(sender, '_generation', None) != self._load_generation:
            return
        self.status_left.setText(f"Loading {index} / {total}: {filename}")

    def _on_file_loaded(self, image_obj: object) -> None:
        sender = self.sender()
        if sender is not None and getattr(sender, '_generation', None) != self._load_generation:
            return
        image = image_obj  # DicomImage
        assert isinstance(image, DicomImage)
        self.manager.add_image(image)
        self._pending_load_count += 1
        self._pending_load_paths.add(str(image.path))
        self._last_loaded_image = image
        # Update tree periodically (every 10 images) to feel responsive
        if self._pending_load_count % 10 == 0:
            self.manager.sort_all()
            self.study_browser.refresh()

    def _on_load_error(self, path: str, error: str) -> None:
        sender = self.sender()
        if sender is not None and getattr(sender, '_generation', None) != self._load_generation:
            return
        self._pending_errors.append((path, error))

    def _on_load_finished(self) -> None:
        sender = self.sender()
        if sender is not None and getattr(sender, '_generation', None) != self._load_generation:
            return
        self.manager.sort_all()
        self.study_browser.refresh()

        count = self._pending_load_count
        errors = self._pending_errors
        dupes = self.manager.duplicates_skipped - getattr(self, "_pending_dupes_before", self.manager.duplicates_skipped)
        logging.getLogger("medview.loading").info("DICOM load finished: %d loaded, %d failed, %d duplicates", count, len(errors), dupes)
        if count > 0 and self._last_loaded_image is not None:
            last = self._last_loaded_image
            series = self._find_series_for_image(last)
            if series is not None:
                self._show_series(series, index=series.images.index(last) if last in series.images else 0)
                self._select_series_in_tree(series)
            else:
                self._on_image_selected(last)
            n_files = len(getattr(self, '_pending_load_paths', ()) or ())
            if n_files and count > n_files:
                msg = f"Loaded {count} images (frames) from {n_files} DICOM file(s)."
            else:
                msg = f"Loaded {count} DICOM file(s)."
            if dupes:
                msg += f"  ({dupes} duplicate(s) skipped.)"
            if errors:
                msg += f"  ({len(errors)} file(s) could not be read.)"
            self.status_left.setText(msg)
        else:
            msg = "No DICOM files could be loaded."
            if dupes:
                msg += f" ({dupes} duplicate(s) skipped.)"
            self.status_left.setText(msg)
            if errors:
                detail = "\n".join(f"- {Path(p).name}: {err}" for p, err in errors[:8])
                if len(errors) > 8:
                    detail += f"\n... and {len(errors) - 8} more"
                notifications.warning(self, "Could not load DICOM files", detail)

        self._loader_worker = None
        self._loader_thread = None

    def _find_series_for_image(self, image: DicomImage) -> Optional[SeriesNode]:
        for patient in self.manager.patients.values():
            for study in patient.studies.values():
                for series in study.series.values():
                    if image in series.images:
                        return series
        return None

    def _select_series_in_tree(self, series: Optional[SeriesNode]) -> None:
        if series is None:
            return
        tree = self.study_browser.tree
        root = tree.invisibleRootItem()
        for i in range(root.childCount()):
            p = root.child(i)
            for j in range(p.childCount()):
                s = p.child(j)
                for k in range(s.childCount()):
                    item = s.child(k)
                    sid = item.data(0, Qt.ItemDataRole.UserRole)
                    if sid is not None and int(sid) == id(series):
                        tree.setCurrentItem(item)
                        return

    # ------------------------------------------------------------------ Series / image display
    def _on_series_selected(self, series: SeriesNode) -> None:
        self._show_series(series, index=0, reset_view=True)

    def _on_image_selected(self, image: DicomImage) -> None:
        series = self._find_series_for_image(image)
        if series is not None:
            idx = series.images.index(image) if image in series.images else 0
            self._show_series(series, index=idx, reset_view=True)
        else:
            self._current_series = None
            self._prepared_volume_cache = None
            self._current_index = 0
            self._display_image(image, reset_view=True)
            self._update_slice_controls(1, 0)

    def _show_series(self, series: SeriesNode, index: int = 0, reset_view: bool = True) -> None:
        if not series.images:
            return
        # An explicit show resets the index/view, which would visually jump
        # mid-playback: stop cine (the user can resume with Space).
        if self._cine_playing:
            self._stop_cine()
        series_changed = series is not self._current_series
        self._current_series = series
        if series_changed:
            self._prepared_volume_cache = None
            self._cancel_mpr2d_preparation()
            self._mpr2d_volume = None
            self._mpr2d_volume_series_id = None
            self._mpr2d_ref_imgs = []
            if self._segmentation_mask_series_id != id(series):
                self._segmentation_mask = None
                self._segmentation_mask_series_id = None
        index = max(0, min(index, len(series.images) - 1))
        self._current_index = index
        self._update_slice_controls(len(series.images), index)
        self._display_image(series.images[index], reset_view=(reset_view or series_changed))

        # Wheel behavior: scroll slices when multi-slice, zoom when single.
        self.viewport.set_wheel_scrolls_slices(len(series.images) > 1)

        # Invalidate embedded MPR for new series and refresh any inline planes.
        if series_changed:
            self._invalidate_mpr_tab()
        self._refresh_mpr2d_views()

    def _ensure_pixels(self, image: DicomImage) -> DicomImage:
        """Ensure pixel data is loaded, using an LRU cache to bound memory."""
        # Multi-frame files share one path across frames, so include the frame.
        frame = int(getattr(image, "frame_index", 0) or 0)
        key = f"{image.path}#{frame}" if frame else str(image.path)
        if image.pixels_loaded and image.modality_pixels is not None:
            self._pixel_cache.pop(key, None)
            self._pixel_cache[key] = image
            self._evict_pixel_cache()
            return image
        if key in self._pixel_cache:
            cached = self._pixel_cache.pop(key)
            # Reuse cached decoded pixels if still present
            if cached.pixels_loaded and cached.modality_pixels is not None:
                image.modality_pixels = cached.modality_pixels
                image.min_value = cached.min_value
                image.max_value = cached.max_value
                image.window_center = cached.window_center
                image.window_width = cached.window_width
                image.rows = cached.rows
                image.cols = cached.cols
                image.photometric = cached.photometric
                image.slope = cached.slope
                image.intercept = cached.intercept
                image.pixels_loaded = True
                self._pixel_cache[key] = image
                self._evict_pixel_cache()
                return image

        ensure_pixels_loaded(image)
        self._pixel_cache[key] = image
        self._evict_pixel_cache()
        return image

    def _evict_pixel_cache(self) -> None:
        while len(self._pixel_cache) > self._pixel_cache_max:
            _, old_img = self._pixel_cache.popitem(last=False)
            # Release heavy pixel buffer, keep metadata
            old_img.modality_pixels = None
            old_img.pixels_loaded = False

    def _display_failed(self, image: DicomImage, error: Exception, *, playback: bool, quiet: bool, stage: str = "decode") -> None:
        """Report a slice that could not be displayed.

        Never open a modal dialog while cine is playing: the dialog's nested
        event loop keeps the cine timer running, so the slider keeps moving
        while the image never updates and error dialogs stack up - which is
        what made playback appear to freeze. During playback failures are
        logged, shown in the status bar and counted; _cine_step stops playback
        when slices fail repeatedly.
        """
        logging.getLogger("medview.display").warning(
            "Could not display %s (frame %s): %s",
            getattr(image.path, "name", str(image.path)),
            getattr(image, "frame_index", 0),
            error,
        )
        if playback or quiet:
            if playback and not quiet:
                self._cine_decode_failures = int(getattr(self, "_cine_decode_failures", 0)) + 1
            try:
                total = len(self._current_series.images) if self._current_series else 1
                idx = self._current_index if self._current_series else 0
                self.status_left.setText(
                    f"Could not display slice {idx + 1} / {total} - skipping. ({error})"
                )
            except Exception:
                pass
            return
        if stage == "render":
            notifications.warning(self, "Display error", f"Could not display:\n{image.path.name}\n\n{error}")
        else:
            notifications.warning(self, "Pixel load error", f"Could not decode pixel data for:\n{image.path.name}\n\n{error}")

    def _display_image(
        self,
        image: DicomImage,
        reset_view: bool = True,
        cine_fast: bool = False,
        quiet: bool = False,
    ) -> None:
        """Display cached pixels immediately; decode uncached slices off-thread."""
        if self._closing:
            return
        self._display_generation += 1
        generation = self._display_generation
        if image.pixels_loaded and image.modality_pixels is not None:
            self._display_decode_request = None
            handle = self._display_decode_task
            if handle is not None:
                try:
                    handle.cancel()
                except Exception:
                    pass
            try:
                # Even already-decoded frames must pass through the LRU touch;
                # this is metadata/cache bookkeeping, not pixel decoding.
                self._ensure_pixels(image)
            except Exception as exc:
                self._display_failed(
                    image,
                    exc,
                    playback=bool(cine_fast or self._cine_playing),
                    quiet=quiet,
                    stage="decode",
                )
                return
            self._render_loaded_image(
                image, reset_view=reset_view, cine_fast=cine_fast, quiet=quiet,
                generation=generation,
            )
            return

        playback_session = (
            self._cine_session_generation
            if cine_fast or bool(getattr(self, "_cine_playing", False))
            else None
        )
        self._display_decode_request = (
            image, reset_view, cine_fast, quiet, generation, playback_session
        )
        total = len(self._current_series.images) if self._current_series else 1
        index = self._current_index if self._current_series else 0
        self.status_left.setText(f"Decoding slice {index + 1} / {total}: {image.path.name}")
        handle = self._display_decode_task
        if handle is not None:
            try:
                if handle.is_running():
                    handle.cancel()
            except Exception:
                pass
            # Completion callback clears the active handle and starts only the
            # latest queued request, avoiding one thread per slider movement.
            return
        self._start_display_decode()

    def _start_display_decode(self) -> None:
        request = self._display_decode_request
        if request is None or self._closing or self._display_decode_task is not None:
            return
        from .qt_tasks import run_background_task

        image, reset_view, cine_fast, quiet, generation, playback_session = request
        self._display_decode_request = None
        handle_ref = {}

        def clear_handle() -> None:
            handle = handle_ref.get("handle")
            if self._display_decode_task is handle:
                self._display_decode_task = None
                self._display_decode_worker = None

        def is_current() -> bool:
            return not self._closing and generation == self._display_generation

        def work(progress=None):
            if progress:
                progress(0, 0, f"Decoding {image.path.name}...")
            return ensure_pixels_loaded(image)

        def belongs_to_current_cine() -> bool:
            return (
                playback_session is not None
                and bool(getattr(self, "_cine_playing", False))
                and playback_session == self._cine_session_generation
            )

        def ready(decoded_image):
            clear_handle()
            current_request = is_current()
            same_cine = belongs_to_current_cine()
            if current_request or same_cine:
                try:
                    # Decoding has completed on the worker. Cache bookkeeping
                    # can still complete for a stale slice in the same cine
                    # session, but only the latest request may render.
                    self._ensure_pixels(decoded_image)
                except Exception as exc:
                    self._display_failed(
                        image, exc, playback=same_cine,
                        quiet=quiet, stage="decode",
                    )
                else:
                    if current_request:
                        self._render_loaded_image(
                            decoded_image, reset_view=reset_view, cine_fast=cine_fast,
                            quiet=quiet, generation=generation,
                        )
            self._start_display_decode()

        def failed(message):
            clear_handle()
            same_cine = belongs_to_current_cine()
            if is_current() or same_cine:
                self._display_failed(
                    image, RuntimeError(message),
                    playback=same_cine,
                    quiet=quiet, stage="decode",
                )
            self._start_display_decode()

        def cancelled():
            clear_handle()
            if is_current() and self._display_decode_request is None:
                self.status_left.setText(f"Decoding cancelled: {image.path.name}")
            self._start_display_decode()

        handle = run_background_task(
            self,
            title="Decode DICOM Slice",
            label=f"Decoding {image.path.name}...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=0,
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        handle_ref["handle"] = handle
        self._display_decode_task = handle
        self._display_decode_worker = handle.worker

    def _render_loaded_image(
        self,
        image: DicomImage,
        *,
        reset_view: bool,
        cine_fast: bool,
        quiet: bool,
        generation: int,
    ) -> None:
        if self._closing or generation != self._display_generation:
            return
        playback = bool(cine_fast or getattr(self, "_cine_playing", False))
        try:
            self.viewport.set_image(image, reset_view=reset_view)
        except Exception as e:
            self._display_failed(image, e, playback=playback, quiet=quiet, stage="render")
            return

        self._cine_decode_failures = 0

        # During cine playback, skip heavy side-panel updates for speed.
        if not cine_fast:
            self.metadata_panel.set_image(image)
            self.wl_panel.set_range_from_image(image.min_value, image.max_value)
            if reset_view:
                self.wl_panel.set_window_level(image.window_center, image.window_width, emit=False)
            else:
                self.wl_panel.set_window_level(self.viewport._state.window_center, self.viewport._state.window_width, emit=False)

            name = image.patient_name or "Unknown"
            mod = image.modality or ""
            desc = image.series_description or image.study_description or ""
            self.status_left.setText(f"{name}  |  {mod}  |  {desc}  |  {image.path.name}")
            self.setWindowTitle(f"MedView — {image.path.name}")

            # Update body localizer
            try:
                total = len(self._current_series.images) if self._current_series else 1
                idx = self._current_index if self._current_series else 0
                desc_text = " ".join([
                    image.series_description or "",
                    image.study_description or "",
                    str(getattr(image.dataset, "ProtocolName", "") or ""),
                ]).strip()
                body_part = getattr(image, "body_part_examined", "") or str(getattr(image.dataset, "BodyPartExamined", "") or "")
                z_positions = None
                if self._current_series and len(self._current_series.images) > 1:
                    # Cache to avoid rebuilding every slice change.
                    cache_key = id(self._current_series)
                    cached = getattr(self, '_bodyloc_z_cache', None)
                    if cached and cached.get('key') == cache_key:
                        z_positions = cached.get('z')
                    else:
                        z_positions = []
                        for im in self._current_series.images:
                            z = None
                            # Multi-frame images carry a per-frame position in
                            # slice_location; only single-frame files should fall
                            # back to the (shared) dataset ImagePositionPatient.
                            if getattr(im, 'frame_index', 0):
                                z = im.slice_location
                            else:
                                try:
                                    ipp = getattr(im.dataset, 'ImagePositionPatient', None)
                                    if ipp is not None and len(ipp) >= 3:
                                        z = float(ipp[2])
                                except Exception:
                                    z = None
                                if z is None and im.slice_location is not None:
                                    z = float(im.slice_location)
                            if z is None:
                                z = 0.0
                            z_positions.append(float(z))
                        self._bodyloc_z_cache = {'key': cache_key, 'z': z_positions}
                self.body_localizer.set_scan(
                    body_part=body_part,
                    description=desc_text,
                    modality=image.modality or "",
                    slice_index=idx,
                    slice_count=total,
                    z_positions=z_positions,
                )
            except Exception:
                pass
        else:
            # Minimal status update during cine.
            try:
                total = len(self._current_series.images) if self._current_series else 1
                idx = self._current_index if self._current_series else 0
                self.status_slice.setText(f"Slice: {idx + 1} / {total}")
            except Exception:
                pass


    def _update_slice_controls(self, count: int, index: int) -> None:
        self.slice_slider.blockSignals(True)
        self.slice_spin.blockSignals(True)
        try:
            self.slice_slider.setRange(0, max(0, count - 1))
            self.slice_slider.setValue(index)
            self.slice_slider.setEnabled(count > 1)
            self.slice_spin.setRange(1, max(1, count))
            self.slice_spin.setValue(index + 1)
            self.slice_spin.setEnabled(count > 1)
            self.slice_count_label.setText(f"/ {count}")
            self.status_slice.setText(f"Slice: {index + 1} / {count}")
        finally:
            self.slice_slider.blockSignals(False)
            self.slice_spin.blockSignals(False)

    def _on_slice_changed(self, value: int) -> None:
        if not self._current_series:
            return
        index = max(0, min(value, len(self._current_series.images) - 1))
        self._current_index = index
        self.slice_spin.blockSignals(True)
        self.slice_spin.setValue(index + 1)
        self.slice_spin.blockSignals(False)
        self.status_slice.setText(f"Slice: {index + 1} / {len(self._current_series.images)}")
        cine_fast = bool(getattr(self, '_cine_playing', False))
        self._display_image(self._current_series.images[index], reset_view=False, cine_fast=cine_fast)
        self._refresh_mpr2d_views()
        if cine_fast:
            self._cine_prefetch_ahead()

    def _cine_prefetch_ahead(self, count: int = 24) -> None:
        """Ask the background decoder to ready the next ``count`` cine slices."""
        try:
            series = self._current_series
            if series is None:
                return
            n = len(series.images)
            start = int(getattr(self, '_current_index', 0))
            upcoming = [series.images[(start + k) % n] for k in range(1, min(count, n) + 1)]
            self._cine_prefetch.request(upcoming)
        except Exception:
            pass

    def _on_slice_spin_changed(self, value: int) -> None:
        self.slice_slider.setValue(value - 1)

    def next_slice(self) -> None:
        if not self._current_series:
            return
        if self._current_index < len(self._current_series.images) - 1:
            self.slice_slider.setValue(self._current_index + 1)

    def prev_slice(self) -> None:
        if not self._current_series:
            return
        if self._current_index > 0:
            self.slice_slider.setValue(self._current_index - 1)

    def _on_slice_scroll_requested(self, delta: int) -> None:
        if not self._current_series or len(self._current_series.images) <= 1:
            # Single image: interpret as zoom
            if delta < 0:
                self.viewport.zoom_in()
            else:
                self.viewport.zoom_out()
            return
        new_index = self._current_index + delta
        new_index = max(0, min(len(self._current_series.images) - 1, new_index))
        if new_index != self._current_index:
            self.slice_slider.setValue(new_index)

    # ------------------------------------------------------------------ Cine
    def toggle_cine(self) -> None:
        if self._cine_playing:
            self._stop_cine()
        else:
            self._start_cine()

    def _start_cine(self) -> None:
        if not self._current_series or len(self._current_series.images) <= 1:
            self.status_left.setText("Cine requires a multi-slice series.")
            return
        self._cine_session_generation += 1
        self._cine_playing = True
        self._cine_decode_failures = 0
        # Always start playback from the first slice, not from wherever the
        # slider happens to be (after loading a series it sits on the last one).
        self.slice_slider.setValue(0)
        if self._current_index != 0:
            self._on_slice_changed(0)
        self._cine_prefetch_ahead()
        self._cine_timer.start(max(16, int(1000 / max(1, self._cine_fps))))
        self.act_cine_toggle.setText("Pause")
        self.act_cine_toggle.setToolTip("Pause cine loop (Space)")
        try:
            self.act_cine_toggle.setIcon(app_icons.icon_cine_pause())
        except Exception:
            pass
        self.status_left.setText(f"Cine playing ({self._cine_fps} fps). Press Space to pause.")

    def _stop_cine(self) -> None:
        self._cine_session_generation += 1
        self._cine_playing = False
        self._cine_timer.stop()
        try:
            self._cine_prefetch.cancel()
        except Exception:
            pass
        self.act_cine_toggle.setText("Cine")
        self.act_cine_toggle.setToolTip("Play/Pause cine loop (Space)")
        try:
            self.act_cine_toggle.setIcon(app_icons.icon_cine_play())
        except Exception:
            pass
        self.status_left.setText("Cine paused.")
        # Refresh full panels after fast cine playback.  This last display also
        # re-emits windowLevelChanged now that playback has stopped, which
        # propagates the settled window/level to the segmentation workspace
        # (propagation is suppressed while playing).
        try:
            if self._current_series and 0 <= self._current_index < len(self._current_series.images):
                self._display_image(
                    self._current_series.images[self._current_index],
                    reset_view=False,
                    cine_fast=False,
                    quiet=True,
                )
        except Exception:
            pass

    def _cine_step(self) -> None:
        if not self._current_series or len(self._current_series.images) <= 1:
            self._stop_cine()
            return
        if int(getattr(self, "_cine_decode_failures", 0)) >= int(getattr(self, "_cine_max_failures", 3)):
            self._stop_cine()
            self.status_left.setText("Cine stopped: slices could not be displayed.")
            return
        n = len(self._current_series.images)
        next_idx = (self._current_index + 1) % n
        try:
            self.slice_slider.setValue(next_idx)
        except Exception as e:
            logging.getLogger("medview.cine").warning("Cine step failed: %s", e)

    def _on_cine_fps_changed(self, value: int) -> None:
        self._cine_fps = max(1, int(value))
        if self._cine_playing:
            self._cine_timer.start(max(16, int(1000 / self._cine_fps)))

    # ------------------------------------------------------------------ Viewport/panel sync
    def _on_tool_action(self, action: QAction) -> None:
        mapping = {
            self.act_tool_select: "select",
            self.act_tool_wl: "wl",
            self.act_tool_pan: "pan",
            self.act_tool_zoom: "zoom",
            self.act_tool_length: "length",
            self.act_tool_angle: "angle",
            self.act_tool_rect: "rect",
            self.act_tool_ellipse: "ellipse",
        }
        tool = mapping.get(action, "wl")
        self.viewport.set_tool(tool)
        self.tools_panel.set_active_tool(tool)
        labels = {
            "select": "Select/Move tool: drag measurements to move, drag handles to resize.",
            "wl": "Window/Level tool active.",
            "pan": "Pan tool active.",
            "zoom": "Zoom tool active.",
            "length": "Length tool: click two points to measure.",
            "angle": "Angle tool: click three points (arm, vertex, arm).",
            "rect": "Rectangle ROI: click two corners.",
            "ellipse": "Ellipse ROI: click two corners.",
        }
        self.status_left.setText(labels.get(tool, ""))
        self._propagate_tool_to_segmentation(tool)

    def _propagate_tool_to_segmentation(self, tool: str) -> None:
        mapping = {
            "length": "Measure Length",
            "angle": "Measure Angle",
            "rect": "Measure Rect ROI",
            "ellipse": "Measure Ellipse ROI",
        }
        mode_name = mapping.get(tool)
        for name in ("_segmentation_window", "_seg_tab_widget"):
            w = getattr(self, name, None)
            if w is None:
                continue
            try:
                # Store external tool so seg views can support Pan/Select/Zoom from main toolbar.
                if hasattr(w, "set_external_tool"):
                    w.set_external_tool(tool)
                else:
                    w._external_tool = tool
                if hasattr(w, "mode_combo"):
                    if mode_name:
                        idx = w.mode_combo.findText(mode_name)
                        if idx >= 0:
                            w.mode_combo.setCurrentIndex(idx)
                    else:
                        # Leaving a measurement tool: reset seg combo if it is stuck in a measurement mode.
                        try:
                            current = w.mode_combo.currentText()
                        except Exception:
                            current = ""
                        if str(current).startswith("Measure "):
                            # Restore last non-measure mode if known; else default to Threshold.
                            last = str(getattr(w, "_last_non_measure_mode", "") or "")
                            target = last if last and not last.startswith("Measure ") else "Threshold"
                            idx = w.mode_combo.findText(target)
                            if idx < 0:
                                idx = w.mode_combo.findText("Threshold")
                            if idx >= 0:
                                w.mode_combo.setCurrentIndex(idx)
            except Exception:
                pass
        # Also propagate to MPR workstation (pan/select/zoom).
        try:
            mpr = getattr(self, "_mpr_dialog", None)
            if mpr is not None and hasattr(mpr, "set_external_tool"):
                mpr.set_external_tool(tool)
        except Exception:
            pass

    def _active_segmentation_widget(self):
        # Prefer embedded tab if it's the active center tab.
        try:
            if hasattr(self, 'center_tabs') and self.center_tabs.currentIndex() == 2 and getattr(self, '_seg_tab_widget', None) is not None:
                return self._seg_tab_widget
        except Exception:
            pass
        # Fallback to standalone window if visible
        try:
            w = getattr(self, '_segmentation_window', None)
            if w is not None and w.isVisible():
                return w
        except Exception:
            pass
        return None

    def _zoom_in_active(self):
        seg = self._active_segmentation_widget()
        if seg is not None:
            try:
                seg.zoom_views(1.15)
                return
            except Exception:
                pass
        self.viewport.zoom_in()

    def _zoom_out_active(self):
        seg = self._active_segmentation_widget()
        if seg is not None:
            try:
                seg.zoom_views(1.0 / 1.15)
                return
            except Exception:
                pass
        self.viewport.zoom_out()

    def _set_tool_by_name(self, tool: str) -> None:
        action_map = {
            "select": self.act_tool_select,
            "wl": self.act_tool_wl,
            "pan": self.act_tool_pan,
            "zoom": self.act_tool_zoom,
            "length": self.act_tool_length,
            "angle": self.act_tool_angle,
            "rect": self.act_tool_rect,
            "ellipse": self.act_tool_ellipse,
        }
        action = action_map.get(tool)
        if action:
            action.setChecked(True)
        self.viewport.set_tool(tool)
        self.tools_panel.set_active_tool(tool)
        self._propagate_tool_to_segmentation(tool)

    def _on_invert(self) -> None:
        inverted = self.viewport.toggle_invert()
        # Propagate to segmentation views
        for name in ("_segmentation_window", "_seg_tab_widget"):
            w = getattr(self, name, None)
            if w is None:
                continue
            try:
                if hasattr(w, 'set_invert'):
                    w.set_invert(bool(inverted), refresh=True)
                elif hasattr(w, 'toggle_invert'):
                    w.toggle_invert()
            except Exception:
                pass
        self.status_left.setText("Invert: ON" if inverted else "Invert: OFF")

    def _on_reset(self) -> None:
        self.viewport.reset_view()

    def _on_fit(self) -> None:
        self.viewport.fit_to_image()

    def _propagate_window_level_to_segmentation(self, wc: float, ww: float) -> None:
        # During cine every frame emits windowLevelChanged; re-rendering the
        # three segmentation views per frame made their refresh (and the
        # per-frame decode after the pixel-cache eviction) compete with
        # playback.  The final values are propagated when playback stops.
        if getattr(self, "_cine_playing", False):
            return
        for name in ("_segmentation_window", "_seg_tab_widget"):
            w = getattr(self, name, None)
            if w is None:
                continue
            try:
                if hasattr(w, "set_window_level"):
                    w.set_window_level(wc, ww, refresh=True)
            except Exception:
                pass

    def _on_viewport_window_level(self, wc: float, ww: float) -> None:
        self.wl_panel.set_window_level(wc, ww, emit=False)
        self._propagate_window_level_to_segmentation(wc, ww)

    def _on_panel_window_level(self, wc: float, ww: float) -> None:
        self.viewport.set_window_level(wc, ww)
        self._propagate_window_level_to_segmentation(wc, ww)

    def _on_wl_preset_selected(self, index: int) -> None:
        if index < 0 or not hasattr(self, 'wl_preset_combo'):
            return
        data = self.wl_preset_combo.itemData(index)
        if not data:
            return
        wc, ww = data
        try:
            self.viewport.set_window_level(float(wc), float(ww))
            self.wl_panel.set_window_level(float(wc), float(ww), emit=False)
            self._propagate_window_level_to_segmentation(float(wc), float(ww))
        except Exception:
            pass

    def _on_cursor_moved(self, x: int, y: int, modality_value: float, raw_value: float) -> None:
        img = self.viewport.image
        label = value_units_label(img) if img is not None else "Val"
        raw_str = f"{raw_value:.0f}" if raw_value == raw_value else "-"
        self.status_pixel.setText(f"X: {x}  Y: {y}  {label}: {modality_value:.0f}  Raw: {raw_str}")


    def _on_zoom_changed(self, zoom: float) -> None:
        self.status_zoom.setText(f"Zoom: {zoom * 100:.0f}%")
        self.wl_panel.set_zoom_label(zoom)

    def _on_measurement_changed(self) -> None:
        if hasattr(self, "tools_panel"):
            self.tools_panel.set_measurement_info(self.viewport.measurement_summary())

    def _toggle_overlays(self, checked: bool) -> None:
        self.viewport.set_overlays_visible(checked)
        self.status_left.setText("Overlays: ON" if checked else "Overlays: OFF")

    def open_3d_slicer(self) -> None:
        notifications.information(self, "3D viewer removed", "The VTK 3D viewer section is currently disabled in this build.")

    # ------------------------------------------------------------------ AI service (local MONAI)
    def _ensure_ai_service_manager(self):
        mgr = getattr(self, '_ai_service_manager', None)
        if mgr is None:
            from .ai.service_manager import AIServiceManager, AIServiceConfig
            mgr = AIServiceManager(AIServiceConfig(), parent=self)
            mgr.statusChanged.connect(lambda s: self.status_left.setText(str(s)))
            mgr.errorReceived.connect(lambda s: self.status_left.setText(f"AI service: {s}"))
            self._ai_service_manager = mgr
        return mgr

    def _ai_service_start(self) -> None:
        try:
            mgr = self._ensure_ai_service_manager()
            ok = mgr.start_service()
            if ok:
                notifications.information(self, "AI Service", f"AI service start requested on {mgr.config.base_url}.\n\nUse Segmentation > AI tab to refresh models and run jobs.")
        except Exception as e:
            notifications.warning(self, "AI Service", str(e))

    def _ai_service_stop(self) -> None:
        try:
            mgr = getattr(self, '_ai_service_manager', None)
            if mgr is None:
                self.status_left.setText("AI service is not running.")
                return
            mgr.stop_service()
        except Exception as e:
            notifications.warning(self, "AI Service", str(e))

    def _ai_service_check(self) -> None:
        # Run in background to avoid freezing UI on timeout.
        import threading
        from PySide6.QtCore import QObject, Signal
        from .ai.client import AIServiceClient, AIClientConfig
        mgr = self._ensure_ai_service_manager()
        client = AIServiceClient(AIClientConfig(base_url=mgr.config.base_url))

        class _Emitter(QObject):
            done = Signal(str)
            fail = Signal(str)

        emitter = _Emitter(self)
        emitter.done.connect(lambda msg: notifications.information(self, "AI Service Status", msg))
        emitter.fail.connect(lambda err: notifications.warning(self, "AI Service Status", f"AI service not reachable.\n\n{err}"))
        # keep reference until fired
        self._ai_check_emitter = emitter

        def work():
            try:
                health = client.health()
                system = client.system()
                gpu = system.get('gpu', {})
                msg = (
                    f"Status: {health.get('status')}\n"
                    f"Service: {health.get('service')} v{health.get('version')}\n"
                    f"Python: {system.get('python_executable','')} ({system.get('python_version','')})\n"
                    f"Torch: {system.get('torch_version','not installed')} | MONAI: {system.get('monai_version','not installed')}\n"
                    f"Device: {gpu.get('selected_device')}\n"
                    f"CUDA available: {gpu.get('cuda_available')}\n"
                    f"SimpleITK: {gpu.get('simpleitk_available')}\n"
                    f"Models dir: {system.get('models_dir','')}\n"
                    f"Models loaded: {system.get('loaded_models')}"
                )
                emitter.done.emit(msg)
            except Exception as e:
                emitter.fail.emit(str(e))

        threading.Thread(target=work, daemon=True).start()

    def open_segmentation(self) -> None:
        series = self._current_series
        if not series or len(series.images) < 2:
            notifications.information(
                self,
                "Segmentation unavailable",
                "Segmentation requires a series with at least 2 slices.\n\n"
                "Load a multi-slice CT/MR series folder to use this feature.",
            )
            return
        series_id = id(series)
        existing = self._segmentation_window
        if existing is not None and self._segmentation_window_series_id == series_id:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        if existing is not None:
            try:
                existing.shutdown_background()
                existing.close()
                existing.deleteLater()
            except Exception:
                pass

        dialog = SegmentationDialog(
            series.images,
            parent=self,
            standalone=True,
            defer_volume_build=True,
            prepared_volume=self._prepared_volume_for_series(series),
            initial_mask=(
                self._segmentation_mask
                if self._segmentation_mask is not None
                and self._segmentation_mask_series_id == series_id
                else None
            ),
            rotation_behavior=self._rotation_behavior,
        )
        self._segmentation_window = dialog
        self._segmentation_window_series_id = series_id
        try:
            dialog.apply_theme(getattr(self, '_theme', 'light'))
        except Exception:
            pass
        try:
            state = getattr(self.viewport, '_state', None)
            if state is not None:
                dialog.set_window_level(
                    float(getattr(state, 'window_center', dialog._wc)),
                    float(getattr(state, 'window_width', dialog._ww)),
                    refresh=False,
                )
                if hasattr(dialog, 'set_invert'):
                    dialog.set_invert(bool(getattr(state, 'invert', False)), refresh=False)
        except Exception:
            pass
        try:
            checked = self.tool_group.checkedAction() if hasattr(self, 'tool_group') else None
            tool_map = {
                getattr(self, 'act_tool_select', None): "select",
                getattr(self, 'act_tool_wl', None): "wl",
                getattr(self, 'act_tool_pan', None): "pan",
                getattr(self, 'act_tool_zoom', None): "zoom",
                getattr(self, 'act_tool_length', None): "length",
                getattr(self, 'act_tool_angle', None): "angle",
                getattr(self, 'act_tool_rect', None): "rect",
                getattr(self, 'act_tool_ellipse', None): "ellipse",
            }
            self._propagate_tool_to_segmentation(tool_map.get(checked, "wl"))
        except Exception:
            pass
        dialog.volumeReady.connect(
            lambda prepared, source_series=series: self._remember_prepared_volume(
                prepared, source_series
            )
        )
        dialog.maskChanged.connect(
            lambda mask, source_series=series: self._on_segmentation_mask_changed(
                mask, source_series=source_series
            )
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        if dialog.volume is None:
            self.status_left.setText(
                f"Preparing segmentation workspace ({len(series.images)} slices)..."
            )
            dialog.prepare_volume_async()
        else:
            self.status_left.setText(
                f"Segmentation ready ({len(series.images)} slices). "
                "Use threshold/region grow and 3D preview."
            )

    def _on_segmentation_mask_changed(self, mask, source_series: SeriesNode | None = None) -> None:
        if source_series is not None and source_series is not self._current_series:
            return
        self._segmentation_mask = mask
        self._segmentation_mask_series_id = (
            id(source_series) if source_series is not None else
            (id(self._current_series) if self._current_series is not None else None)
        )
        workspace = getattr(self, '_slicer_tab_widget', None)
        if workspace is not None and getattr(self, '_slicer_tab_series_id', None) == self._segmentation_mask_series_id:
            workspace.mark_stale()
        # Update 3D slicer if open; its mesh extraction is handled asynchronously.
        try:
            if self._slicer3d_window is not None and self._slicer3d_window.isVisible() and mask is not None:
                self._slicer3d_window.set_mask(mask)
        except Exception:
            pass

    def open_skull_reconstruction(self) -> None:
        self.open_3d_slicer()

    def open_trunk_3d_view(self) -> None:
        self.open_3d_slicer()

    # ------------------------------------------------------------------ PACS
    def open_pacs(self) -> None:
        if self._pacs_dialog is None:
            self._pacs_dialog = PacsDialog(parent=self)
            self._pacs_dialog.seriesDownloaded.connect(self._on_pacs_series_downloaded)
        self._pacs_dialog.show()
        self._pacs_dialog.raise_()
        self._pacs_dialog.activateWindow()

    def _on_pacs_series_downloaded(self, folder_path: str) -> None:
        path = Path(folder_path)
        if not path.exists():
            notifications.warning(self, "Download folder not found", str(path))
            return
        self.status_left.setText(f"Scanning retrieved series from {path} ...")
        self._discover_paths_async([(path, "folder")])

    def store_current_to_pacs(self) -> None:
        img = self.viewport.image
        if not img:
            notifications.information(self, "No image", "Load a DICOM image first.")
            return
        if self._pacs_dialog is None:
            self._pacs_dialog = PacsDialog(parent=self)
            self._pacs_dialog.seriesDownloaded.connect(self._on_pacs_series_downloaded)
        # Use config from dialog (user can open dialog to edit)
        cfg = self._pacs_dialog._read_config()
        from .pacs import store_files
        self.status_left.setText(f"Sending {img.path.name} via C-STORE to {cfg.host}:{cfg.port}...")

        def done(result) -> None:
            # Runs on the GUI thread via the dialog's bridge.
            try:
                self.status_left.setText(result.message)
            except Exception:
                pass
            if result.success:
                notifications.information(self, "C-STORE", result.message)
            else:
                notifications.warning(self, "C-STORE failed", result.message)

        # Run the blocking network send off the GUI thread. The PACS dialog's
        # runner shows a "Busy" notice if a PACS operation is already running.
        self._pacs_dialog._run_worker(store_files, cfg, [img.path], on_done=done)

    # ------------------------------------------------------------------ MPR
    def open_mpr(self) -> None:
        if not self._current_series or len(self._current_series.images) < 2:
            notifications.information(
                self,
                "MPR unavailable",
                "MPR requires a series with at least 2 slices.\n\n"
                "Load a multi-slice CT/MR series folder to use this feature."
            )
            return
        # Switch to MPR tab and build
        self.center_tabs.setCurrentWidget(self._mpr_tab_container)
        self._ensure_mpr_tab()


    def _reset_layout(self) -> None:
        try:
            self.browser_dock.show()
            self.browser_dock.raise_()
            self.resizeDocks([self.browser_dock], [300], Qt.Orientation.Horizontal)
            if hasattr(self, 'rail_btn_browse') and self.rail_btn_browse is not None:
                self.rail_btn_browse.setChecked(True)
            self.status_left.setText("Panel layout reset.")
        except Exception:
            pass

    def _show_tools_tab(self) -> None:
        try:
            self.browser_dock.show()
            self.browser_dock.raise_()
            if hasattr(self, '_left_tabs'):
                for i in range(self._left_tabs.count()):
                    if self._left_tabs.tabText(i).lower().startswith('tool'):
                        self._left_tabs.setCurrentIndex(i)
                        break
        except Exception:
            pass
    def _on_center_tab_changed(self, index: int) -> None:
        w = self.center_tabs.widget(index)
        # sync rail
        try:
            if index == 0:
                self.rail_btn_2d.setChecked(True)
            elif index == 1:
                self.rail_btn_mpr.setChecked(True)
            elif index == 2:
                self.rail_btn_seg.setChecked(True)
            elif index == 3:
                self.rail_btn_3d.setChecked(True)
        except Exception:
            pass
        if hasattr(self, '_mpr_tab_container') and w is self._mpr_tab_container:
            self._ensure_mpr_tab()
        elif hasattr(self, '_seg_tab_container') and w is self._seg_tab_container:
            self._ensure_seg_tab()
        elif hasattr(self, '_slicer_tab_container') and w is self._slicer_tab_container:
            self._ensure_slicer_tab()

    def _invalidate_mpr_tab(self) -> None:
        dialog = getattr(self, '_mpr_dialog', None)
        if dialog is not None:
            try:
                dialog.shutdown_background()
            except Exception:
                pass
            try:
                self._mpr_tab_layout.removeWidget(dialog)
                dialog.deleteLater()
            except Exception:
                pass
            self._mpr_dialog = None
        self._mpr_tab_series_id = None
        if getattr(self, '_mpr_placeholder', None) is not None:
            self._mpr_placeholder.show()
        if hasattr(self, 'center_tabs') and hasattr(self, '_mpr_tab_container'):
            if self.center_tabs.currentWidget() is self._mpr_tab_container:
                self._ensure_mpr_tab()
        self._invalidate_slicer_tab()
        self._invalidate_seg_tab()
        if getattr(self, '_slicer_tab_container', None) is not None and self.center_tabs.currentWidget() is self._slicer_tab_container:
            QTimer.singleShot(0, self._ensure_slicer_tab)

    def _invalidate_slicer_tab(self) -> None:
        widget = getattr(self, '_slicer_tab_widget', None)
        self._slicer_tab_widget = None
        self._slicer_tab_series_id = None
        if widget is not None:
            widget.shutdown_background()
            self._slicer_tab_layout.removeWidget(widget)
            widget.deleteLater()
        if getattr(self, '_slicer_placeholder', None) is not None:
            self._slicer_placeholder.show()

    def _invalidate_seg_tab(self) -> None:
        dialog = getattr(self, '_seg_tab_widget', None)
        if dialog is not None:
            try:
                dialog.shutdown_background()
            except Exception:
                pass
            try:
                self._seg_tab_layout.removeWidget(dialog)
                dialog.deleteLater()
            except Exception:
                pass
            self._seg_tab_widget = None
        self._seg_tab_series_id = None
        if getattr(self, '_seg_placeholder', None) is not None:
            self._seg_placeholder.show()
        if hasattr(self, 'center_tabs') and hasattr(self, '_seg_tab_container'):
            if self.center_tabs.currentWidget() is self._seg_tab_container:
                self._ensure_seg_tab()

    def _ensure_mpr_tab(self) -> None:
        series = self._current_series
        if not series or len(series.images) < 2:
            self.status_left.setText("MPR requires a multi-slice series.")
            return
        series_id = id(series)
        if self._mpr_dialog is not None and self._mpr_tab_series_id == series_id:
            if self._mpr_dialog.engine is None:
                self._mpr_dialog.prepare_volume_async()
            return

        if self._mpr_dialog is not None:
            try:
                self._mpr_dialog.shutdown_background()
                self._mpr_tab_layout.removeWidget(self._mpr_dialog)
                self._mpr_dialog.deleteLater()
            except Exception:
                pass
            self._mpr_dialog = None
        if getattr(self, '_mpr_placeholder', None) is not None:
            self._mpr_placeholder.hide()

        try:
            dialog = MPRWorkstation(
                series.images,
                parent=self._mpr_tab_container,
                standalone=False,
                defer_volume_build=True,
                prepared_volume=self._prepared_volume_for_series(series),
            )
            self._mpr_dialog = dialog
            self._mpr_tab_series_id = series_id
            dialog.volumeReady.connect(
                lambda prepared, source_series=series: self._remember_prepared_volume(
                    prepared, source_series
                )
            )
            try:
                dialog.apply_theme(getattr(self, '_theme', 'light'))
            except Exception:
                pass
            self._mpr_tab_layout.addWidget(dialog)
            if dialog.engine is None:
                self.status_left.setText(
                    f"Preparing MPR volume ({len(series.images)} slices)..."
                )
                dialog.prepare_volume_async()
            else:
                self.status_left.setText(f"MPR ready ({len(series.images)} slices).")
        except Exception as exc:
            self._mpr_dialog = None
            self._mpr_tab_series_id = None
            if getattr(self, '_mpr_placeholder', None) is not None:
                self._mpr_placeholder.setText(f"MPR could not be initialized:\n{exc}")
                self._mpr_placeholder.show()
            self.status_left.setText(f"MPR error: {exc}")

    def _ensure_slicer_tab(self) -> None:
        series = self._current_series
        if not series or len(series.images) < 2:
            self._slicer_placeholder.setText("The 3D workspace requires a multi-slice image series.")
            return
        if self._slicer_tab_widget is not None and self._slicer_tab_series_id == id(series):
            return
        self._ensure_seg_tab()
        seg = self._seg_tab_widget
        prepared = getattr(seg, '_prepared_volume', None) if seg is not None else None
        if prepared is None:
            self._slicer_placeholder.setText("Preparing the source image volume; the 3D workspace will open when ready.")
            if seg is not None and not getattr(seg, '_threejs_workspace_volume_hook', False):
                seg._threejs_workspace_volume_hook = True
                seg.volumeReady.connect(lambda _prepared, source=series: self._ensure_slicer_tab()
                    if not self._closing and self._current_series is source and self.center_tabs.currentWidget() is self._slicer_tab_container else None)
            return
        try:
            from .widgets.threejs_workspace import ThreeJSWorkspace
            workspace = ThreeJSWorkspace(prepared, self._slicer_tab_container,
                wc=getattr(seg, '_wc', None), ww=getattr(seg, '_ww', None))
            workspace.snapshotRequested.connect(self._snapshot_active_for_slicer_tab)
            self._slicer_tab_widget = workspace
            self._slicer_tab_series_id = id(series)
            self._slicer_placeholder.hide()
            self._slicer_tab_layout.addWidget(workspace)
            self.status_left.setText("3D workspace ready. Update from the active segmentation.")
        except Exception as exc:
            self._slicer_placeholder.setText(f"Could not open the Three.js workspace: {exc}")
            self._slicer_placeholder.show()

    def _snapshot_active_for_slicer_tab(self) -> None:
        workspace = self._slicer_tab_widget
        seg = self._seg_tab_widget
        series = self._current_series
        if workspace is None or seg is None or seg.mask is None or seg._prepared_volume is not workspace.prepared:
            if workspace is not None:
                workspace.status.setText("Select a segment in the current Segmentation workspace first.")
            return
        mask = seg.mask
        model = seg.seg_model
        label = int(getattr(model, 'active_label', 1)) if model is not None else 1
        segment = model.segments.get(label) if model is not None else None
        name = str(getattr(segment, 'name', 'Selected segment'))
        color = workspace.three._color_hex(getattr(segment, 'color', '#3296ff'))
        opacity = float(getattr(segment, 'opacity', .75))
        def ready(snapshots):
            if (self._closing or self._current_series is not series or self._slicer_tab_widget is not workspace
                    or self._seg_tab_widget is not seg or seg.mask is not mask or seg.seg_model is not model
                    or (model is not None and int(model.active_label) != label)):
                if self._slicer_tab_widget is workspace:
                    workspace.status.setText("Selection changed while preparing the snapshot; please retry.")
                return
            try:
                workspace.install_snapshot(snapshots['mask'], name=name, color=color, opacity=opacity)
            except (ValueError, RuntimeError, MemoryError) as exc:
                workspace.status.setText(f"Could not prepare the 3D snapshot: {exc}")
        seg._snapshot_arrays_for_export({'mask': mask}, ready, operation='3D workspace snapshot')

    def _ensure_seg_tab(self) -> None:
        series = self._current_series
        if not series or len(series.images) < 2:
            self.status_left.setText("Segmentation requires a multi-slice series.")
            return
        series_id = id(series)
        if self._seg_tab_widget is not None and self._seg_tab_series_id == series_id:
            if self._seg_tab_widget.volume is None:
                self._seg_tab_widget.prepare_volume_async()
            return

        if self._seg_tab_widget is not None:
            try:
                self._seg_tab_widget.shutdown_background()
                self._seg_tab_layout.removeWidget(self._seg_tab_widget)
                self._seg_tab_widget.deleteLater()
            except Exception:
                pass
            self._seg_tab_widget = None
        if getattr(self, '_seg_placeholder', None) is not None:
            self._seg_placeholder.hide()

        try:
            dialog = SegmentationDialog(
                series.images,
                parent=self._seg_tab_container,
                standalone=False,
                defer_volume_build=True,
                prepared_volume=self._prepared_volume_for_series(series),
                initial_mask=(
                    self._segmentation_mask
                    if self._segmentation_mask is not None
                    and self._segmentation_mask_series_id == series_id
                    else None
                ),
                rotation_behavior=self._rotation_behavior,
            )
            self._seg_tab_widget = dialog
            self._seg_tab_series_id = series_id
            try:
                dialog.apply_theme(getattr(self, '_theme', 'light'))
            except Exception:
                pass
            try:
                state = getattr(self.viewport, '_state', None)
                if state is not None:
                    dialog.set_window_level(
                        float(getattr(state, 'window_center', dialog._wc)),
                        float(getattr(state, 'window_width', dialog._ww)),
                        refresh=False,
                    )
                    if hasattr(dialog, 'set_invert'):
                        dialog.set_invert(bool(getattr(state, 'invert', False)), refresh=False)
            except Exception:
                pass
            try:
                checked = self.tool_group.checkedAction() if hasattr(self, 'tool_group') else None
                tool_map = {
                    getattr(self, 'act_tool_select', None): "select",
                    getattr(self, 'act_tool_wl', None): "wl",
                    getattr(self, 'act_tool_pan', None): "pan",
                    getattr(self, 'act_tool_zoom', None): "zoom",
                    getattr(self, 'act_tool_length', None): "length",
                    getattr(self, 'act_tool_angle', None): "angle",
                    getattr(self, 'act_tool_rect', None): "rect",
                    getattr(self, 'act_tool_ellipse', None): "ellipse",
                }
                self._propagate_tool_to_segmentation(tool_map.get(checked, "wl"))
            except Exception:
                pass
            dialog.maskChanged.connect(
                lambda mask, source_series=series: self._on_segmentation_mask_changed(
                    mask, source_series=source_series
                )
            )
            if hasattr(dialog, 'segment_combo'):
                dialog.segment_combo.currentIndexChanged.connect(
                    lambda _index, source=series, source_dialog=dialog:
                    self._slicer_tab_widget.mark_stale()
                    if self._current_series is source and self._seg_tab_widget is source_dialog
                    and self._slicer_tab_widget is not None else None)
            dialog.volumeReady.connect(
                lambda prepared, source_series=series: self._remember_prepared_volume(
                    prepared, source_series
                )
            )
            dialog.volumeReady.connect(
                lambda _prepared, source_series=series, source_dialog=dialog: (
                    self.status_left.setText(
                        f"Segmentation ready ({len(source_series.images)} slices). "
                        "Use threshold/region grow and 3D preview."
                    )
                    if self._current_series is source_series
                    and self._seg_tab_widget is source_dialog
                    else None
                )
            )
            self._seg_tab_layout.addWidget(dialog)
            if dialog.volume is None:
                self.status_left.setText(
                    f"Preparing segmentation workspace ({len(series.images)} slices)..."
                )
                dialog.prepare_volume_async()
            else:
                self.status_left.setText(
                    f"Segmentation ready ({len(series.images)} slices). "
                    "Use threshold/region grow and 3D preview."
                )
        except Exception as exc:
            self._seg_tab_widget = None
            self._seg_tab_series_id = None
            if getattr(self, '_seg_placeholder', None) is not None:
                self._seg_placeholder.setText(
                    f"Segmentation could not be initialized:\n{exc}"
                )
                self._seg_placeholder.show()
            self.status_left.setText(f"Segmentation error: {exc}")

    # ------------------------------------------------------------------ Drag and drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        roots: list[tuple[Path, str]] = []
        direct_paths: list[Path] = []
        recent_recorded: set[str] = set()
        for url in urls:
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            name = path.name.lower()
            key = str(path.resolve())
            if path.is_dir():
                roots.append((path, "folder"))
            elif name.endswith(".zip") or name == "dicomdir":
                roots.append((path, "file"))
            else:
                direct_paths.append(path)
                if key not in recent_recorded:
                    self._remember_recent(path, "file")
                    recent_recorded.add(key)
        if roots:
            self._discover_paths_async(roots, direct_paths=direct_paths)
        elif direct_paths:
            self.load_paths(direct_paths)
        event.acceptProposedAction()

    # ------------------------------------------------------------------ Misc
    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About MedView",
            "<h3>MedView</h3>"
            "<p>A PySide6 DICOM viewer (research/demo).</p>"
            "<p><b>Features:</b> local DICOM loading (threaded), series browsing, window/level, "
            "pan/zoom, slice scrolling + cine playback, editable measurements (length/angle/rect/ellipse), "
            "ROI stats, flip/rotate, MPR (2D/embedded), advanced 3D slicer (MPR + VTK volume), "
            "segmentation workspace (threshold/region grow/mask/3D preview), "
            "PACS query/retrieve, PNG/JPEG/DICOM export, anonymize, metadata inspection.</p>"
            "<p><b>Stack:</b> Python, PySide6, pydicom, numpy, VTK (optional 3D), scipy/skimage (segmentation).</p>"
            "<p><i>Not for clinical/diagnostic use.</i></p>",
        )

    def closeEvent(self, event) -> None:
        self._closing = True
        self._load_generation += 1
        self._display_generation += 1
        self._display_decode_request = None
        self._cancel_path_discovery()
        self._cancel_mpr2d_preparation()
        from .background import stop_thread
        for handle in (
            getattr(self, '_load_task', None),
            getattr(self, '_display_decode_task', None),
        ):
            if handle is not None:
                try:
                    handle.cancel()
                    stop_thread(handle.thread, timeout_ms=0)
                except Exception:
                    pass
        self._load_task = None
        self._loader_thread = None
        self._loader_worker = None
        self._display_decode_task = None
        self._display_decode_worker = None
        # Cancel every task owned by this window (including exports that do not
        # have a dedicated instance attribute) before its QObject tree closes.
        for handle in tuple(getattr(self, "_background_tasks", ()) or ()):
            try:
                handle.cancel()
                stop_thread(handle.thread, timeout_ms=0)
            except Exception:
                pass
        # Dialogs/workspaces with their own background threads.
        for name in ("_segmentation_window", "_seg_tab_widget", "_mpr_dialog", "_slicer_tab_widget", "_pacs_dialog"):
            w = getattr(self, name, None)
            if w is not None and hasattr(w, "shutdown_background"):
                try:
                    w.shutdown_background()
                except Exception:
                    pass
        if self._cine_timer.isActive():
            self._cine_timer.stop()
        try:
            self._cine_prefetch.stop()
        except Exception:
            pass
        super().closeEvent(event)
