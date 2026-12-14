"""Tools / measurement panel with icon buttons (inspired by common DICOM viewers)."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QGridLayout,
    QGroupBox,
    QFrame,
    QSizePolicy,
)

from .. import icons as app_icons


class ToolsPanel(QWidget):
    """Icon-based tool panel for viewer actions and measurements."""

    toolSelected = Signal(str)  # wl, pan, zoom, length, angle, rect, ellipse
    invertRequested = Signal()
    resetRequested = Signal()
    fitRequested = Signal()
    rotateCWRequested = Signal()
    rotateCCWRequested = Signal()
    flipHRequested = Signal()
    flipVRequested = Signal()
    cineToggleRequested = Signal()
    mprRequested = Signal()
    exportRequested = Signal()
    deleteMeasurementRequested = Signal()
    clearMeasurementsRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tool_buttons: dict[str, QToolButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # ---- Measurement / interaction tools ----
        tools_group = QGroupBox("Measurement & Tools")
        tools_layout = QVBoxLayout(tools_group)
        tools_layout.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(6)

        tool_defs = [
            ("select", "Select", app_icons.icon_select(), "Select/Move/Edit measurements (V)"),
            ("wl", "W/L", app_icons.icon_wl(), "Window/Level (W)"),
            ("pan", "Pan", app_icons.icon_pan(), "Pan (P)"),
            ("zoom", "Zoom", app_icons.icon_zoom(), "Zoom (Z)"),
            ("length", "Length", app_icons.icon_length(), "Length measurement (L)"),
            ("angle", "Angle", app_icons.icon_angle(), "Angle measurement (A)"),
            ("rect", "Rect ROI", app_icons.icon_rect_roi(), "Rectangle ROI (G)"),
            ("ellipse", "Ellipse ROI", app_icons.icon_ellipse_roi(), "Ellipse ROI (E)"),
        ]

        for i, (key, label, icon, tip) in enumerate(tool_defs):
            btn = QToolButton()
            btn.setText(label)
            btn.setIcon(icon)
            btn.setIconSize(QSize(22, 22))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setMinimumSize(64, 58)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._on_tool_clicked(k))
            self._tool_buttons[key] = btn
            grid.addWidget(btn, i // 3, i % 3)

        # Fill empty cell with a clear-measure action button
        clear_btn = QToolButton()
        clear_btn.setText("Clear")
        clear_btn.setIcon(app_icons.icon_delete())
        clear_btn.setIconSize(QSize(22, 22))
        clear_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        clear_btn.setToolTip("Clear all measurements")
        clear_btn.setMinimumSize(64, 58)
        clear_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clearMeasurementsRequested.emit)
        grid.addWidget(clear_btn, len(tool_defs) // 3, len(tool_defs) % 3)

        tools_layout.addLayout(grid)

        hint = QLabel("Tip: right-drag pans, Ctrl+wheel zooms.\nDelete removes selected measurement.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8f9aa8; font-size: 11px; padding: 2px;")
        tools_layout.addWidget(hint)
        root.addWidget(tools_group)

        # ---- View actions ----
        actions_group = QGroupBox("View Actions")
        actions_layout = QGridLayout(actions_group)
        actions_layout.setSpacing(6)

        action_defs = [
            ("Invert", app_icons.icon_invert(), self.invertRequested, "Invert grayscale (I)"),
            ("Reset", app_icons.icon_reset(), self.resetRequested, "Reset view (R)"),
            ("Fit", app_icons.icon_fit(), self.fitRequested, "Fit to window (F)"),
            ("Export", app_icons.icon_export(), self.exportRequested, "Export view as PNG"),
            ("Rot CW", app_icons.icon_rotate_cw(), self.rotateCWRequested, "Rotate 90° clockwise"),
            ("Rot CCW", app_icons.icon_rotate_ccw(), self.rotateCCWRequested, "Rotate 90° counter-clockwise"),
            ("Flip H", app_icons.icon_flip_h(), self.flipHRequested, "Flip horizontal"),
            ("Flip V", app_icons.icon_flip_v(), self.flipVRequested, "Flip vertical"),
            ("Cine", app_icons.icon_cine_play(), self.cineToggleRequested, "Play/Pause cine (Space)"),
            ("MPR", app_icons.icon_mpr(), self.mprRequested, "Open MPR view (Ctrl+M)"),
            ("Del ROI", app_icons.icon_delete(), self.deleteMeasurementRequested, "Delete selected measurement"),
        ]

        for i, (label, icon, signal, tip) in enumerate(action_defs):
            btn = QToolButton()
            btn.setText(label)
            btn.setIcon(icon)
            btn.setIconSize(QSize(20, 20))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setToolTip(tip)
            btn.setMinimumSize(62, 54)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(signal.emit)
            actions_layout.addWidget(btn, i // 3, i % 3)

        root.addWidget(actions_group)

        # ---- Selected measurement info ----
        self.info_group = QGroupBox("Selected / Measurement Info")
        info_layout = QVBoxLayout(self.info_group)
        self.info_label = QLabel("No measurement selected.\nUse a measurement tool to draw on the image.")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: #b8c4d3; font-size: 11px;")
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info_layout.addWidget(self.info_label)
        root.addWidget(self.info_group)

        root.addStretch(1)
        self.set_active_tool("wl")

    def _on_tool_clicked(self, key: str) -> None:
        self.set_active_tool(key)
        self.toolSelected.emit(key)

    def set_active_tool(self, key: str) -> None:
        for k, btn in self._tool_buttons.items():
            btn.setChecked(k == key)

    def set_measurement_info(self, text: str) -> None:
        self.info_label.setText(text if text else "No measurement selected.")
