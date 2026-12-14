"""Window/Level control panel."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QPushButton,
    QGridLayout,
    QGroupBox,
    QToolButton,
)

from .. import icons as app_icons


PRESETS = [
    ("Brain", 40, 80),
    ("Subdural", 75, 215),
    ("Bone", 400, 1800),
    ("Lung", -600, 1500),
    ("Soft Tissue", 40, 400),
    ("Liver", 60, 150),
]


class WindowLevelPanel(QWidget):
    """Controls for window/level, presets, and view actions."""

    windowLevelChanged = Signal(float, float)
    invertToggled = Signal()
    resetRequested = Signal()
    fitRequested = Signal()
    zoomInRequested = Signal()
    zoomOutRequested = Signal()
    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # --- Window/Level group ---
        wl_group = QGroupBox("Window / Level")
        wl_layout = QVBoxLayout(wl_group)
        wl_layout.setSpacing(8)

        # Center
        center_row = QHBoxLayout()
        center_icon = QLabel()
        center_icon.setPixmap(app_icons.icon_brightness().pixmap(14, 14))
        center_row.addWidget(center_icon)
        center_row.addWidget(QLabel("Center (Level)"))
        self.center_value_label = QLabel("0")
        self.center_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.center_value_label.setStyleSheet("color: #8fc1ff; font-family: Menlo, Consolas, monospace;")
        center_row.addWidget(self.center_value_label, 1)
        wl_layout.addLayout(center_row)

        self.center_slider = QSlider(Qt.Orientation.Horizontal)
        self.center_slider.setRange(-2000, 4000)
        self.center_slider.setValue(40)
        self.center_slider.valueChanged.connect(self._on_slider_changed)
        wl_layout.addWidget(self.center_slider)

        # Width
        width_row = QHBoxLayout()
        width_row.addWidget(QLabel("Width"))
        self.width_value_label = QLabel("400")
        self.width_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.width_value_label.setStyleSheet("color: #8fc1ff; font-family: Menlo, Consolas, monospace;")
        width_row.addWidget(self.width_value_label, 1)
        wl_layout.addLayout(width_row)

        self.width_slider = QSlider(Qt.Orientation.Horizontal)
        self.width_slider.setRange(1, 6000)
        self.width_slider.setValue(400)
        self.width_slider.valueChanged.connect(self._on_slider_changed)
        wl_layout.addWidget(self.width_slider)

        # Spin boxes
        spin_row = QHBoxLayout()
        spin_row.addWidget(QLabel("WC"))
        self.center_spin = QSpinBox()
        self.center_spin.setRange(-10000, 10000)
        self.center_spin.setValue(40)
        self.center_spin.valueChanged.connect(self._on_spin_changed)
        spin_row.addWidget(self.center_spin)

        spin_row.addWidget(QLabel("WW"))
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 20000)
        self.width_spin.setValue(400)
        self.width_spin.valueChanged.connect(self._on_spin_changed)
        spin_row.addWidget(self.width_spin)
        wl_layout.addLayout(spin_row)

        # Presets
        presets_label = QLabel("Presets")
        presets_label.setStyleSheet("color: #cfd6df; margin-top: 4px;")
        wl_layout.addWidget(presets_label)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(6)
        for i, (name, wc, ww) in enumerate(PRESETS):
            btn = QPushButton(name)
            btn.setMinimumHeight(28)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, wc=wc, ww=ww: self.set_window_level(wc, ww, emit=True))
            preset_grid.addWidget(btn, i // 2, i % 2)
        wl_layout.addLayout(preset_grid)

        root.addWidget(wl_group)

        # --- View group ---
        view_group = QGroupBox("View")
        view_layout = QVBoxLayout(view_group)
        view_layout.setSpacing(8)

        zoom_row = QHBoxLayout()
        zoom_icon = QLabel()
        zoom_icon.setPixmap(app_icons.icon_zoom().pixmap(14, 14))
        zoom_row.addWidget(zoom_icon)
        zoom_row.addWidget(QLabel("Zoom"))
        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.zoom_label.setStyleSheet("color: #8fc1ff; font-family: Menlo, Consolas, monospace;")
        zoom_row.addWidget(self.zoom_label, 1)
        view_layout.addLayout(zoom_row)

        btn_row = QHBoxLayout()
        self.btn_zoom_out = QPushButton("  Zoom Out")
        self.btn_zoom_out.setIcon(app_icons.icon_zoom_out())
        self.btn_zoom_out.clicked.connect(self.zoomOutRequested.emit)
        self.btn_zoom_in = QPushButton("  Zoom In")
        self.btn_zoom_in.setIcon(app_icons.icon_zoom_in())
        self.btn_zoom_in.clicked.connect(self.zoomInRequested.emit)
        self.btn_fit = QPushButton("  Fit")
        self.btn_fit.setIcon(app_icons.icon_fit())
        self.btn_fit.clicked.connect(self.fitRequested.emit)
        for b in (self.btn_zoom_out, self.btn_zoom_in, self.btn_fit):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_row.addWidget(self.btn_zoom_out)
        btn_row.addWidget(self.btn_zoom_in)
        btn_row.addWidget(self.btn_fit)
        view_layout.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        self.btn_invert = QPushButton("  Invert")
        self.btn_invert.setIcon(app_icons.icon_invert())
        self.btn_invert.clicked.connect(self.invertToggled.emit)
        self.btn_reset = QPushButton("  Reset")
        self.btn_reset.setIcon(app_icons.icon_reset())
        self.btn_reset.clicked.connect(self.resetRequested.emit)
        for b in (self.btn_invert, self.btn_reset):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_row2.addWidget(self.btn_invert)
        btn_row2.addWidget(self.btn_reset)
        view_layout.addLayout(btn_row2)

        root.addWidget(view_group)
        root.addStretch(1)

    def set_range_from_image(self, min_value: float, max_value: float) -> None:
        """Adjust slider ranges to match the image value range."""
        lo = int(min(min_value, -2000)) - 500
        hi = int(max(max_value, 4000)) + 500
        width_max = max(4000, int((max_value - min_value) * 3))
        self._updating = True
        try:
            self.center_slider.setRange(lo, hi)
            self.center_spin.setRange(lo, hi)
            self.width_slider.setRange(1, width_max)
            self.width_spin.setRange(1, width_max)
        finally:
            self._updating = False

    def set_window_level(self, center: float, width: float, emit: bool = False) -> None:
        self._updating = True
        try:
            c = int(round(center))
            w = max(1, int(round(width)))
            c = max(self.center_slider.minimum(), min(self.center_slider.maximum(), c))
            w = max(self.width_slider.minimum(), min(self.width_slider.maximum(), w))
            self.center_slider.setValue(c)
            self.width_slider.setValue(w)
            self.center_spin.setValue(c)
            self.width_spin.setValue(w)
            self.center_value_label.setText(str(c))
            self.width_value_label.setText(str(w))
        finally:
            self._updating = False
        if emit:
            self.windowLevelChanged.emit(float(c), float(w))

    def set_zoom_label(self, zoom: float) -> None:
        self.zoom_label.setText(f"{zoom * 100:.0f}%")

    def _on_slider_changed(self, _value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            c = self.center_slider.value()
            w = self.width_slider.value()
            self.center_spin.setValue(c)
            self.width_spin.setValue(w)
            self.center_value_label.setText(str(c))
            self.width_value_label.setText(str(w))
        finally:
            self._updating = False
        self.windowLevelChanged.emit(float(c), float(w))

    def _on_spin_changed(self, _value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            c = self.center_spin.value()
            w = self.width_spin.value()
            self.center_slider.setValue(max(self.center_slider.minimum(), min(self.center_slider.maximum(), c)))
            self.width_slider.setValue(max(self.width_slider.minimum(), min(self.width_slider.maximum(), w)))
            self.center_value_label.setText(str(c))
            self.width_value_label.setText(str(w))
        finally:
            self._updating = False
        self.windowLevelChanged.emit(float(c), float(w))
