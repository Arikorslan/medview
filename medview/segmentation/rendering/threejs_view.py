"""Embeddable Three.js surface viewport with grouped visibility and color controls."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QDialog, QFrame, QHBoxLayout, QLabel,
    QScrollArea, QToolButton, QVBoxLayout, QWidget, QFileDialog, QInputDialog, QMenu, QMessageBox,
)
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from ... import icons as app_icons
from .threejs_coordinates import lps_to_three_scene


class _ViewerBridge(QObject):
    pointPickedLPS = Signal(float, float, float)
    segmentPicked = Signal(str)
    toggleMaximizeRequested = Signal()
    opacityChanged = Signal(str, float)

    @Slot(float, float, float)
    def reportPointPickedLPS(self, x: float, y: float, z: float) -> None:
        self.pointPickedLPS.emit(float(x), float(y), float(z))

    @Slot(str)
    def reportSegmentPicked(self, segment_id: str) -> None:
        self.segmentPicked.emit(str(segment_id))

    @Slot()
    def requestToggleMaximize(self) -> None:
        self.toggleMaximizeRequested.emit()

    @Slot(str, float)
    def reportOpacityChanged(self, segment_id: str, opacity: float) -> None:
        self.opacityChanged.emit(str(segment_id), float(opacity))


class ThreeJSSurfacePane(QWidget):
    """Plain 3D surface display: orbit, zoom, crosshair pick, maximize/restore."""

    pointPickedLPS = Signal(float, float, float)
    segmentPicked = Signal(str)
    toggleMaximizeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._asset_paths: list[Path] = []
        self._pending_models: list[dict[str, object]] = []
        self._pending_crosshair: tuple[float, float, float] | None = None
        self._page_ready = False
        self._visibility_boxes: dict[str, QCheckBox] = {}
        self._models_by_id: dict[str, dict[str, object]] = {}
        self._group_boxes: dict[str, QCheckBox] = {}
        self._updating_visibility = False
        self._segment_color_overrides: dict[str, str] = {}
        self._group_color_overrides: dict[str, str] = {}
        self._group_color_buttons: dict[str, QToolButton] = {}
        self._segment_color_buttons: dict[str, QToolButton] = {}
        self._assets_by_id: dict[str, bytes] = {}
        self.view = QWebEngineView(self)
        self.view.setToolTip("")
        settings = self.view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        self.bridge = _ViewerBridge(self)
        self.bridge.pointPickedLPS.connect(self.pointPickedLPS)
        self.bridge.segmentPicked.connect(self.segmentPicked)
        self.bridge.toggleMaximizeRequested.connect(self.toggleMaximizeRequested)
        self.bridge.opacityChanged.connect(self._on_canvas_opacity_changed)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("medviewBridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.visibility_panel = QFrame(self)
        self.visibility_panel.setMinimumWidth(180)
        self.visibility_panel.setMaximumWidth(240)
        self.visibility_panel.setStyleSheet("""
            QFrame#surfaceVisibility { background:#111a24; border-left:1px solid #2a3b4d; }
            QFrame#surfaceVisibility QLabel { color:#a9bfd2; background:transparent; }
            QFrame#surfaceVisibility QScrollArea { background:#111a24; border:0; }
            QFrame#surfaceVisibility QScrollArea QWidget#qt_scrollarea_viewport { background:#111a24; }
            QFrame#surfaceVisibility QCheckBox { color:#eef4fa; background:transparent; spacing:7px; }
            QFrame#surfaceVisibility QCheckBox:hover { color:#ffffff; }
            QFrame#surfaceVisibility QCheckBox:disabled { color:#72869a; }
            QFrame#surfaceVisibility QCheckBox::indicator { width:15px; height:15px; border:1px solid #63788c; border-radius:3px; background:#202d3a; }
            QFrame#surfaceVisibility QCheckBox::indicator:checked { border-color:#54c79a; background:#278b69; }
            QFrame#surfaceVisibility QScrollBar:vertical { width:8px; background:#111a24; margin:0; }
            QFrame#surfaceVisibility QScrollBar::handle:vertical { background:#42596d; min-height:24px; border-radius:4px; }
        """)
        self.visibility_panel.setObjectName("surfaceVisibility")
        panel_layout = QVBoxLayout(self.visibility_panel)
        panel_layout.setContentsMargins(8, 8, 8, 8)
        panel_layout.setSpacing(6)
        heading_row = QHBoxLayout()
        heading = QLabel("3D SEGMENTS")
        heading.setStyleSheet("color:#9fb7cd;font-size:10px;font-weight:700;letter-spacing:1px;")
        heading_row.addWidget(heading, 1)
        self.btn_export_all = QToolButton(self.visibility_panel)
        self.btn_export_all.setIcon(app_icons.icon_export())
        self.btn_export_all.setToolTip("Export the complete 3D model as one GLB with separable named components")
        self.btn_export_all.setAccessibleName("Export full 3D model as GLB")
        self.btn_export_all.clicked.connect(lambda: self._export_glb_components(list(self._models_by_id)))
        heading_row.addWidget(self.btn_export_all)
        panel_layout.addLayout(heading_row)
        self.group_heading = QLabel("GROUPS")
        self.group_heading.setStyleSheet("color:#91a9bd;font-size:9px;font-weight:700;letter-spacing:1px;margin-top:4px;")
        panel_layout.addWidget(self.group_heading)
        self.group_controls = QVBoxLayout()
        self.group_controls.setContentsMargins(2, 0, 2, 4)
        self.group_controls.setSpacing(2)
        panel_layout.addLayout(self.group_controls)
        self.organ_heading = QLabel("ORGANS")
        self.organ_heading.setStyleSheet("color:#91a9bd;font-size:9px;font-weight:700;letter-spacing:1px;margin-top:4px;")
        panel_layout.addWidget(self.organ_heading)
        self.visibility_scroll = QScrollArea(self.visibility_panel)
        self.visibility_scroll.setWidgetResizable(True)
        self.visibility_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.visibility_scroll.viewport().setStyleSheet("background:#111a24;")
        self.visibility_content = QWidget()
        self.visibility_content.setAutoFillBackground(True)
        self.visibility_content.setStyleSheet("background:#111a24;")
        self.visibility_list = QVBoxLayout(self.visibility_content)
        self.visibility_list.setContentsMargins(2, 2, 2, 2)
        self.visibility_list.setSpacing(3)
        self.visibility_list.addStretch(1)
        self.visibility_scroll.setWidget(self.visibility_content)
        panel_layout.addWidget(self.visibility_scroll, 1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.view, 1)
        self.panel_toggle = QToolButton(self)
        self.panel_toggle.setText("›")
        self.panel_toggle.setToolTip("Collapse segment controls")
        self.panel_toggle.setAccessibleName("Collapse 3D segment controls")
        self.panel_toggle.setFixedWidth(24)
        self.panel_toggle.setStyleSheet("QToolButton { color:#dce8f2; background:#1b2936; border:0; border-left:1px solid #2a3b4d; padding:6px 2px; font-size:16px; font-weight:700; } QToolButton:hover { background:#2b4052; }")
        self.panel_toggle.clicked.connect(self._toggle_visibility_panel)
        layout.addWidget(self.panel_toggle)
        layout.addWidget(self.visibility_panel)
        html = Path(__file__).with_name("threejs") / "index.html"
        self.view.loadFinished.connect(self._on_page_loaded)
        self.view.load(QUrl.fromLocalFile(str(html.resolve())))

    def _toggle_visibility_panel(self) -> None:
        expanded = self.visibility_panel.isVisible()
        self.visibility_panel.setVisible(not expanded)
        self.panel_toggle.setText("›" if expanded else "‹")
        action = "Expand" if expanded else "Collapse"
        self.panel_toggle.setToolTip(f"{action} segment controls")
        self.panel_toggle.setAccessibleName(f"{action} 3D segment controls")

    def _on_page_loaded(self, ok: bool) -> None:
        self._page_ready = bool(ok)
        if not ok:
            return
        if self._pending_models:
            self._load_models(self._pending_models)
        if self._pending_crosshair is not None:
            self.set_crosshair_lps(self._pending_crosshair)

    def load_glb(self, payload: bytes, *, color: str = "#d88770") -> None:
        self.load_glbs([(payload, "active", "Active segment", color)])

    def load_glbs(self, assets, *, append: bool = False) -> None:
        """Load surfaces, optionally adding them to the existing scene."""
        cache = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation))
        target_dir = cache / "threejs_preview"
        target_dir.mkdir(parents=True, exist_ok=True)
        models: list[dict[str, object]] = []
        if not append:
            self._assets_by_id.clear()
        for entry in assets:
            payload, stable_id, name, color = entry[:4]
            visible = bool(entry[5]) if len(entry) > 5 else True
            group = str(entry[6]) if len(entry) > 6 else "Soft tissue"
            try:
                opacity = max(0.1, min(1.0, float(entry[7]))) if len(entry) > 7 else 1.0
            except (TypeError, ValueError):
                opacity = 1.0
            if group not in {"Bones", "Soft tissue", "Vessels"}:
                group = "Soft tissue"
            target = target_dir / f"segment-{uuid.uuid4().hex}.glb"
            target.write_bytes(payload)
            self._asset_paths.append(target)
            stable_key = str(stable_id)
            self._assets_by_id[stable_key] = bytes(payload)
            chosen_color = self._segment_color_overrides.get(
                stable_key, self._group_color_overrides.get(group, str(color or "#d88770"))
            )
            models.append({
                "url": QUrl.fromLocalFile(str(target.resolve())).toString(),
                "id": stable_key, "name": str(name), "color": chosen_color,
                "opacity": opacity, "visible": visible, "group": group,
            })
        if append:
            merged = {str(model["id"]): model for model in self._pending_models}
            merged.update({str(model["id"]): model for model in models})
            self._pending_models = list(merged.values())
        else:
            self._pending_models = models
        self._rebuild_visibility_list(self._pending_models)
        if self._page_ready:
            self._load_models(models, append=append)

    def _rebuild_visibility_list(self, models: list[dict[str, object]]) -> None:
        while self.visibility_list.count():
            item = self.visibility_list.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        while self.group_controls.count():
            item = self.group_controls.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._visibility_boxes.clear()
        self._group_boxes.clear()
        self._group_color_buttons.clear()
        self._segment_color_buttons.clear()
        self._models_by_id = {str(model["id"]): model for model in models}
        self.btn_export_all.setEnabled(bool(models))
        visible_group_count = 0
        for group in ("Bones", "Soft tissue", "Vessels"):
            members = [model for model in models if model.get("group") == group]
            group_box = QCheckBox(f"{group}  ·  {len(members)}")
            group_box.setVisible(bool(members))
            visible_group_count += int(bool(members))
            group_box.setChecked(bool(members) and all(bool(model.get("visible", True)) for model in members))
            group_box.setToolTip(f"Show/hide {group.casefold()} surfaces; right-click for category export and opacity")
            group_box.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            group_box.customContextMenuRequested.connect(
                lambda pos, name=group, box=group_box: self._show_group_context_menu(name, box.mapToGlobal(pos))
            )
            group_box.setStyleSheet("QCheckBox { color:#eef4fa; padding:4px 3px; font-weight:600; background:#1b2936; border-radius:4px; } QCheckBox:hover { background:#26394a; } QCheckBox::indicator { width:15px; height:15px; }")
            group_box.toggled.connect(lambda visible, name=group: self._set_group_visible(name, visible))
            group_row = QWidget(self.visibility_panel)
            group_row_layout = QHBoxLayout(group_row)
            group_row_layout.setContentsMargins(0, 0, 0, 0)
            group_row_layout.setSpacing(5)
            group_row_layout.addWidget(group_box, 1)
            group_color = self._group_color_overrides.get(
                group, str(members[0].get("color", "#d88770")) if members else "#64748b"
            )
            color_button = self._make_color_button(
                group_color, f"Set {group} color", lambda checked=False, name=group: self._choose_group_color(name)
            )
            group_row_layout.addWidget(color_button)
            group_row.setVisible(bool(members))
            self.group_controls.addWidget(group_row)
            self._group_boxes[group] = group_box
            self._group_color_buttons[group] = color_button
        self.group_heading.setVisible(visible_group_count > 0)
        self.organ_heading.setVisible(bool(models))
        for model in models:
            key = str(model["id"])
            checkbox = QCheckBox(str(model.get("name", key)))
            checkbox.setToolTip(f"{model.get('name', key)} · {model.get('group', 'Soft tissue')} — right-click for export and opacity")
            checkbox.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            checkbox.customContextMenuRequested.connect(
                lambda pos, segment_id=key, box=checkbox: self._show_segment_context_menu(segment_id, box.mapToGlobal(pos))
            )
            checkbox.setChecked(bool(model.get("visible", True)))
            checkbox.setStyleSheet("QCheckBox { color:#eef4fa; padding:5px 4px; background:transparent; border-radius:4px; } QCheckBox:hover { background:#1b2936; } QCheckBox::indicator { width:15px; height:15px; }")
            checkbox.toggled.connect(lambda visible, segment_id=key: self._set_segment_visible(segment_id, visible))
            organ_row = QWidget(self.visibility_content)
            organ_row_layout = QHBoxLayout(organ_row)
            organ_row_layout.setContentsMargins(0, 0, 0, 0)
            organ_row_layout.setSpacing(5)
            organ_row_layout.addWidget(checkbox, 1)
            color_button = self._make_color_button(
                str(model.get("color", "#d88770")), f"Set {model.get('name', key)} color",
                lambda checked=False, segment_id=key: self._choose_segment_color(segment_id),
            )
            organ_row_layout.addWidget(color_button)
            self.visibility_list.addWidget(organ_row)
            self._visibility_boxes[key] = checkbox
            self._segment_color_buttons[key] = color_button
        self.visibility_list.addStretch(1)

    def _make_color_button(self, color: str, tooltip: str, callback) -> QToolButton:
        button = QToolButton(self.visibility_panel)
        button.setFixedSize(20, 20)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.clicked.connect(callback)
        self._style_color_button(button, color)
        return button

    @staticmethod
    def _style_color_button(button: QToolButton, color: str) -> None:
        safe = QColor(color).name() if QColor(color).isValid() else "#64748b"
        button.setStyleSheet(
            f"QToolButton {{ background:{safe}; border:1px solid #d4e0ea; border-radius:4px; }} "
            f"QToolButton:hover {{ border:2px solid #ffffff; }}"
        )

    def _choose_group_color(self, group: str) -> None:
        members = [model for model in self._models_by_id.values() if model.get("group") == group]
        if not members:
            return
        initial = QColor(self._group_color_overrides.get(group, str(members[0].get("color", "#d88770"))))
        color = QColorDialog.getColor(initial, self, f"Set {group} color")
        if not color.isValid():
            return
        value = color.name()
        self._group_color_overrides[group] = value
        # A group-level choice intentionally resets individual overrides for
        # that group; users can then recolor selected organs one by one.
        for segment_id, model in self._models_by_id.items():
            if model.get("group") == group:
                self._segment_color_overrides.pop(segment_id, None)
                model["color"] = value
                self._set_surface_color(segment_id, value)
                button = self._segment_color_buttons.get(segment_id)
                if button is not None:
                    self._style_color_button(button, value)
        button = self._group_color_buttons.get(group)
        if button is not None:
            self._style_color_button(button, value)

    def _choose_segment_color(self, segment_id: str) -> None:
        model = self._models_by_id.get(segment_id)
        if model is None:
            return
        initial = QColor(self._segment_color_overrides.get(segment_id, str(model.get("color", "#d88770"))))
        color = QColorDialog.getColor(initial, self, f"Set {model.get('name', 'organ')} color")
        if not color.isValid():
            return
        value = color.name()
        self._segment_color_overrides[segment_id] = value
        model["color"] = value
        self._set_surface_color(segment_id, value)
        button = self._segment_color_buttons.get(segment_id)
        if button is not None:
            self._style_color_button(button, value)

    def _set_surface_color(self, segment_id: str, color: str) -> None:
        if self._page_ready:
            model = self._models_by_id.get(str(segment_id), {})
            try:
                opacity = max(0.1, min(1.0, float(model.get("opacity", 1.0))))
            except (TypeError, ValueError):
                opacity = 1.0
            self.view.page().runJavaScript(
                f"window.medviewSetStyle({json.dumps(str(segment_id))},{json.dumps(str(color))},{opacity!r});"
            )

    def _on_canvas_opacity_changed(self, segment_id: str, opacity: float) -> None:
        model = self._models_by_id.get(str(segment_id))
        if model is not None:
            model["opacity"] = max(0.1, min(1.0, float(opacity)))

    def _set_surface_opacity(self, segment_id: str, opacity: float) -> None:
        model = self._models_by_id.get(str(segment_id))
        if model is None:
            return
        alpha = max(0.1, min(1.0, float(opacity)))
        model["opacity"] = alpha
        if self._page_ready:
            self.view.page().runJavaScript(
                f"window.medviewSetOpacity({json.dumps(str(segment_id))},{alpha!r});"
            )

    def _adjust_surface_opacity(self, segment_ids: list[str], title: str) -> None:
        members = [self._models_by_id[key] for key in segment_ids if key in self._models_by_id]
        if not members:
            return
        mean_alpha = sum(float(model.get("opacity", 1.0)) for model in members) / len(members)
        value, accepted = QInputDialog.getInt(
            self, title, "Surface opacity (lower is more transparent):", int(round(mean_alpha * 100)), 10, 100, 5,
        )
        if not accepted:
            return
        alpha = value / 100.0
        for model in members:
            self._set_surface_opacity(str(model["id"]), alpha)

    def _show_segment_context_menu(self, segment_id: str, global_pos) -> None:
        model = self._models_by_id.get(str(segment_id))
        if model is None:
            return
        menu = QMenu(self)
        export_action = menu.addAction("Export this structure as GLB…")
        opacity_action = menu.addAction("Adjust opacity…")
        chosen = menu.exec(global_pos)
        if chosen is export_action:
            self._export_glb_components([str(segment_id)])
        elif chosen is opacity_action:
            self._adjust_surface_opacity([str(segment_id)], f"Opacity · {model.get('name', segment_id)}")

    def _show_group_context_menu(self, group: str, global_pos) -> None:
        ids = [key for key, model in self._models_by_id.items() if model.get("group") == group]
        if not ids:
            return
        menu = QMenu(self)
        export_action = menu.addAction(f"Export {group} category as GLB…")
        opacity_action = menu.addAction("Adjust category opacity…")
        chosen = menu.exec(global_pos)
        if chosen is export_action:
            self._export_glb_components(ids, suggested_name=f"medview_{group.casefold().replace(' ', '_')}.glb")
        elif chosen is opacity_action:
            self._adjust_surface_opacity(ids, f"Opacity · {group}")

    def _export_glb_components(self, segment_ids: list[str], suggested_name: str = "medview_model.glb") -> None:
        components = []
        for segment_id in segment_ids:
            model = self._models_by_id.get(str(segment_id))
            payload = self._assets_by_id.get(str(segment_id))
            if model is None or payload is None:
                continue
            components.append({
                "name": str(model.get("name", segment_id)),
                "payload": payload,
                "color": str(model.get("color", "#d88770")),
                "opacity": float(model.get("opacity", 1.0)),
            })
        if not components:
            QMessageBox.information(self, "Export GLB", "There are no loaded surfaces to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3D surfaces as GLB", suggested_name, "glTF Binary (*.glb)"
        )
        if not path:
            return
        if not path.lower().endswith(".glb"):
            path += ".glb"
        try:
            from .glb_export import assemble_glb
            Path(path).write_bytes(assemble_glb(components))
        except Exception as exc:
            QMessageBox.warning(self, "GLB export failed", str(exc))
            return
        QMessageBox.information(
            self, "GLB exported",
            f"Exported {len(components)} separately named component(s) to:\\n{path}",
        )

    def _set_segment_visible(self, segment_id: str, visible: bool) -> None:
        if self._updating_visibility:
            return
        model = self._models_by_id.get(str(segment_id))
        if model is not None:
            model["visible"] = bool(visible)
            self._sync_group_checkbox(str(model.get("group", "Soft tissue")))
        if self._page_ready:
            self.view.page().runJavaScript(
                f"window.medviewSetVisible({json.dumps(str(segment_id))},{str(bool(visible)).lower()});"
            )

    def _set_group_visible(self, group: str, visible: bool) -> None:
        self._updating_visibility = True
        try:
            for key, model in self._models_by_id.items():
                if model.get("group") == group:
                    model["visible"] = bool(visible)
                    checkbox = self._visibility_boxes.get(key)
                    if checkbox is not None:
                        checkbox.setChecked(bool(visible))
        finally:
            self._updating_visibility = False
        for key, model in self._models_by_id.items():
            if model.get("group") == group:
                self._set_segment_visible(key, visible)

    def _sync_group_checkbox(self, group: str) -> None:
        checkbox = self._group_boxes.get(group)
        if checkbox is None:
            return
        members = [model for model in self._models_by_id.values() if model.get("group") == group]
        all_visible = bool(members) and all(bool(model.get("visible", True)) for model in members)
        checkbox.blockSignals(True)
        checkbox.setChecked(all_visible)
        checkbox.blockSignals(False)

    def _load_models(self, models: list[dict[str, object]], *, append: bool = False) -> None:
        self.view.page().runJavaScript(
            f"window.medviewLoadModels({json.dumps(models)},{str(bool(append)).lower()});"
        )

    def set_crosshair_lps(self, point_lps) -> None:
        try:
            x, y, z = (float(value) for value in point_lps)
        except Exception:
            return
        self._pending_crosshair = (x, y, z)
        if not self._page_ready:
            return
        sx, sy, sz = (float(value) for value in lps_to_three_scene((x, y, z)))
        lps = json.dumps([x, y, z])
        self.view.page().runJavaScript(
            f"if(window.medviewSetCrosshair) window.medviewSetCrosshair({sx!r},{sy!r},{sz!r},{lps});"
        )

    def closeEvent(self, event) -> None:
        for path in self._asset_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._asset_paths.clear()
        super().closeEvent(event)


class ThreeJSSurfaceDialog(QDialog):
    """Optional standalone wrapper around the same plain surface viewport."""

    pointPickedLPS = Signal(float, float, float)
    toggleMaximizeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("3D Surface Preview — MedView")
        self.resize(980, 740)
        self.pane = ThreeJSSurfacePane(self)
        self.pane.pointPickedLPS.connect(self.pointPickedLPS)
        self.pane.toggleMaximizeRequested.connect(self.toggleMaximizeRequested)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pane)

    def load_glb(self, *args, **kwargs):
        self.pane.load_glb(*args, **kwargs)

    def load_glbs(self, *args, **kwargs):
        self.pane.load_glbs(*args, **kwargs)

    def set_crosshair_lps(self, *args, **kwargs):
        self.pane.set_crosshair_lps(*args, **kwargs)
