"""Screen-fitted standalone 3D model popup for segmentation surfaces."""
from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMainWindow

from ..volume_preparation import PreparedVolume
from .volume_view import VolumeViewWidget


class Standalone3DPopup(QMainWindow):
    """A dedicated, screen-fitted 3D window for the current segmentation.

    The view uses VTK when Qt can provide a usable OpenGL context and otherwise
    falls back to the independent NumPy/Qt renderer. Unlike the four-panel
    slicer, this popup gives the 3D view the full client area. The CT volume
    starts hidden so the colored segmentation is immediately easy to see; the
    user can turn the volume on in the view bar.
    """

    def __init__(
        self,
        prepared_volume: PreparedVolume,
        *,
        mask_volume: np.ndarray | None = None,
        label_volume: np.ndarray | None = None,
        segment_styles: list[dict[str, Any]] | None = None,
        mask_color="#3296ff",
        mask_opacity: float = 0.75,
        mask_visible: bool = True,
        title: str = "3D Model — MedView",
    ):
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._closing = False
        self._fit_scheduled = False
        self._camera_fitted_to_model = False
        self._prepared = prepared_volume
        self._mask = None if mask_volume is None else np.asarray(mask_volume)
        self._labels = None if label_volume is None else np.asarray(label_volume)
        self._styles = [dict(style) for style in (segment_styles or ())]
        self._mask_color = mask_color
        self._mask_opacity = float(np.clip(mask_opacity, 0.0, 1.0))
        self._mask_visible = bool(mask_visible)

        self.volume_view = VolumeViewWidget(self)
        self.setCentralWidget(self.volume_view)
        self.volume_view.chk_volume.setChecked(False)
        self.volume_view.chk_mask.setChecked(self._mask_visible)
        self.volume_view.statusMessage.connect(self._show_status)
        self.volume_view.volumeReady.connect(self._queue_surface_update)
        self.volume_view.maskSurfaceReady.connect(self._on_mask_surface_ready)
        self.volume_view.segmentSurfacesReady.connect(self._on_segment_surfaces_ready)
        self.statusBar().showMessage("Preparing the standalone 3D view…")

        geometry = prepared_volume.geometry
        spacing_xyz = (
            float(prepared_volume.spacing_col),
            float(prepared_volume.spacing_row),
            float(prepared_volume.spacing_slice),
        )
        origin_xyz = tuple(float(value) for value in np.asarray(geometry.origin).reshape(3))
        direction_xyz = geometry.direction_matrix_xyz
        modality = str(getattr(prepared_volume.images[0], "modality", "CT")) if prepared_volume.images else "CT"
        self._spacing_xyz = spacing_xyz
        self._origin_xyz = origin_xyz
        self._direction_xyz = direction_xyz
        self.volume_view.set_volume_async(
            prepared_volume.volume,
            spacing_xyz=spacing_xyz,
            modality=modality,
            scalar_range=(float(prepared_volume.min_value), float(prepared_volume.max_value)),
            origin_xyz=origin_xyz,
            direction_xyz=direction_xyz,
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._fit_scheduled:
            self._fit_scheduled = True
            QTimer.singleShot(0, self._fit_to_available_screen)

    def _fit_to_available_screen(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        width = max(1, int(available.width() * 0.90))
        height = max(1, int(available.height() * 0.88))
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + (available.height() - height) // 2,
        )

    def _show_status(self, message: str) -> None:
        if not self._closing:
            self.statusBar().showMessage(str(message))

    def _queue_surface_update(self) -> None:
        if self._closing or not self.volume_view.has_volume():
            return
        if self._labels is not None and self._styles:
            self.volume_view.set_segment_surfaces_async(
                self._labels,
                self._styles,
                spacing_xyz=self._spacing_xyz,
                snapshot_in_worker=True,
                origin_xyz=self._origin_xyz,
                direction_xyz=self._direction_xyz,
            )
            return
        if self._queue_active_mask_surface():
            return
        self._show_status("No segmentation mask or labeled structure was supplied.")

    def _queue_active_mask_surface(self) -> bool:
        if self._mask is None or not self._mask_visible:
            return False
        color = self._mask_color
        if isinstance(color, str) and color.startswith("#") and len(color) == 7:
            color = tuple(int(color[index:index + 2], 16) / 255.0 for index in (1, 3, 5))
        elif hasattr(color, "red"):
            color = (color.redF(), color.greenF(), color.blueF())
        self.volume_view.set_mask_surface_async(
            self._mask,
            spacing_xyz=self._spacing_xyz,
            color=color,
            opacity=self._mask_opacity,
            snapshot_in_worker=True,
            origin_xyz=self._origin_xyz,
            direction_xyz=self._direction_xyz,
        )
        return True

    def update_segmentation(
        self,
        *,
        mask_volume: np.ndarray | None,
        label_volume: np.ndarray | None,
        segment_styles: list[dict[str, Any]] | None,
        mask_color="#3296ff",
        mask_opacity: float = 0.75,
        mask_visible: bool = True,
    ) -> None:
        """Refresh surfaces after edits in the segmentation workspace."""
        if self._closing:
            return
        self._mask = None if mask_volume is None else np.asarray(mask_volume)
        self._labels = None if label_volume is None else np.asarray(label_volume)
        self._styles = [dict(style) for style in (segment_styles or ())]
        self._mask_color = mask_color
        self._mask_opacity = float(np.clip(mask_opacity, 0.0, 1.0))
        self._mask_visible = bool(mask_visible)
        self.volume_view.chk_mask.setChecked(self._mask_visible)
        if self.volume_view.has_volume():
            self._queue_surface_update()

    def _fit_camera_to_model_once(self, voxel_count: int) -> None:
        if (
            self._closing
            or self._camera_fitted_to_model
            or int(voxel_count) <= 0
            or not self.volume_view.chk_mask.isChecked()
        ):
            return
        self._camera_fitted_to_model = True
        self.volume_view.reset_camera()

    def _on_mask_surface_ready(self, voxels: int) -> None:
        if not self._closing:
            self._fit_camera_to_model_once(voxels)
            self._show_status(f"3D mask surface ready · {int(voxels):,} voxels")

    def _on_segment_surfaces_ready(self, segment_count: int, voxels: int) -> None:
        if self._closing:
            return
        if int(segment_count) == 0 and self._queue_active_mask_surface():
            self._show_status("No labeled surfaces found; showing the active mask instead.")
            return
        self._fit_camera_to_model_once(voxels)
        self._show_status(
            f"3D model ready · {int(segment_count)} visible structure(s), "
            f"{int(voxels):,} voxels"
        )

    def shutdown_background(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.volume_view.shutdown_background()

    def closeEvent(self, event) -> None:
        self.shutdown_background()
        super().closeEvent(event)
