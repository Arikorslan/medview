"""Segmentation workspace with 2D MPR and TotalSegmentator support."""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .. import notifications
from .. import icons as app_icons
from ..dicom_loader import DicomImage
from ..localization import LocalizationStore
from ..segmentation_model import SegmentationModel, export_labelmap_nifti_like_npz
from ..volume_preparation import PreparedVolume, prepare_series_volume
from .mpr_dialog import _normalize_to_u8
from .resizable_views import ResizableViews
from .view_overlay import ImageOverlay, style_image_labels

ROTATION_BEHAVIOR_ASK = "ask"
ROTATION_BEHAVIOR_KEEP = "keep"
ROTATION_BEHAVIOR_PHYSICAL = "physical"
_ROTATION_BEHAVIORS = {
    ROTATION_BEHAVIOR_ASK,
    ROTATION_BEHAVIOR_KEEP,
    ROTATION_BEHAVIOR_PHYSICAL,
}


def _display_segment_name(name: str) -> str:
    """Humanize machine-style segment names without altering mixed-case names."""
    text = " ".join(str(name or "").replace("_", " ").replace("-", " ").split())
    if text and text == text.lower():
        return text.title()
    return text


def _is_generic_segment_name(name: str, label: int) -> bool:
    """Whether a name is only the auto-generated Segment N placeholder."""
    text = _display_segment_name(name).casefold()
    return text in {"", f"segment {int(label)}".casefold()}


try:
    from scipy import ndimage as ndi
    from skimage import measure, morphology
    _SKIMAGE_OK = True
except Exception:
    ndi = None
    measure = None
    morphology = None
    _SKIMAGE_OK = False


# ---------------------------------------------------------------------------
# Undo-history snapshot storage
#
# Snapshots used to hold uncompressed full-volume copies. A 512x512x300 CT
# label volume is ~78 MB, so 30 snapshots could exceed 2 GB. Snapshots are now
# stored compressed (zlib, lossless): small arrays stay raw, larger ones are
# compressed and unpacked transparently on restore.
# ---------------------------------------------------------------------------

_HISTORY_COMPRESS_THRESHOLD = 1_048_576  # bytes; below this, keep arrays raw


def _medview_version() -> str:
    """Application version recorded in segment provenance."""
    try:
        from .. import __version__
        return str(__version__)
    except Exception:
        return "0.2.0"


def _remove_temp_dir(path) -> None:
    """Best-effort recursive delete of an AI export temp directory.

    The AI hand-off writes a copy of the patient volume to a per-run temp
    directory; these copies must not be left behind after the job ends.
    """
    try:
        import shutil
        p = str(path or "").strip()
        if p and Path(p).exists():
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


def _pack_history_array(arr) -> dict:
    """Return an opaque, usually-compressed snapshot payload for ``arr``."""
    a = np.array(arr, copy=True, order='C')
    raw = a.tobytes()
    if len(raw) < _HISTORY_COMPRESS_THRESHOLD:
        return {'raw': a}
    import zlib
    return {'z': zlib.compress(raw, 1), 'shape': tuple(int(v) for v in a.shape), 'dtype': str(a.dtype)}


def _pack_history_array_background(arr, progress=None, *, copy_source: bool = True, label: str = "undo data") -> dict:
    """Copy and losslessly compress an array in cancellable worker-sized chunks."""
    import zlib

    source = np.asarray(arr)
    chunk_bytes = 8 * 1024 * 1024
    elements_per_chunk = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
    copy_chunks = max(1, (int(source.size) + elements_per_chunk - 1) // elements_per_chunk)
    if copy_source:
        packed_array = np.empty(source.shape, dtype=source.dtype, order="C")
        completed = 0
        for start in range(0, int(source.size), elements_per_chunk):
            stop = min(int(source.size), start + elements_per_chunk)
            if progress:
                progress(completed, copy_chunks, f"Copying {label}...")
            packed_array.flat[start:stop] = source.flat[start:stop]
            completed += 1
    else:
        packed_array = np.ascontiguousarray(source)
        completed = 0

    if packed_array.nbytes < _HISTORY_COMPRESS_THRESHOLD:
        if progress:
            progress(copy_chunks, copy_chunks, f"Undo snapshot ready ({label}).")
        return {"raw": packed_array}

    byte_view = memoryview(packed_array).cast("B")
    compress_chunks = max(1, (packed_array.nbytes + chunk_bytes - 1) // chunk_bytes)
    total = copy_chunks + compress_chunks if copy_source else compress_chunks
    offset = copy_chunks if copy_source else 0
    compressor = zlib.compressobj(1)
    chunks = []
    for index, start in enumerate(range(0, packed_array.nbytes, chunk_bytes)):
        stop = min(packed_array.nbytes, start + chunk_bytes)
        if progress:
            progress(offset + index, total, f"Compressing {label} history...")
        chunks.append(compressor.compress(byte_view[start:stop]))
    chunks.append(compressor.flush())
    payload = b"".join(chunks)
    if progress:
        progress(total, total, f"Undo snapshot ready ({label}).")
    return {
        "z": payload,
        "shape": tuple(int(value) for value in packed_array.shape),
        "dtype": str(packed_array.dtype),
    }


def _copy_array_background(arr, progress=None, *, label: str = "array") -> np.ndarray:
    """Create a C-order array snapshot in bounded chunks on a worker thread."""
    source = np.asarray(arr)
    destination = np.empty(source.shape, dtype=source.dtype, order="C")
    chunk_bytes = 8 * 1024 * 1024
    elements_per_chunk = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
    chunks = max(1, (int(source.size) + elements_per_chunk - 1) // elements_per_chunk)
    completed = 0
    for start in range(0, int(source.size), elements_per_chunk):
        stop = min(int(source.size), start + elements_per_chunk)
        if progress:
            progress(completed, chunks, f"Copying {label}...")
        destination.flat[start:stop] = source.flat[start:stop]
        completed += 1
    if progress:
        progress(chunks, chunks, f"Snapshot ready ({label}).")
    return destination


def _label_mask_background(labels, label: int, progress=None, *, description: str = "active segment") -> np.ndarray:
    """Build a uint8 label mask in cancellable bounded chunks on a worker."""
    source = np.asarray(labels)
    result = np.empty(source.shape, dtype=np.uint8)
    chunk_bytes = 8 * 1024 * 1024
    elements = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
    total = max(1, (int(source.size) + elements - 1) // elements)
    for index, start in enumerate(range(0, int(source.size), elements), start=1):
        stop = min(int(source.size), start + elements)
        result.flat[start:stop] = source.flat[start:stop] == int(label)
        if progress:
            progress(index, total, f"Building {description} mask...")
    return result


def _labels_from_mask_background(mask, label: int, progress=None, *, description: str = "label volume") -> np.ndarray:
    """Expand a binary mask to one segment label in cancellable chunks."""
    source = np.asarray(mask)
    result = np.empty(source.shape, dtype=np.int32)
    chunk_bytes = 8 * 1024 * 1024
    elements = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
    total = max(1, (int(source.size) + elements - 1) // elements)
    for index, start in enumerate(range(0, int(source.size), elements), start=1):
        stop = min(int(source.size), start + elements)
        result.flat[start:stop] = np.where(source.flat[start:stop] > 0, int(label), 0)
        if progress:
            progress(index, total, f"Preparing {description}...")
    return result


def _summarize_label_volume_background(labels, progress=None):
    """Return nonzero count, label IDs, and integer median centroid off-thread."""
    source = np.asarray(labels)
    if source.ndim != 3:
        raise ValueError(f"Expected a 3D label volume, got shape {source.shape}")
    elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
    total = max(1, (int(source.size) + elements - 1) // elements)
    count = 0
    labels_seen = set()
    for index, start in enumerate(range(0, int(source.size), elements), start=1):
        stop = min(int(source.size), start + elements)
        block = source.flat[start:stop]
        count += int(np.count_nonzero(block))
        labels_seen.update(int(value) for value in np.unique(block) if int(value) != 0)
        if progress:
            progress(index, total, f"Summarizing labels ({index}/{total})...")
    centroid = None
    if count:
        nonzero = source > 0
        histograms = (
            np.count_nonzero(nonzero, axis=(1, 2)),
            np.count_nonzero(nonzero, axis=(0, 2)),
            np.count_nonzero(nonzero, axis=(0, 1)),
        )

        def median_bin(histogram):
            cumulative = np.cumsum(histogram, dtype=np.int64)
            lower_rank = (count - 1) // 2 + 1
            upper_rank = count // 2 + 1
            lower = int(np.searchsorted(cumulative, lower_rank, side="left"))
            upper = int(np.searchsorted(cumulative, upper_rank, side="left"))
            return int((lower + upper) // 2)

        centroid = tuple(median_bin(histogram) for histogram in histograms)
    return {"count": count, "labels": tuple(sorted(labels_seen)), "centroid_zyx": centroid}


def _unpack_history_array(obj):
    """Inverse of :func:`_pack_history_array`; also accepts plain arrays/dicts."""
    if isinstance(obj, dict):
        if 'raw' in obj:
            return np.asarray(obj['raw'])
        if 'z' in obj:
            import zlib
            raw = zlib.decompress(obj['z'])
            return np.frombuffer(raw, dtype=np.dtype(str(obj.get('dtype') or 'uint8'))).reshape(tuple(obj['shape'])).copy()
    return np.asarray(obj)


def _history_snapshot_nbytes(snap) -> int:
    """Memory held by a history snapshot (compressed payload bytes)."""
    total = 0
    try:
        if isinstance(snap, dict):
            for key in ('mask', 'labels', 'indices'):
                v = snap.get(key)
                if isinstance(v, dict):
                    if 'z' in v:
                        total += len(v['z'])
                    elif 'raw' in v:
                        total += int(np.asarray(v['raw']).nbytes)
                elif isinstance(v, np.ndarray):
                    total += int(v.nbytes)
        elif isinstance(snap, np.ndarray):
            total += int(snap.nbytes)
    except Exception:
        pass
    return total


def _label_counts_for_summary(labels: np.ndarray) -> list[tuple[int, int]]:
    """Count non-background labels; call from workers for large arrays."""
    unique, counts = np.unique(np.asarray(labels), return_counts=True)
    return [
        (int(value), int(count))
        for value, count in zip(unique.tolist(), counts.tolist(), strict=True)
        if int(value) != 0
    ]


class _CollapsibleSection(QWidget):
    """Small collapsible section with a header toggle and content area."""

    def __init__(self, title: str, parent=None, expanded: bool = True):
        super().__init__(parent)
        self._toggle = QToolButton(self)
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(expanded)
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self._toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._toggle.setStyleSheet(
            "QToolButton { border: 1px solid #999999; border-radius: 4px; font-weight: 600; padding: 6px 8px; text-align: left; }"
            "QToolButton:hover { background: rgba(127,127,127,0.08); }"
        )
        self._toggle.toggled.connect(self._on_toggled)

        self._content = QWidget(self)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 6, 8, 8)
        self._content_layout.setSpacing(6)
        self._content.setVisible(expanded)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._toggle)
        layout.addWidget(self._content)

    def _on_toggled(self, checked: bool):
        self._toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._content.setVisible(bool(checked))

    def content_layout(self):
        return self._content_layout

    def content_widget(self):
        return self._content


class _AIWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self):
        try:
            result = self._fn(*self._args, **self._kwargs)
            if not isinstance(result, dict):
                result = {"result": result}
            self.finished.emit(result)
        except Exception as e:
            self.failed.emit(str(e))


def _expected_engine_version() -> str:
    """Engine version this build expects the AI service to report.

    Returns "" when the shared protocol package is unavailable, in which case no
    staleness check is performed.
    """
    try:
        from shared.ai_protocol.version import ENGINE_VERSION

        return str(ENGINE_VERSION)
    except Exception:
        return ""


class _MaskSliceView(QWidget):
    """Slice view that can display an image + mask overlay and accept seed clicks."""

    seedPicked = Signal(int, int)  # x, y in source coords
    doubleClicked = Signal()
    mousePressed = Signal(int, int)
    mouseReleased = Signal()

    def __init__(self, title: str, color: QColor, parent=None):
        super().__init__(parent)
        self._color = color
        self._pixmap = None
        self._image_size = (0, 0)
        self._display_rect = None
        self._dragging = False
        self._mode = "seed"  # seed | paint | erase
        self._view_rotation = 0  # 0/90/180/270
        self._view_flip_h = False
        self._view_flip_v = False
        self._context_menu_open = False
        self._context_menu_last_close = 0.0
        # Per-view cine playback (driven from the right-click context menu).
        self._cine_timer = None
        self._cine_playing = False
        self._cine_fps = 10
        self._zoom_factor = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._panning = False
        self._pan_last = None
        self._hover_img_point = None  # (x,y) in original image coords
        self._transformed_image_size = (1, 1)
        self._scaled_base_cache = None
        # Manual width/height size factors (1.0 = fitted size) for correcting
        # the displayed aspect ratio of derived / rescaled views.
        self._size_w = 1.0
        self._size_h = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 220)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        layout.addWidget(self.image_label, 1)
        self.title_label = QLabel(title)
        self.hint_label = QLabel("Click: seed · Double-click: maximize")
        self.info_label = QLabel("")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self._overlay = ImageOverlay(self, has_slider=True)

    def _view_transform_params(self):
        # returns (rotation_deg, flip_h, flip_v)
        return (int(getattr(self, '_view_rotation', 0)) % 360,
                bool(getattr(self, '_view_flip_h', False)),
                bool(getattr(self, '_view_flip_v', False)))

    def _transformed_pixmap_and_crosshair(self, pixmap: QPixmap, crosshair_x=None, crosshair_y=None):
        rot, flip_h, flip_v = self._view_transform_params()
        img = pixmap.toImage()
        w, h = img.width(), img.height()
        cx2, cy2 = crosshair_x, crosshair_y

        # Flips first
        if flip_h or flip_v:
            img = img.mirrored(flip_h, flip_v)
            if cx2 is not None and cy2 is not None:
                if flip_h:
                    cx2 = (w - 1) - float(cx2)
                if flip_v:
                    cy2 = (h - 1) - float(cy2)

        # Rotation (Qt positive = clockwise on screen)
        rot = rot % 360
        if rot == 90:
            img = img.transformed(QTransform().rotate(90), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = (h - 1 - float(cy2)), float(cx2)
        elif rot == 180:
            img = img.transformed(QTransform().rotate(180), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = (w - 1 - float(cx2)), (h - 1 - float(cy2))
        elif rot == 270:
            img = img.transformed(QTransform().rotate(270), Qt.TransformationMode.SmoothTransformation)
            if cx2 is not None and cy2 is not None:
                cx2, cy2 = float(cy2), (w - 1 - float(cx2))

        return QPixmap.fromImage(img), cx2, cy2

    def _inverse_transform_image_point(self, x: float, y: float, w: int, h: int):
        # x,y are in transformed-image coordinates (before scaling to widget)
        rot, flip_h, flip_v = self._view_transform_params()
        # inverse rotation
        rx, ry = float(x), float(y)
        # Determine transformed size for inverse
        if rot % 360 in (90, 270):
            tw, th = h, w
        else:
            tw, th = w, h
        # Clamp to transformed bounds
        rx = max(0.0, min(tw - 1.0, rx))
        ry = max(0.0, min(th - 1.0, ry))
        if rot % 360 == 90:
            # forward: (x,y) -> (rh-1-y, x) with rw=rh_old? easier inverse:
            # inverse of 90 cw: 270 cw
            ox = ry
            oy = (tw - 1 - rx)
        elif rot % 360 == 180:
            ox = (tw - 1 - rx)
            oy = (th - 1 - ry)
        elif rot % 360 == 270:
            ox = (th - 1 - ry)
            oy = rx
        else:
            ox, oy = rx, ry
        # inverse flips (applied after flips in forward)
        if flip_h:
            ox = (w - 1) - ox
        if flip_v:
            oy = (h - 1) - oy
        ox = int(round(max(0, min(w - 1, ox))))
        oy = int(round(max(0, min(h - 1, oy))))
        return ox, oy

    def set_mode(self, mode: str) -> None:
        self._mode = mode

    def set_image(self, qimg: QImage, crosshair_x=None, crosshair_y=None, info="") -> None:
        # qimg is the complete base-image + segmentation-overlay composite.
        # Keep it as one pixmap so resize/fit/zoom/rotation applies the same
        # transform to both layers, regardless of each pane's pixel dimensions.
        self._image_size = (qimg.width(), qimg.height())
        self._pixmap = QPixmap.fromImage(qimg)
        self.info_label.setText(info)
        self._crosshair_x = crosshair_x
        self._crosshair_y = crosshair_y
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self):
        if not self._pixmap or self._pixmap.isNull():
            self.image_label.clear()
            self._display_rect = None
            return
        # Cache the expensive transformed/scaled image. Cursor, crosshair
        # annotations and panning can then repaint without resampling the CT.
        target = self.image_label.size()
        if target.width() <= 1 or target.height() <= 1:
            return
        zf = max(0.2, min(10.0, float(getattr(self, '_zoom_factor', 1.0))))
        size_w = max(0.25, min(4.0, float(getattr(self, '_size_w', 1.0) or 1.0)))
        size_h = max(0.25, min(4.0, float(getattr(self, '_size_h', 1.0) or 1.0)))
        key = (self._pixmap.cacheKey(), target.width(), target.height(),
               self._view_transform_params(), self._crosshair_x, self._crosshair_y,
               zf, size_w, size_h)
        cached = self._scaled_base_cache
        if cached is not None and cached[0] == key:
            _, pm, cx_t, cy_t, scaled = cached
        else:
            pm, cx_t, cy_t = self._transformed_pixmap_and_crosshair(
                self._pixmap, self._crosshair_x, self._crosshair_y)
            base = pm.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
            sw = max(1, int(round(base.width() * zf * size_w)))
            sh = max(1, int(round(base.height() * zf * size_h)))
            if sw == base.width() and sh == base.height():
                scaled = base
            else:
                scaled = pm.scaled(sw, sh, Qt.AspectRatioMode.IgnoreAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
            self._scaled_base_cache = (key, pm, cx_t, cy_t, scaled)

        # Clamp pan so image doesn't get lost.
        max_pan_x = max(0, (scaled.width() - target.width()) // 2 + 80)
        max_pan_y = max(0, (scaled.height() - target.height()) // 2 + 80)
        self._pan_x = max(-max_pan_x, min(max_pan_x, int(getattr(self, '_pan_x', 0))))
        self._pan_y = max(-max_pan_y, min(max_pan_y, int(getattr(self, '_pan_y', 0))))

        xoff = (self.image_label.width() - scaled.width()) // 2 + self._pan_x
        yoff = (self.image_label.height() - scaled.height()) // 2 + self._pan_y
        self._display_rect = (xoff, yoff, scaled.width(), scaled.height())
        # Store transformed image size for coordinate mapping.
        self._transformed_image_size = (pm.width(), pm.height())

        sx = (scaled.width() / pm.width()) if pm.width() > 0 else 1.0
        sy = (scaled.height() / pm.height()) if pm.height() > 0 else 1.0
        has_crosshair = (cx_t is not None and cy_t is not None and pm.width() > 0 and pm.height() > 0)
        dlg = getattr(self, '_dialog', None)
        try:
            mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
        except Exception:
            mode_text = ''
        has_brush_cursor = ('Brush' in mode_text and getattr(self, '_hover_img_point', None) is not None)
        # Check for measurements on this view/slice.
        has_measurements = False
        plane = getattr(self, '_plane', None)
        slice_idx = int(self.slider.value()) if hasattr(self, 'slider') else None
        try:
            if dlg is not None and plane is not None and slice_idx is not None:
                ms = list(getattr(dlg, '_measurements', []) or [])
                am = getattr(dlg, '_active_measurement', None)
                if am is not None:
                    ms = ms + [am]
                has_measurements = any(isinstance(m, dict) and m.get('plane') == plane and int(m.get('slice', -999999)) == int(slice_idx) for m in ms)
        except Exception:
            has_measurements = False

        if (has_crosshair or has_measurements or has_brush_cursor) and pm.width() > 0 and pm.height() > 0:
            painted = QPixmap(scaled)
            p = QPainter(painted)

            if has_crosshair:
                cx = int(cx_t * sx)
                cy = int(cy_t * sy)
                pen = QPen(self._color)
                pen.setWidth(1)
                p.setPen(pen)
                p.drawLine(0, cy, painted.width(), cy)
                p.drawLine(cx, 0, cx, painted.height())

            # Draw measurements (length/angle/rect/ellipse) for this view/slice.
            try:
                if has_measurements and dlg is not None and plane is not None and slice_idx is not None:
                    ms = list(getattr(dlg, '_measurements', []) or [])
                    am = getattr(dlg, '_active_measurement', None)
                    if am is not None:
                        ms = ms + [am]
                    w0, h0 = self._image_size
                    rot, flip_h, flip_v = self._view_transform_params()

                    def _to_disp(pt):
                        px, py = float(pt[0]), float(pt[1])
                        # Apply same point transform as crosshair (without re-transforming pixmap).
                        if flip_h:
                            px = (w0 - 1) - px
                        if flip_v:
                            py = (h0 - 1) - py
                        if rot == 90:
                            tx, ty = (h0 - 1 - py), px
                        elif rot == 180:
                            tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                        elif rot == 270:
                            tx, ty = py, (w0 - 1 - px)
                        else:
                            tx, ty = px, py
                        return (int(tx * sx), int(ty * sy))

                    for m in ms:
                        if not isinstance(m, dict):
                            continue
                        if m.get('plane') != plane or int(m.get('slice', -999999)) != int(slice_idx):
                            continue
                        pts = m.get('points', [])
                        mtype = m.get('type')
                        pen_m = QPen(QColor(255, 220, 80))
                        pen_m.setWidth(2)
                        p.setPen(pen_m)
                        if mtype == 'length' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                p.drawLine(p1[0], p1[1], p2[0], p2[1])
                                # label in patient millimetres (calibrated from spacing)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    dx = (pts[1][0] - pts[0][0]); dy = (pts[1][1] - pts[0][1])
                                    txt = f"{(dx * dx + dy * dy) ** 0.5:.1f}px"
                                p.drawText((p1[0] + p2[0]) // 2 + 4, (p1[1] + p2[1]) // 2 - 4, txt)
                        elif mtype == 'rect' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
                                x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
                                p.drawRect(x1, y1, x2 - x1, y2 - y1)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    wpx = abs(pts[1][0] - pts[0][0]); hpx = abs(pts[1][1] - pts[0][1])
                                    txt = f"{wpx:.0f}x{hpx:.0f}px"
                                p.drawText(x1 + 3, max(12, y1 - 4), txt)
                        elif mtype == 'ellipse' and len(pts) >= 2:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1])
                            if p1 and p2:
                                x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
                                x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
                                p.drawEllipse(x1, y1, x2 - x1, y2 - y1)
                                try:
                                    txt = dlg._measurement_text(m, compact=True)
                                except Exception:
                                    wpx = abs(pts[1][0] - pts[0][0]); hpx = abs(pts[1][1] - pts[0][1])
                                    txt = f"{wpx:.0f}x{hpx:.0f}px"
                                p.drawText(x1 + 3, max(12, y1 - 4), txt)
                        elif mtype == 'angle' and len(pts) >= 3:
                            p1 = _to_disp(pts[0]); p2 = _to_disp(pts[1]); p3 = _to_disp(pts[2])
                            if p1 and p2 and p3:
                                p.drawLine(p1[0], p1[1], p2[0], p2[1])
                                p.drawLine(p2[0], p2[1], p3[0], p3[1])
                                # angle at p2
                                import math
                                a1 = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                                a2 = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]))
                                ang = abs(a2 - a1)
                                if ang > 180:
                                    ang = 360 - ang
                                p.drawText(p2[0] + 6, p2[1] - 6, f"{ang:.1f}°")
            except Exception:
                pass

            # Slice labels overlay (DB-backed point annotations)
            try:
                if dlg is not None and bool(getattr(dlg, '_show_slice_labels', False)) and plane is not None and slice_idx is not None:
                    labels = dlg._labels_for_view(plane, slice_idx)
                    if labels:
                        w0, h0 = self._image_size
                        rot, flip_h, flip_v = self._view_transform_params()

                        def _to_disp_lbl(pt):
                            px, py = float(pt[0]), float(pt[1])
                            if flip_h:
                                px = (w0 - 1) - px
                            if flip_v:
                                py = (h0 - 1) - py
                            if rot == 90:
                                tx, ty = (h0 - 1 - py), px
                            elif rot == 180:
                                tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                            elif rot == 270:
                                tx, ty = py, (w0 - 1 - px)
                            else:
                                tx, ty = px, py
                            return (int(tx * sx), int(ty * sy))

                        for row in labels:
                            try:
                                lx = float(row.get('image_x', 0.0))
                                ly = float(row.get('image_y', 0.0))
                            except Exception:
                                continue
                            dx, dy = _to_disp_lbl((lx, ly))
                            # marker
                            pen_l = QPen(QColor(255, 215, 0))
                            pen_l.setWidth(2)
                            p.setPen(pen_l)
                            p.setBrush(Qt.BrushStyle.NoBrush)
                            p.drawEllipse(dx - 5, dy - 5, 10, 10)
                            p.drawLine(dx - 8, dy, dx + 8, dy)
                            p.drawLine(dx, dy - 8, dx, dy + 8)
                            # text
                            txt = str(row.get('text', 'Label'))
                            p.setPen(QPen(QColor(255, 245, 180)))
                            p.drawText(dx + 8, dy - 8, txt[:40])
            except Exception:
                pass

            # Brush cursor / size preview.
            try:
                if has_brush_cursor and dlg is not None:
                    hx, hy = self._hover_img_point
                    w0, h0 = self._image_size
                    rot, flip_h, flip_v = self._view_transform_params()
                    px, py = float(hx), float(hy)
                    if flip_h:
                        px = (w0 - 1) - px
                    if flip_v:
                        py = (h0 - 1) - py
                    if rot == 90:
                        tx, ty = (h0 - 1 - py), px
                    elif rot == 180:
                        tx, ty = (w0 - 1 - px), (h0 - 1 - py)
                    elif rot == 270:
                        tx, ty = py, (w0 - 1 - px)
                    else:
                        tx, ty = px, py
                    cxp = int(tx * sx)
                    cyp = int(ty * sy)
                    # Brush radius is in image pixels; show in display pixels.
                    r_px = max(2, int(round(float(dlg.brush_size_spin.value()) * ((sx + sy) / 2.0))))
                    pen_c = QPen(QColor(255, 235, 120, 230))
                    pen_c.setWidth(1)
                    pen_c.setStyle(Qt.PenStyle.DashLine)
                    p.setPen(pen_c)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(int(cxp - r_px), int(cyp - r_px), int(2 * r_px), int(2 * r_px))
                    # center dot/crosshair
                    p.setPen(QPen(QColor(255, 235, 120, 230), 1))
                    p.drawLine(cxp - 4, cyp, cxp + 4, cyp)
                    p.drawLine(cxp, cyp - 4, cxp, cyp + 4)
            except Exception:
                pass

            p.end()
            scaled = painted

        # Use a canvas when zoomed/panned so the image can extend beyond label center.
        if (abs(zf - 1.0) > 1e-3 or abs(size_w - 1.0) > 1e-3 or abs(size_h - 1.0) > 1e-3
                or self._pan_x != 0 or self._pan_y != 0 or scaled.size() != target):
            canvas = QPixmap(target)
            canvas.fill(QColor(0, 0, 0))
            qp = QPainter(canvas)
            qp.drawPixmap(xoff, yoff, scaled)
            qp.end()
            self.image_label.setPixmap(canvas)
        else:
            self.image_label.setPixmap(scaled)

    def _menu_rotate_cw(self, _checked=False):
        self._apply_view_transform(rotate_delta=90)

    def _menu_rotate_ccw(self, _checked=False):
        self._apply_view_transform(rotate_delta=-90)

    def _menu_flip_h(self, _checked=False):
        self._apply_view_transform(flip_h=True)

    def _menu_flip_v(self, _checked=False):
        self._apply_view_transform(flip_v=True)

    def _menu_reset_transform(self, _checked=False):
        self._apply_view_transform(reset=True)

    # ---------- manual size / aspect adjustment ----------
    def set_view_size_scale(self, sx: float, sy: float) -> None:
        """Set manual width/height scale factors (1.0 = fitted) and repaint."""
        self._size_w = max(0.25, min(4.0, float(sx)))
        self._size_h = max(0.25, min(4.0, float(sy)))
        self._update_scaled()

    def reset_view_size(self) -> None:
        self.set_view_size_scale(1.0, 1.0)

    def _menu_adjust_size(self, _checked=False):
        from .view_size_popup import show_view_size_popup
        show_view_size_popup(self, getattr(self, '_ctx_global_pos', None))

    def _menu_reset_size(self, _checked=False):
        self.reset_view_size()

    def _menu_toggle_cine(self, _checked=False):
        self.toggle_cine()

    # ---------- per-view cine playback ----------
    def is_cine_playing(self) -> bool:
        return bool(getattr(self, '_cine_playing', False))

    def toggle_cine(self) -> None:
        """Start or stop cine (slice animation) for this view only."""
        if self.is_cine_playing():
            self.stop_cine()
        else:
            self.start_cine()

    def start_cine(self, fps: int | None = None) -> None:
        try:
            slider = self.slider
        except Exception:
            return
        if slider is None or slider.maximum() <= slider.minimum():
            self._show_cine_unavailable()
            return
        if fps is not None:
            self._cine_fps = max(1, min(60, int(fps)))
        if self._cine_timer is None:
            self._cine_timer = QTimer(self)
            self._cine_timer.timeout.connect(self._cine_step)
        # Start from the first slice so playback is predictable (same as the
        # main viewer's cine).
        slider.setValue(slider.minimum())
        self._cine_playing = True
        self._cine_timer.start(max(16, int(1000 / max(1, int(self._cine_fps)))))
        self._update_cine_hint()

    def stop_cine(self) -> None:
        self._cine_playing = False
        try:
            if self._cine_timer is not None:
                self._cine_timer.stop()
        except Exception:
            pass
        self._update_cine_hint()

    def set_cine_fps(self, fps: int) -> None:
        self._cine_fps = max(1, min(60, int(fps)))
        try:
            if self._cine_playing and self._cine_timer is not None:
                self._cine_timer.start(max(16, int(1000 / self._cine_fps)))
        except Exception:
            pass

    def _cine_step(self) -> None:
        try:
            slider = self.slider
            if slider is None or slider.maximum() <= slider.minimum():
                self.stop_cine()
                return
            nxt = int(slider.value()) + 1
            if nxt > slider.maximum():
                nxt = slider.minimum()
            slider.setValue(nxt)
        except Exception:
            self.stop_cine()

    def _update_cine_hint(self) -> None:
        """Reflect playback state in the view's hint label (keeps layout calm)."""
        try:
            label = getattr(self, 'hint_label', None)
            if label is None:
                return
            maximized = False
            dlg = getattr(self, '_dialog', None)
            if dlg is not None and getattr(dlg, '_maximized_view', None) is self:
                maximized = True
            base = "Double-click: restore" if maximized else "Click: seed · Double-click: maximize"
            if self.is_cine_playing():
                label.setText(f"Cine playing ({int(getattr(self, '_cine_fps', 10))} fps) · right-click to pause")
            else:
                label.setText(base)
        except Exception:
            pass

    def _show_cine_unavailable(self) -> None:
        try:
            label = getattr(self, 'info_label', None)
            if label is not None:
                label.setText("Cine needs a view with more than one slice")
        except Exception:
            pass

    def _rotation_behavior_for_action(self) -> str | None:
        """Resolve the rotation preference, prompting when it is set to Ask."""
        dialog = getattr(self, "_dialog", None)
        behavior = getattr(dialog, "_rotation_behavior", ROTATION_BEHAVIOR_ASK)
        if behavior == ROTATION_BEHAVIOR_KEEP or behavior == ROTATION_BEHAVIOR_PHYSICAL:
            return behavior

        answer = QMessageBox.question(
            self,
            "Rotate segmentation view",
            "Maintain the current image dimensions and aspect ratio?\n\n"
            "Yes keeps the current view sizing. No adjusts the rotated view to "
            "physical voxel proportions while preserving the same displayed scale.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            return ROTATION_BEHAVIOR_KEEP
        if answer == QMessageBox.StandardButton.No:
            return ROTATION_BEHAVIOR_PHYSICAL
        # A dismissed prompt must not rotate the image unexpectedly.
        return None

    def _fit_scale_for_rotation(self, rotation: int) -> float | None:
        """Return the fit-to-pane scale for a given quarter-turn orientation."""
        pixmap = getattr(self, "_pixmap", None)
        if pixmap is None or pixmap.isNull():
            return None
        width, height = pixmap.width(), pixmap.height()
        if int(rotation) % 180:
            width, height = height, width
        target = self.image_label.size()
        if width <= 0 or height <= 0 or target.width() <= 1 or target.height() <= 1:
            return None
        return min(target.width() / width, target.height() / height)

    def _apply_view_transform(
        self,
        *,
        rotate_delta: int = 0,
        flip_h: bool = False,
        flip_v: bool = False,
        reset: bool = False,
    ) -> bool:
        try:
            rotation_behavior = None
            if rotate_delta:
                rotation_behavior = self._rotation_behavior_for_action()
                if rotation_behavior is None:
                    return False

            old_rotation = int(getattr(self, "_view_rotation", 0)) % 360
            old_fit_scale = self._fit_scale_for_rotation(old_rotation) if rotate_delta else None
            if reset:
                self._view_rotation = 0
                self._view_flip_h = False
                self._view_flip_v = False
            else:
                if rotate_delta:
                    self._view_rotation = (old_rotation + int(rotate_delta)) % 360
                if flip_h:
                    self._view_flip_h = not bool(getattr(self, "_view_flip_h", False))
                if flip_v:
                    self._view_flip_v = not bool(getattr(self, "_view_flip_v", False))

            # The physical mode compensates for the changed fit scale after a
            # quarter-turn. This keeps screen pixels per physically scaled
            # image pixel constant without introducing any non-uniform resize.
            if (
                rotate_delta
                and rotation_behavior == ROTATION_BEHAVIOR_PHYSICAL
                and old_fit_scale is not None
            ):
                new_fit_scale = self._fit_scale_for_rotation(self._view_rotation)
                if new_fit_scale is not None and new_fit_scale > 0:
                    zoom = float(getattr(self, "_zoom_factor", 1.0))
                    self._zoom_factor = max(0.2, min(10.0, zoom * old_fit_scale / new_fit_scale))

            # Apply transform immediately; if source pixmap is stale/missing, rebuild via refresh.
            self._update_scaled()
            try:
                self.image_label.update()
                self.update()
            except Exception:
                pass
            # If the view was never fully rendered (no pixmap), force a refresh.
            if not getattr(self, "_pixmap", None) or self._pixmap.isNull():
                dlg = getattr(self, "_dialog", None)
                if dlg is not None and hasattr(dlg, "_refresh_all"):
                    dlg._refresh_all()
            return True
        except Exception:
            # Never leave UI in a broken state because of a transform action.
            try:
                self._update_scaled()
            except Exception:
                pass
            return False

    def _show_context_menu(self, global_pos, image_point=None):
        # Non-blocking menu to avoid nested-event-loop freezes in the event filter.
        if getattr(self, '_context_menu_open', False):
            return
        import time
        now = time.monotonic()
        if now - float(getattr(self, '_context_menu_last_close', 0.0) or 0.0) < 0.25:
            return
        self._ctx_global_pos = global_pos
        self._context_menu_open = True
        try:
            menu = QMenu(self)
            self._context_menu = menu  # prevent premature GC while popup is open
            # ---- Cine (play/pause slice animation) for this view ----
            try:
                can_cine = bool(self.slider.maximum() > self.slider.minimum())
            except Exception:
                can_cine = False
            playing = self.is_cine_playing()
            if can_cine or playing:
                a_cine = menu.addAction("Pause Cine" if playing else "Play Cine")
                a_cine.setStatusTip("Play or pause slice animation for this view")
                a_cine.setToolTip("Slice animation for this view only (this view resets to its first slice when playback starts)")
                a_cine.triggered.connect(self._menu_toggle_cine)
                cine_menu = menu.addMenu("Cine Speed")
                for label_txt, fps in (("4 fps", 4), ("8 fps", 8), ("10 fps", 10), ("15 fps", 15), ("24 fps", 24)):
                    act = cine_menu.addAction(label_txt)
                    act.setCheckable(True)
                    try:
                        act.setChecked(int(getattr(self, '_cine_fps', 10)) == fps)
                    except Exception:
                        pass
                    act.triggered.connect(lambda _c=False, f=fps: self.set_cine_fps(f))
                menu.addSeparator()
            a_rot_cw = menu.addAction("Rotate 90° CW")
            a_rot_ccw = menu.addAction("Rotate 90° CCW")
            menu.addSeparator()
            a_flip_h = menu.addAction("Flip Horizontal")
            a_flip_v = menu.addAction("Flip Vertical")
            menu.addSeparator()
            a_reset = menu.addAction("Reset View Transform")
            menu.addSeparator()
            a_size = menu.addAction("Adjust Size\u2026")
            a_size.setToolTip("Width / height sliders to correct the image size and aspect ratio")
            a_reset_size = menu.addAction("Reset Size (100%)")
            a_reset_size.setEnabled(
                abs(float(getattr(self, '_size_w', 1.0)) - 1.0) > 1e-3
                or abs(float(getattr(self, '_size_h', 1.0)) - 1.0) > 1e-3
            )
            menu.addSeparator()
            a_add_label = menu.addAction("Add label here...")
            a_add_label.setEnabled(image_point is not None and getattr(self, '_dialog', None) is not None)

            # If near an existing label on this slice, offer delete.
            near_label = None
            try:
                dlg = getattr(self, '_dialog', None)
                if dlg is not None and image_point is not None and bool(getattr(dlg, '_show_slice_labels', False)):
                    plane = str(getattr(self, '_plane', ''))
                    slice_index = int(self.slider.value()) if hasattr(self, 'slider') else 0
                    labels = dlg._labels_for_view(plane, slice_index)
                    x, y = float(image_point[0]), float(image_point[1])
                    best_d2 = None
                    for row in labels:
                        lx = float(row.get('image_x', 0.0)); ly = float(row.get('image_y', 0.0))
                        d2 = (lx-x)*(lx-x) + (ly-y)*(ly-y)
                        if d2 <= 12.0*12.0 and (best_d2 is None or d2 < best_d2):
                            near_label = row
                            best_d2 = d2
            except Exception:
                near_label = None
            a_del_label = None
            if near_label is not None:
                nm = str(near_label.get('text', 'label'))
                a_del_label = menu.addAction(f"Delete label '{nm[:30]}'")

            a_rot_cw.triggered.connect(self._menu_rotate_cw)
            a_rot_ccw.triggered.connect(self._menu_rotate_ccw)
            a_flip_h.triggered.connect(self._menu_flip_h)
            a_flip_v.triggered.connect(self._menu_flip_v)
            a_reset.triggered.connect(self._menu_reset_transform)
            a_size.triggered.connect(self._menu_adjust_size)
            a_reset_size.triggered.connect(self._menu_reset_size)

            def _add_label(_checked=False, pt=image_point):
                try:
                    dlg = getattr(self, '_dialog', None)
                    if dlg is not None and pt is not None:
                        dlg._add_slice_label_at(self, pt)
                except Exception:
                    pass
            a_add_label.triggered.connect(_add_label)

            if near_label is not None:
                def _del_label(_checked=False, row=near_label):
                    try:
                        dlg = getattr(self, '_dialog', None)
                        if dlg is not None:
                            dlg._delete_slice_label(row)
                    except Exception:
                        pass
                try:
                    a_del_label.triggered.connect(_del_label)
                except Exception:
                    pass

            def _closed(*_args):
                self._context_menu_open = False
                try:
                    import time as _time
                    self._context_menu_last_close = _time.monotonic()
                except Exception:
                    self._context_menu_last_close = 0.0

            menu.aboutToHide.connect(_closed)
            menu.popup(global_pos)
        except Exception:
            self._context_menu_open = False
            try:
                import time as _time
                self._context_menu_last_close = _time.monotonic()
            except Exception:
                self._context_menu_last_close = 0.0

    def eventFilter(self, obj, event):
        if obj is self.image_label:
            et = event.type()
            if et == event.Type.Leave:
                if getattr(self, '_hover_img_point', None) is not None:
                    self._hover_img_point = None
                    # lightweight repaint to remove cursor preview
                    try:
                        self._update_scaled()
                    except Exception:
                        pass
                QToolTip.hideText()
                return False
            if et == event.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.doubleClicked.emit()
                return True

            # Wheel: scroll slices by default; Ctrl+wheel = zoom.
            if et == event.Type.Wheel:
                try:
                    delta = event.angleDelta().y()
                except Exception:
                    delta = 0
                if delta == 0:
                    return True
                try:
                    mods = event.modifiers()
                except Exception:
                    mods = Qt.KeyboardModifier.NoModifier
                ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
                if ctrl:
                    factor = 1.15 if delta > 0 else (1.0 / 1.15)
                    old = float(getattr(self, '_zoom_factor', 1.0))
                    self._zoom_factor = max(0.2, min(10.0, old * factor))
                    self._update_scaled()
                else:
                    # Slice scrolling (smooth, one step per notch).
                    step = 1 if delta > 0 else -1
                    try:
                        # Prefer slider step if available.
                        if hasattr(self, 'slider') and self.slider is not None:
                            v = int(self.slider.value()) + (-step)  # wheel up = previous? match common DICOM feel
                            # Actually in DICOM viewers wheel up often goes to next slice; keep natural:
                            # delta>0 means wheel up -> increase slice index
                            v = int(self.slider.value()) + step
                            v = max(self.slider.minimum(), min(self.slider.maximum(), v))
                            if v != self.slider.value():
                                self.slider.setValue(v)
                    except Exception:
                        pass
                return True

            # Middle-mouse pan.
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.MiddleButton:
                self._panning = True
                try:
                    self._pan_last = event.position().toPoint()
                except Exception:
                    self._pan_last = event.pos()
                return True
            if et == event.Type.MouseMove and getattr(self, '_panning', False):
                try:
                    pos = event.position().toPoint()
                except Exception:
                    pos = event.pos()
                last = getattr(self, '_pan_last', None)
                if last is not None:
                    d = pos - last
                    self._pan_x = int(getattr(self, '_pan_x', 0)) + int(d.x())
                    self._pan_y = int(getattr(self, '_pan_y', 0)) + int(d.y())
                    self._pan_last = pos
                    self._update_scaled()
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.MiddleButton:
                self._panning = False
                self._pan_last = None
                return True

            # Hover tracking for brush cursor preview (non-drag) + slice label tooltip.
            if et == event.Type.MouseMove and not self._dragging and not getattr(self, '_panning', False):
                pt = self._image_point(event)
                old_pt = getattr(self, '_hover_img_point', None)
                if pt != old_pt:
                    self._hover_img_point = pt
                    dlg = getattr(self, '_dialog', None)
                    try:
                        mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
                    except Exception:
                        mode_text = ''
                    if 'Brush' in mode_text:
                        try:
                            self._update_scaled()
                        except Exception:
                            pass
                    # Combine imported segment names and optional user slice labels.
                    try:
                        if dlg is not None and hasattr(dlg, "_show_hover_tooltip"):
                            dlg._show_hover_tooltip(self, pt)
                    except Exception:
                        pass
                return False

            # Context menu (right-click) - show view transform options.
            # Use MouseButtonPress as the single trigger to avoid double popup/freezes.
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.RightButton:
                try:
                    from PySide6.QtGui import QCursor
                    gp = QCursor.pos()
                except Exception:
                    try:
                        gp = event.globalPosition().toPoint()
                    except Exception:
                        gp = event.globalPos()
                img_pt = None
                try:
                    img_pt = self._image_point(event)
                except Exception:
                    img_pt = None
                self._show_context_menu(gp, img_pt)
                return True
            if et == event.Type.ContextMenu:
                # Consume to prevent duplicate menu; primary trigger is right-button press.
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.RightButton:
                return True
            if et == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                dlg = getattr(self, '_dialog', None)
                ext = getattr(dlg, '_external_tool', 'select') if dlg is not None else 'select'
                mode_text = ''
                try:
                    mode_text = dlg.mode_combo.currentText() if (dlg is not None and hasattr(dlg, 'mode_combo')) else ''
                except Exception:
                    mode_text = ''
                is_measure_mode = mode_text.startswith('Measure ')

                # Main toolbar explicit overrides take precedence over seg draw mode.
                if ext == 'pan':
                    self._panning = True
                    try:
                        self._pan_last = event.position().toPoint()
                    except Exception:
                        self._pan_last = event.pos()
                    return True

                # Determine active measurement tool.
                tool = None
                if ext in ('length', 'angle', 'rect', 'ellipse'):
                    tool = ext
                elif ext in ('select', 'wl', 'zoom', None, ''):
                    # Fall back to seg mode combo when main toolbar is not an explicit measurement/pan tool.
                    if is_measure_mode:
                        tool = {'Measure Length': 'length', 'Measure Angle': 'angle',
                                'Measure Rect ROI': 'rect', 'Measure Ellipse ROI': 'ellipse'}.get(mode_text)
                    else:
                        tool = None
                else:
                    tool = None

                # Continue in-progress angle measurement.
                if dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    am = dlg._active_measurement
                    if am.get('type') == 'angle' and int(am.get('_stage', 0)) == 1:
                        # Don't steal from explicit pan tool.
                        if ext != 'pan':
                            tool = 'angle'

                if tool is not None:
                    pt = self._image_point(event)
                    if pt is not None:
                        plane = getattr(self, '_plane', 'axial')
                        slice_idx = int(self.slider.value()) if hasattr(self, 'slider') else 0
                        # Continue an in-progress angle measurement (stage 1).
                        if tool == 'angle' and getattr(dlg, '_active_measurement', None) is not None:
                            am = dlg._active_measurement
                            if am.get('type') == 'angle' and int(am.get('_stage', 0)) == 1 and am.get('plane') == plane and int(am.get('slice', -1)) == slice_idx:
                                pts = am.get('points', [])
                                if len(pts) >= 3:
                                    pts[2] = pt
                                self._dragging = True
                                self._measuring = True
                                self._update_scaled()
                                return True
                        m = {
                            'type': tool,
                            'plane': plane,
                            'slice': slice_idx,
                            'points': [pt, pt],
                            'done': False,
                        }
                        # angle needs 3 points: start, vertex, end
                        if tool == 'angle':
                            m['points'] = [pt, pt, pt]
                            m['_stage'] = 0
                        dlg._active_measurement = m
                        self._dragging = True
                        self._measuring = True
                        self._update_scaled()
                    return True

                # Default: fall through to seg drawing/seed behavior (Select/WL/Zoom/unknown).
                # (Pan and explicit measurement tools were already handled above.)
                self._dragging = True
                self._measuring = False
                pt = self._image_point(event)
                if pt is not None:
                    self.mousePressed.emit(pt[0], pt[1])
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseMove and self._dragging:
                # Pan drag (main toolbar pan tool)
                if getattr(self, '_panning', False) and not getattr(self, '_measuring', False):
                    try:
                        pos = event.position().toPoint()
                    except Exception:
                        pos = event.pos()
                    last = getattr(self, '_pan_last', None)
                    if last is not None:
                        d = pos - last
                        self._pan_x = int(getattr(self, '_pan_x', 0)) + int(d.x())
                        self._pan_y = int(getattr(self, '_pan_y', 0)) + int(d.y())
                        self._pan_last = pos
                        self._update_scaled()
                    return True
                dlg = getattr(self, '_dialog', None)
                if getattr(self, '_measuring', False) and dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    pt = self._image_point(event)
                    if pt is not None:
                        self._hover_img_point = pt
                        m = dlg._active_measurement
                        pts = m.get('points', [])
                        if m.get('type') == 'angle':
                            stage = int(m.get('_stage', 0))
                            if stage == 0:
                                # setting vertex/second point
                                if len(pts) >= 2:
                                    pts[1] = pt
                                    pts[2] = pt
                            else:
                                if len(pts) >= 3:
                                    pts[2] = pt
                        else:
                            if len(pts) >= 2:
                                pts[1] = pt
                            elif len(pts) == 1:
                                pts.append(pt)
                        self._update_scaled()
                    return True
                pt = self._image_point(event)
                if pt is not None:
                    self._hover_img_point = pt
                    self.seedPicked.emit(pt[0], pt[1])
                return True
            if et == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                was_dragging = self._dragging
                self._dragging = False
                # End pan drag (main toolbar pan tool).
                if getattr(self, '_panning', False) and not getattr(self, '_measuring', False):
                    self._panning = False
                    self._pan_last = None
                    return True
                dlg = getattr(self, '_dialog', None)
                if getattr(self, '_measuring', False) and dlg is not None and getattr(dlg, '_active_measurement', None) is not None:
                    self._measuring = False
                    m = dlg._active_measurement
                    pt = self._image_point(event)
                    if pt is not None:
                        pts = m.get('points', [])
                        if m.get('type') == 'angle':
                            stage = int(m.get('_stage', 0))
                            if stage == 0:
                                # first drag set points[0]-points[1], now wait for third point
                                if len(pts) >= 2:
                                    pts[1] = pt
                                    pts[2] = pt
                                m['_stage'] = 1
                                dlg._active_measurement = m
                                self._update_scaled()
                                return True
                            else:
                                if len(pts) >= 3:
                                    pts[2] = pt
                                m['done'] = True
                                dlg._measurements.append(m)
                                dlg._active_measurement = None
                                self._update_scaled()
                                try:
                                    dlg._report_measurement(m)
                                except Exception:
                                    pass
                                return True
                        else:
                            if len(pts) >= 2:
                                pts[1] = pt
                            elif len(pts) == 1:
                                pts.append(pt)
                            m['done'] = True
                            dlg._measurements.append(m)
                            dlg._active_measurement = None
                            self._update_scaled()
                            try:
                                dlg._report_measurement(m)
                            except Exception:
                                pass
                    else:
                        dlg._active_measurement = None
                        self._update_scaled()
                    return True
                if was_dragging:
                    self.mouseReleased.emit()
                return True
        return super().eventFilter(obj, event)

    def _image_point(self, event):
        if not self._display_rect or self._image_size[0] <= 0:
            return None
        pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
        xoff, yoff, dw, dh = self._display_rect
        x = pos.x() - xoff
        y = pos.y() - yoff
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return None
        # Map to transformed-image coordinates
        tw, th = getattr(self, '_transformed_image_size', self._image_size)
        ix_t = int(x * tw / max(1, dw))
        iy_t = int(y * th / max(1, dh))
        ix_t = max(0, min(tw - 1, ix_t))
        iy_t = max(0, min(th - 1, iy_t))
        # Inverse transform back to original image coordinates
        ow, oh = self._image_size
        ix, iy = self._inverse_transform_image_point(ix_t, iy_t, ow, oh)
        return (ix, iy)

    def _emit_pick(self, event):
        pt = self._image_point(event)
        if pt is not None:
            self.seedPicked.emit(pt[0], pt[1])


class SegmentationDialog(QWidget):
    """Segmentation workspace for the current series."""

    maskChanged = Signal(object)  # emits mask np.ndarray or None
    volumeReady = Signal(object)  # emits PreparedVolume after GUI-thread installation

    def __init__(
        self,
        images: list[DicomImage],
        parent=None,
        standalone: bool = True,
        *,
        defer_volume_build: bool = False,
        prepared_volume: PreparedVolume | None = None,
        initial_mask: np.ndarray | None = None,
        rotation_behavior: str = ROTATION_BEHAVIOR_ASK,
    ):
        if standalone:
            super().__init__(parent, Qt.WindowType.Window)
        else:
            super().__init__(parent)
        self.setWindowTitle("Segmentation — MedView")
        if standalone:
            self.resize(1500, 920)
        self.images = images
        self._volume_images: list[DicomImage] = []  # display metadata aligned with output-volume Z
        self._source_images: list[DicomImage] = []  # original source frames for SEG mapping/export
        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None  # uint8 (z,y,x) active segment (legacy compat)
        self._wc = 40.0
        self._ww = 400.0
        self._invert = False
        self._rotation_behavior = (
            rotation_behavior if rotation_behavior in _ROTATION_BEHAVIORS else ROTATION_BEHAVIOR_ASK
        )
        self._spacing_row = 1.0
        self._spacing_col = 1.0
        self._slice_spacing = 1.0
        self._maximized_view = None
        self.geometry = None
        self.localization = LocalizationStore()
        self.seg_model: Optional[SegmentationModel] = None
        self._history: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self._history_limit = 30
        # Memory budget for undo/redo snapshots (compressed bytes). Oldest
        # snapshots are evicted first when the budget is exceeded.
        self._history_bytes_limit = 512 * 1024 * 1024
        self._polygon_points: list[tuple[int,int]] = []  # (x,y) in current slice coords
        self._freehand_points: list[tuple[int,int]] = []  # (col,row) in displayed slice coords
        self._last_non_measure_mode = "Threshold"
        self._freehand_plane: Optional[str] = None
        self._freehand_slice_index: Optional[int] = None
        # Measurements (length/angle/rect/ellipse) in segmentation views
        self._measurements = []  # list of dicts
        self._active_measurement = None
        self._measurement_tool = None  # 'length','angle','rect','ellipse' or None

        # AI service integration (local MONAI service)
        self._ai_service_manager = None
        self._ai_client = None
        self._ai_job_id = None
        self._ai_last_result = None
        self._ai_poll_timer = QTimer(self)
        self._ai_poll_timer.setInterval(1500)
        self._ai_poll_timer.timeout.connect(self._poll_ai_job)
        self._ai_thread = None
        self._ai_worker = None
        # Temp export dirs handed to the AI service, keyed by job id. They hold a
        # copy of the patient volume, so they are deleted as soon as the job
        # reaches a terminal state (and unconditionally when the dialog closes).
        self._ai_temp_dirs: dict[str, str] = {}

        # Slice label annotations (DB-backed)
        self._label_store = None
        self._slice_labels = []
        self._show_slice_labels = False
        self._ai_poll_inflight = False
        self._ai_ready_inflight = False
        self._ai_ready_generation = 0
        self._volume_prepare_task = None
        self._volume_prepare_generation = 0
        self._prepared_volume: PreparedVolume | None = None
        self._pending_initial_mask = initial_mask
        self._closing = False
        self._segmentation_revision = 0
        self.maskChanged.connect(self._on_segmentation_data_changed)
        self._defer_volume_build = bool(defer_volume_build)
        self._quick_stats_generation = 0
        self._quick_stats_task = None
        self._pending_quick_stats = None
        self._quick_stats_timer = QTimer(self)
        self._quick_stats_timer.setSingleShot(True)
        self._quick_stats_timer.setInterval(900)
        self._quick_stats_timer.timeout.connect(self._start_pending_quick_stats)
        self._segment_report_generation = 0
        self._segment_report_task = None

        root = QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(2)

        # ---- Top toolbar (compact) ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.workspace_title_label = QLabel("Segmentation Workspace")
        self.workspace_title_label.setStyleSheet("font-size: 15px; font-weight: 700; color: #e8f3ff;")
        self.workspace_title_label.setVisible(False)

        toolbar.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Threshold", "Seed Region Growing", "Brush Paint (slice)", "Brush Erase (slice)",
            "3D Brush Paint", "3D Brush Erase", "Freehand Draw (fill)", "Polygon Fill (slice)", "Rectangle Fill (slice)", "Ellipse Fill (slice)",
            "Measure Length", "Measure Angle", "Measure Rect ROI", "Measure Ellipse ROI"
        ])
        self.mode_combo.setToolTip("Segmentation and measurement mode")
        self.mode_combo.setAccessibleName("Segmentation and measurement mode")
        self.mode_combo.setMaximumWidth(170)
        toolbar.addWidget(self.mode_combo)

        toolbar.addWidget(QLabel("Brush:"))
        self.brush_size_spin = QSpinBox(); self.brush_size_spin.setRange(1, 100); self.brush_size_spin.setValue(5)
        self.brush_size_spin.setMaximumWidth(70)
        toolbar.addWidget(self.brush_size_spin)
        self.chk_3d_brush = QCheckBox("3D")
        self.chk_3d_brush.setChecked(False)
        toolbar.addWidget(self.chk_3d_brush)

        toolbar.addSpacing(8)
        toolbar.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "Custom",
            "Skull / Head Bone (CT)",
            "Bone (CT)",
            "Trunk Bone (Thorax/Abd/Pelvis)",
            "Soft Tissue (CT)",
            "Body Contour (CT)",
            "Lung Air (CT)",
            "Angio / Contrast (CT)",
        ])
        self.preset_combo.setToolTip("Segmentation preset")
        self.preset_combo.setAccessibleName("Segmentation preset")
        self.preset_combo.setMaximumWidth(180)
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        toolbar.addWidget(self.preset_combo)
        self.btn_3d_preview = QToolButton()
        self.btn_3d_preview.setText("3D Preview")
        self.btn_3d_preview.setToolTip("Reconstruct and display every segment in the current labelmap, including TotalSegmentator outputs")
        self.btn_3d_preview.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        preview_menu = QMenu(self.btn_3d_preview)
        preview_menu.addAction("Preview active organ", lambda: self._open_threejs_preview())
        preview_menu.addAction("Preview visible organs", lambda: self._open_threejs_preview(include_visible=True))
        preview_menu.addAction("Preview all segments", lambda: self._open_threejs_preview(include_all=True))
        self.btn_3d_preview.setMenu(preview_menu)
        self.btn_3d_preview.setText("3D All Segments")
        self.btn_3d_preview.clicked.connect(lambda: self._open_threejs_preview(include_all=True))
        toolbar.addWidget(self.btn_3d_preview)

        toolbar.addSpacing(8)
        self.btn_undo = QToolButton()
        self.btn_undo.setAccessibleName("Undo segmentation edit")
        self.btn_undo.setToolTip("Undo segmentation edit")
        self.btn_undo.clicked.connect(self._undo_mask)
        toolbar.addWidget(self.btn_undo)
        self.btn_redo = QToolButton()
        self.btn_redo.setAccessibleName("Redo segmentation edit")
        self.btn_redo.setToolTip("Redo segmentation edit")
        self.btn_redo.clicked.connect(self._redo_mask)
        toolbar.addWidget(self.btn_redo)

        toolbar.addStretch(1)
        self.btn_toggle_left = QToolButton()
        self.btn_toggle_left.setAccessibleName("Segmentation tools and AI panel")
        self.btn_toggle_left.setToolTip("Show or hide segmentation tools and AI")
        self.btn_toggle_left.setCheckable(True); self.btn_toggle_left.setChecked(False)
        toolbar.addWidget(self.btn_toggle_left)
        self.btn_toggle_right = QToolButton()
        self.btn_toggle_right.setAccessibleName("Segments and export panel")
        self.btn_toggle_right.setToolTip("Show or hide segments, statistics and export")
        self.btn_toggle_right.setCheckable(True); self.btn_toggle_right.setChecked(False)
        toolbar.addWidget(self.btn_toggle_right)
        root.addLayout(toolbar)

        # ---- Main splitter ----
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Left tool panel (tabbed to reduce congestion)
        left_panel = QFrame()
        left_panel.setMinimumWidth(220)
        left_panel.setMaximumWidth(320)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        tool_tabs = QTabWidget()

        # -- Tab: Segment (threshold / region grow) --
        tab_segment = QWidget()
        fseg = QFormLayout(tab_segment)
        fseg.setContentsMargins(8, 8, 8, 8)
        fseg.setSpacing(6)
        self.thr_min = QSpinBox(); self.thr_min.setRange(-5000, 5000); self.thr_min.setValue(200)
        self.thr_max = QSpinBox(); self.thr_max.setRange(-5000, 5000); self.thr_max.setValue(3000)
        fseg.addRow("Threshold min:", self.thr_min)
        fseg.addRow("Threshold max:", self.thr_max)
        self.btn_threshold = QPushButton("Apply Threshold")
        self.btn_threshold.clicked.connect(self._apply_threshold)
        fseg.addRow(self.btn_threshold)

        self.seed_label = QLabel("No seed selected")
        self.seed_label.setWordWrap(True)
        fseg.addRow("Seed:", self.seed_label)
        self.tolerance_spin = QSpinBox(); self.tolerance_spin.setRange(1, 5000); self.tolerance_spin.setValue(150)
        fseg.addRow("Tolerance:", self.tolerance_spin)
        self.btn_region_grow = QPushButton("Grow from Seed")
        self.btn_region_grow.clicked.connect(self._apply_region_grow)
        fseg.addRow(self.btn_region_grow)
        self.btn_watershed = QPushButton("Watershed (seed)")
        self.btn_watershed.clicked.connect(self._apply_watershed)
        fseg.addRow(self.btn_watershed)
        self.btn_active_contour = QPushButton("Active Contour (slice)")
        self.btn_active_contour.clicked.connect(self._apply_active_contour)
        fseg.addRow(self.btn_active_contour)
        self.btn_connected = QPushButton("Connected Components")
        self.btn_connected.clicked.connect(self._apply_connected_components)
        fseg.addRow(self.btn_connected)
        tool_tabs.addTab(tab_segment, "Segment")

        # -- Tab: Refine --
        tab_refine = QWidget()
        fref = QFormLayout(tab_refine)
        fref.setContentsMargins(8, 8, 8, 8)
        fref.setSpacing(6)
        self.btn_fill_holes = QPushButton("Fill Holes")
        self.btn_fill_holes.clicked.connect(self._fill_holes)
        fref.addRow(self.btn_fill_holes)
        row = QHBoxLayout(); self.btn_open = QPushButton("Open"); self.btn_close = QPushButton("Close")
        self.btn_open.clicked.connect(lambda: self._morph("open"))
        self.btn_close.clicked.connect(lambda: self._morph("close"))
        row.addWidget(self.btn_open); row.addWidget(self.btn_close)
        rw = QWidget(); rw.setLayout(row); fref.addRow(rw)
        row2 = QHBoxLayout(); self.btn_dilate = QPushButton("Dilate"); self.btn_erode = QPushButton("Erode")
        self.btn_dilate.clicked.connect(lambda: self._morph("dilate"))
        self.btn_erode.clicked.connect(lambda: self._morph("erode"))
        row2.addWidget(self.btn_dilate); row2.addWidget(self.btn_erode)
        rw2 = QWidget(); rw2.setLayout(row2); fref.addRow(rw2)
        row2b = QHBoxLayout(); self.btn_smooth = QPushButton("Smooth"); self.btn_interp = QPushButton("Interpolate gaps")
        self.btn_smooth.clicked.connect(self._smooth_mask)
        self.btn_interp.clicked.connect(self._interpolate_slices)
        row2b.addWidget(self.btn_smooth); row2b.addWidget(self.btn_interp)
        rw2b = QWidget(); rw2b.setLayout(row2b); fref.addRow(rw2b)

        row_prop = QHBoxLayout()
        row_prop.addWidget(QLabel("N slices:"))
        self.propagate_n_spin = QSpinBox()
        self.propagate_n_spin.setRange(1, 200)
        self.propagate_n_spin.setValue(5)
        self.propagate_n_spin.setToolTip("Number of slices for propagate/interpolate operations.")
        row_prop.addWidget(self.propagate_n_spin)
        self.btn_propagate = QPushButton("Propagate ±N")
        self.btn_propagate.setToolTip("Copy the active label mask from the current axial slice to N slices above/below (preview before apply).")
        self.btn_propagate.clicked.connect(self._propagate_slices_n)
        row_prop.addWidget(self.btn_propagate)
        rwprop = QWidget(); rwprop.setLayout(row_prop); fref.addRow(rwprop)
        self.btn_keep_largest = QPushButton("Keep Largest Component")
        self.btn_keep_largest.clicked.connect(self._keep_largest)
        fref.addRow(self.btn_keep_largest)
        self.btn_remove_small = QPushButton("Remove Small Islands")
        self.btn_remove_small.clicked.connect(self._remove_small_islands)
        fref.addRow(self.btn_remove_small)
        self.btn_clear = QPushButton("Clear Mask")
        self.btn_clear.clicked.connect(self._clear_mask)
        fref.addRow(self.btn_clear)
        tool_tabs.addTab(tab_refine, "Refine")

        # -- Tab: Draw help --
        tab_draw = QWidget()
        fdraw = QVBoxLayout(tab_draw)
        fdraw.setContentsMargins(8, 8, 8, 8)
        fdraw.setSpacing(8)
        self.draw_help_label = QLabel(
            "Draw tools use the Mode selector in the toolbar.\n\n"
            "• Brush Paint/Erase: click/drag on any slice view.\n"
            "• 3D Brush: spherical brush across slices.\n"
            "• Freehand Draw (fill): drag to draw around a lesion, release to fill it.\n"
            "• Rectangle/Ellipse: click 2 points on a slice.\n"
            "• Polygon: click points; click near first point to close/fill.\n\n"
            "Use crosshair by clicking views. Mouse wheel/slider changes slices."
        )
        self.draw_help_label.setWordWrap(True)
        self.draw_help_label.setStyleSheet("color:#c8d7e6; font-size:11px;")
        fdraw.addWidget(self.draw_help_label)
        fdraw.addStretch(1)
        tool_tabs.addTab(tab_draw, "Draw")

        # -- Tab: local AI service (MONAI bundles / TotalSegmentator) --
        tab_ai = QWidget()
        fai = QVBoxLayout(tab_ai)
        fai.setContentsMargins(8, 8, 8, 8)
        fai.setSpacing(6)

        self.ai_title_label = QLabel("Local AI Service (MONAI / TotalSegmentator)")
        self.ai_title_label.setStyleSheet("font-weight: 700; color: #d7ecff;")
        fai.addWidget(self.ai_title_label)

        svc_row = QHBoxLayout()
        self.btn_ai_start = QPushButton("Start Service")
        self.btn_ai_stop = QPushButton("Stop Service")
        self.btn_ai_refresh = QPushButton("Refresh")
        svc_row.addWidget(self.btn_ai_start)
        svc_row.addWidget(self.btn_ai_stop)
        svc_row.addWidget(self.btn_ai_refresh)
        fai.addLayout(svc_row)

        self.ai_status_label = QLabel("Service: not connected (expected at http://127.0.0.1:8765/api/v1)")
        self.ai_status_label.setWordWrap(True)
        self.ai_status_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        fai.addWidget(self.ai_status_label)

        fai.addWidget(QLabel("Model:"))
        self.ai_model_combo = QComboBox()
        self.ai_model_combo.setToolTip("Select an AI model from the local AI service")
        fai.addWidget(self.ai_model_combo)

        self.btn_ai_load_model = QPushButton("Refresh Models")
        fai.addWidget(self.btn_ai_load_model)
        self.btn_ai_load_selected = QPushButton("Load Selected Model")
        fai.addWidget(self.btn_ai_load_selected)
        self.btn_ai_install = QPushButton("Install Selected MONAI Bundle")
        self.btn_ai_install.setEnabled(False)
        self.btn_ai_install.setToolTip("Download a registered MONAI bundle into the AI service models directory.")
        fai.addWidget(self.btn_ai_install)
        self.ai_install_progress = QProgressBar()
        self.ai_install_progress.setRange(0, 100)
        self.ai_install_progress.setValue(0)
        self.ai_install_progress.setFormat("No download running")
        self.ai_install_progress.setToolTip("Download activity; bundle byte percentages are not supplied by MONAI.")
        fai.addWidget(self.ai_install_progress)
        self._ai_install_active = False

        fai.addWidget(QLabel("Device:"))
        self.ai_device_combo = QComboBox()
        self.ai_device_combo.addItems(["auto", "cpu", "cuda"])
        fai.addWidget(self.ai_device_combo)

        self.ai_fast_checkbox = QCheckBox("Fast mode (lower resolution; TotalSegmentator)")
        self.ai_fast_checkbox.setToolTip(
            "Use TotalSegmentator's lower-resolution fast model. This changes inference resolution; "
            "leave unchecked for the default model."
        )
        self.ai_fast_checkbox.setChecked(False)
        self.ai_fast_checkbox.setEnabled(False)
        fai.addWidget(self.ai_fast_checkbox)

        self.btn_ai_run = QPushButton("Run AI Segmentation")
        self.btn_ai_run.setStyleSheet("font-weight: 600;")
        fai.addWidget(self.btn_ai_run)

        self.btn_ai_cancel = QPushButton("Cancel Job")
        fai.addWidget(self.btn_ai_cancel)

        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 100)
        self.ai_progress.setValue(0)
        fai.addWidget(self.ai_progress)

        self.ai_job_label = QLabel("No AI job")
        self.ai_job_label.setWordWrap(True)
        self.ai_job_label.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        fai.addWidget(self.ai_job_label)

        import_row = QHBoxLayout()
        self.btn_ai_import = QPushButton("Import Result to Mask")
        self.btn_ai_import.setEnabled(False)
        import_row.addWidget(self.btn_ai_import)
        fai.addLayout(import_row)

        fai.addStretch(1)
        tool_tabs.addTab(tab_ai, "AI")

        left_layout.addWidget(tool_tabs, 1)
        splitter.addWidget(left_panel)

        # Center: views
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)

        self.axial = _MaskSliceView("Axial (Z)", QColor(0, 220, 255))
        self.coronal = _MaskSliceView("Coronal (Y)", QColor(255, 210, 80))
        self.sagittal = _MaskSliceView("Sagittal (X)", QColor(120, 255, 140))
        for _v, _p in ((self.axial, 'axial'), (self.coronal, 'coronal'), (self.sagittal, 'sagittal')):
            _v._dialog = self
            _v._plane = _p
        self.three_d_viewport = QFrame()
        self.three_d_viewport.setObjectName("threeDViewportPlaceholder")
        self.three_d_viewport.setStyleSheet("QFrame#threeDViewportPlaceholder { background:#0b1119; border:1px solid #26384a; }")
        placeholder_layout = QVBoxLayout(self.three_d_viewport)
        placeholder_layout.setContentsMargins(12, 12, 12, 12)
        placeholder_layout.addStretch(1)
        placeholder_title = QLabel("3D Organ View")
        placeholder_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder_title.setStyleSheet("color:#dbe7f3;font-size:18px;font-weight:700;")
        placeholder_layout.addWidget(placeholder_title)
        placeholder_hint = QLabel("Choose 3D All Segments to render the complete labelmap, including TotalSegmentator outputs.")
        placeholder_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder_hint.setWordWrap(True)
        placeholder_hint.setStyleSheet("color:#9fb7cd;font-size:12px;")
        placeholder_layout.addWidget(placeholder_hint)
        placeholder_layout.addStretch(1)
        self._threejs_widget = None
        self._view_layout = ResizableViews([
            [self.axial, self.coronal],
            [self.sagittal, self.three_d_viewport],
        ])
        center_layout.addWidget(self._view_layout, 1)

        # Geometry warning banner (e.g. irregular slice spacing). Hidden unless
        # the loaded series fails a geometry sanity check.
        self.geometry_warning_label = QLabel("")
        self.geometry_warning_label.setWordWrap(True)
        self.geometry_warning_label.setStyleSheet(
            "background: #4a3600; color: #ffe8a3; border: 1px solid #b8860b; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11px;"
        )
        self.geometry_warning_label.setVisible(False)
        center_layout.addWidget(self.geometry_warning_label)

        self.status = QLabel("")
        self.status.setStyleSheet("color: #9fb3c8; padding: 4px;")
        self.status.setVisible(False)
        self.status.setMaximumHeight(0)
        center_layout.addWidget(self.status)
        splitter.addWidget(center)

        # Right panel (tabbed)
        right_panel = QFrame()
        right_panel.setMinimumWidth(280)
        right_panel.setMaximumWidth(440)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_tabs = QTabWidget()

        tab_segments = QWidget()
        fsegs_outer = QVBoxLayout(tab_segments)
        fsegs_outer.setContentsMargins(0, 0, 0, 0)
        fsegs_outer.setSpacing(0)

        seg_scroll = QScrollArea()
        seg_scroll.setWidgetResizable(True)
        seg_scroll.setFrameShape(QFrame.Shape.NoFrame)
        seg_scroll_content = QWidget()
        fsegs = QVBoxLayout(seg_scroll_content)
        fsegs.setContentsMargins(8, 8, 8, 8)
        fsegs.setSpacing(8)

        # --- Active segment (collapsible) ---
        sec_active = _CollapsibleSection("Active segment", expanded=True)
        ga = sec_active.content_layout()

        quick_row = QHBoxLayout(); quick_row.setSpacing(6)
        self.btn_mark_tumor = QPushButton("Mark Tumor")
        self.btn_mark_tumor.clicked.connect(lambda: self._quick_new_segment("Tumor", "#FF4D4D"))
        self.btn_mark_lesion = QPushButton("Mark Lesion")
        self.btn_mark_lesion.clicked.connect(lambda: self._quick_new_segment("Lesion", "#FFA500"))
        quick_row.addWidget(self.btn_mark_tumor); quick_row.addWidget(self.btn_mark_lesion)
        qw = QWidget(); qw.setLayout(quick_row); ga.addWidget(qw)

        seg_sel_row = QHBoxLayout(); seg_sel_row.setSpacing(6)
        lbl_active = QLabel("Active:")
        lbl_active.setMinimumWidth(52)
        seg_sel_row.addWidget(lbl_active)
        self.segment_combo = QComboBox()
        self.segment_combo.currentIndexChanged.connect(self._on_segment_changed)
        self.segment_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.segment_combo.setMinimumContentsLength(15)
        self.segment_combo.setToolTip("Active segment. Names may come from the imported segmentation label map.")
        seg_sel_row.addWidget(self.segment_combo, 1)
        sw = QWidget(); sw.setLayout(seg_sel_row); ga.addWidget(sw)

        seg_btn_row = QHBoxLayout(); seg_btn_row.setSpacing(6)
        self.btn_add_segment = QPushButton("Add segment")
        self.btn_add_segment.clicked.connect(self._add_segment)
        self.btn_remove_segment = QPushButton("Remove")
        self.btn_remove_segment.clicked.connect(self._remove_segment)
        seg_btn_row.addWidget(self.btn_add_segment)
        seg_btn_row.addWidget(self.btn_remove_segment)
        sw2 = QWidget(); sw2.setLayout(seg_btn_row); ga.addWidget(sw2)

        mask_clear_row = QHBoxLayout(); mask_clear_row.setSpacing(6)
        self.btn_clear_current_mask = QPushButton("Clear Current Mask")
        self.btn_clear_current_mask.setToolTip(
            "Clear voxels in the active segment only; other segment masks are preserved."
        )
        self.btn_clear_current_mask.clicked.connect(self._clear_mask)
        self.btn_clear_all_masks = QPushButton("Clear All Masks")
        self.btn_clear_all_masks.setToolTip(
            "Clear all labeled voxels while keeping segment names, colors, and settings. Undo is available."
        )
        self.btn_clear_all_masks.clicked.connect(lambda: self._clear_all_masks())
        mask_clear_row.addWidget(self.btn_clear_current_mask)
        mask_clear_row.addWidget(self.btn_clear_all_masks)
        mask_clear_widget = QWidget(); mask_clear_widget.setLayout(mask_clear_row)
        ga.addWidget(mask_clear_widget)

        name_row = QHBoxLayout(); name_row.setSpacing(6)
        lbl_name = QLabel("Name:")
        lbl_name.setMinimumWidth(52)
        name_row.addWidget(lbl_name)
        self.segment_name_edit = QLineEdit()
        self.segment_name_edit.setPlaceholderText("Segment name")
        name_row.addWidget(self.segment_name_edit, 1)
        nw = QWidget(); nw.setLayout(name_row); ga.addWidget(nw)

        color_row = QHBoxLayout(); color_row.setSpacing(6)
        lbl_color = QLabel("Color:")
        lbl_color.setMinimumWidth(52)
        color_row.addWidget(lbl_color)
        self.segment_color_combo = QComboBox()
        self.segment_color_combo.addItems(["Red (#FF4D4D)", "Orange (#FFA500)", "Yellow (#FFD166)", "Green (#3DDC97)", "Cyan (#35D0D6)", "Blue (#4EA1FF)", "Purple (#B388FF)", "Pink (#FF7EB6)"])
        self.segment_color_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        color_row.addWidget(self.segment_color_combo, 1)
        self.btn_apply_segment_style = QPushButton("Apply")
        self.btn_apply_segment_style.clicked.connect(self._apply_segment_style)
        color_row.addWidget(self.btn_apply_segment_style)
        cw = QWidget(); cw.setLayout(color_row); ga.addWidget(cw)

        flags_row = QHBoxLayout(); flags_row.setSpacing(10)
        self.segment_visible_chk = QCheckBox("Visible")
        self.segment_visible_chk.setChecked(True)
        self.segment_visible_chk.toggled.connect(self._apply_segment_visibility)
        flags_row.addWidget(self.segment_visible_chk)
        self.segment_locked_chk = QCheckBox("Lock (protect from edits)")
        self.segment_locked_chk.setChecked(False)
        self.segment_locked_chk.toggled.connect(self._apply_segment_locked)
        flags_row.addWidget(self.segment_locked_chk)
        flags_row.addStretch(1)
        fw = QWidget(); fw.setLayout(flags_row); ga.addWidget(fw)

        op_row = QHBoxLayout(); op_row.setSpacing(6)
        lbl_sop = QLabel("Segment opacity:")
        lbl_sop.setMinimumWidth(100)
        op_row.addWidget(lbl_sop)
        self.segment_opacity_slider = QSlider(Qt.Orientation.Horizontal); self.segment_opacity_slider.setRange(0,100); self.segment_opacity_slider.setValue(40)
        self.segment_opacity_slider.valueChanged.connect(self._apply_segment_opacity)
        op_row.addWidget(self.segment_opacity_slider, 1)
        opw = QWidget(); opw.setLayout(op_row); ga.addWidget(opw)

        fsegs.addWidget(sec_active)

        # --- Overlay display (collapsible) ---
        sec_overlay = _CollapsibleSection("Overlay display", expanded=True)
        go = sec_overlay.content_layout()

        op_row2 = QHBoxLayout(); op_row2.setSpacing(6)
        lbl_gop = QLabel("Global overlay:")
        lbl_gop.setMinimumWidth(100)
        op_row2.addWidget(lbl_gop)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal); self.opacity_slider.setRange(0,100); self.opacity_slider.setValue(40)
        self.opacity_slider.valueChanged.connect(self._schedule_view_refresh)
        op_row2.addWidget(self.opacity_slider, 1)
        opw2 = QWidget(); opw2.setLayout(op_row2); go.addWidget(opw2)

        mode_row = QHBoxLayout(); mode_row.setSpacing(6)
        lbl_mode = QLabel("Overlay mode:")
        lbl_mode.setMinimumWidth(100)
        mode_row.addWidget(lbl_mode)
        self.overlay_mode_combo = QComboBox()
        self.overlay_mode_combo.addItems(["Fill + Contour", "Fill only", "Contour only"])
        self.overlay_mode_combo.currentIndexChanged.connect(self._schedule_view_refresh)
        mode_row.addWidget(self.overlay_mode_combo, 1)
        mw = QWidget(); mw.setLayout(mode_row); go.addWidget(mw)

        self.protect_other_labels_chk = QCheckBox("Protect other labels when painting")
        self.protect_other_labels_chk.setChecked(True)
        self.protect_other_labels_chk.setToolTip("When enabled, brush/shape edits only modify the active segment and do not overwrite other segment labels.")
        go.addWidget(self.protect_other_labels_chk)

        self.chk_show_slice_labels = QCheckBox("Show slice labels (hover tooltip)")
        self.chk_show_slice_labels.setChecked(False)
        self.chk_show_slice_labels.setToolTip("When enabled, labeled points/structures on slices show a tooltip on hover. Right-click a slice to add a label.")
        self.chk_show_slice_labels.toggled.connect(self._on_toggle_slice_labels)
        go.addWidget(self.chk_show_slice_labels)

        self.chk_show_segment_tooltips = QCheckBox("Show segment / organ name on hover")
        self.chk_show_segment_tooltips.setChecked(False)
        self.chk_show_segment_tooltips.setToolTip(
            "When enabled, hovering over a labeled voxel shows its segment name (for example, "
            "an organ name supplied with a TotalSegmentator result)."
        )
        self.chk_show_segment_tooltips.toggled.connect(self._on_toggle_segment_tooltips)
        go.addWidget(self.chk_show_segment_tooltips)

        self.btn_export_slice_labels = QPushButton("Export Labels (CSV/XLSX)")
        self.btn_export_slice_labels.clicked.connect(self._export_slice_labels)
        go.addWidget(self.btn_export_slice_labels)

        fsegs.addWidget(sec_overlay)

        # --- Segments list (collapsible) ---
        sec_list = _CollapsibleSection("Segments list", expanded=True)
        gl = sec_list.content_layout()

        self.segment_table = QTableWidget(0, 6)
        self.segment_table.setHorizontalHeaderLabels(["Lbl", "Name", "Visible", "Opacity", "Color", "Lock"])
        self.segment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.segment_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.segment_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.segment_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.segment_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.segment_table.setMinimumHeight(220)
        self.segment_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.segment_table.verticalHeader().setDefaultSectionSize(26)
        self.segment_table.setAlternatingRowColors(True)
        self.segment_table.itemSelectionChanged.connect(self._on_segment_table_selection)
        self.segment_table.itemChanged.connect(self._on_segment_table_item_changed)
        gl.addWidget(self.segment_table, 1)

        seg_table_btn_row = QHBoxLayout(); seg_table_btn_row.setSpacing(6)
        self.btn_seg_show_all = QPushButton("Show All")
        self.btn_seg_show_all.clicked.connect(lambda: self._set_all_segments_visible(True))
        self.btn_seg_hide_all = QPushButton("Hide All")
        self.btn_seg_hide_all.clicked.connect(lambda: self._set_all_segments_visible(False))
        self.btn_seg_refresh = QPushButton("Refresh")
        self.btn_seg_refresh.clicked.connect(self._sync_segment_table)
        seg_table_btn_row.addWidget(self.btn_seg_show_all)
        seg_table_btn_row.addWidget(self.btn_seg_hide_all)
        seg_table_btn_row.addWidget(self.btn_seg_refresh)
        seg_table_btn_w = QWidget(); seg_table_btn_w.setLayout(seg_table_btn_row)
        gl.addWidget(seg_table_btn_w)

        seg_table_btn_row2 = QHBoxLayout(); seg_table_btn_row2.setSpacing(6)
        self.btn_seg_delete = QPushButton("Delete")
        self.btn_seg_delete.setToolTip("Delete the selected segment and remove its label voxels from the mask.")
        self.btn_seg_delete.clicked.connect(self._delete_selected_segment)
        self.btn_seg_merge = QPushButton("Merge...")
        self.btn_seg_merge.setToolTip("Merge the selected segment's voxels into another label, then remove the selected segment.")
        self.btn_seg_merge.clicked.connect(self._merge_selected_segment)
        self.btn_seg_toggle_lock = QPushButton("Lock/Unlock")
        self.btn_seg_toggle_lock.clicked.connect(self._toggle_selected_segment_lock)
        seg_table_btn_row2.addWidget(self.btn_seg_delete)
        seg_table_btn_row2.addWidget(self.btn_seg_merge)
        seg_table_btn_row2.addWidget(self.btn_seg_toggle_lock)
        seg_table_btn_w2 = QWidget(); seg_table_btn_w2.setLayout(seg_table_btn_row2)
        gl.addWidget(seg_table_btn_w2)

        fsegs.addWidget(sec_list)

        # --- Stats ---
        self.stats_label = QLabel("Mask: empty")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color: #666; font-size: 11px; padding: 2px 2px;")
        fsegs.addWidget(self.stats_label)
        self.btn_segment_stats = QPushButton("Compute Segment Stats")
        self.btn_segment_stats.clicked.connect(self._show_segment_stats)
        fsegs.addWidget(self.btn_segment_stats)

        fsegs.addStretch(1)
        seg_scroll.setWidget(seg_scroll_content)
        fsegs_outer.addWidget(seg_scroll)
        right_tabs.addTab(tab_segments, "Segments")

        tab_loc = QWidget()
        floc = QFormLayout(tab_loc)
        floc.setContentsMargins(8, 8, 8, 8)
        floc.setSpacing(6)
        self.coord_label = QLabel("Cursor: -")
        self.coord_label.setWordWrap(True)
        floc.addRow(self.coord_label)
        self.landmark_list = QComboBox()
        floc.addRow("Landmarks:", self.landmark_list)
        lm_row = QHBoxLayout()
        self.btn_add_landmark = QPushButton("Add Landmark")
        self.btn_add_landmark.clicked.connect(self._add_landmark_at_crosshair)
        self.btn_export_landmarks = QPushButton("Export")
        self.btn_export_landmarks.clicked.connect(self._export_landmarks)
        lm_row.addWidget(self.btn_add_landmark); lm_row.addWidget(self.btn_export_landmarks)
        lw = QWidget(); lw.setLayout(lm_row); floc.addRow(lw)
        right_tabs.addTab(tab_loc, "Localise")

        tab_export = QWidget()
        fexp = QFormLayout(tab_export)
        fexp.setContentsMargins(8, 8, 8, 8)
        fexp.setSpacing(6)
        self.btn_export_mask = QPushButton("Export Mask (.npy)")
        self.btn_export_mask.clicked.connect(self._export_mask)
        fexp.addRow(self.btn_export_mask)
        self.btn_export_nifti = QPushButton("Export NIfTI Labelmap (.nii.gz)")
        self.btn_export_nifti.clicked.connect(self._export_nifti)
        fexp.addRow(self.btn_export_nifti)
        self.btn_export_active_segment = QPushButton("Export Active Segment Mask (.nii.gz)")
        self.btn_export_active_segment.setToolTip("Save only the selected segment as a binary NIfTI mask, preserving the current patient geometry.")
        self.btn_export_active_segment.clicked.connect(self._export_active_segment_nifti)
        fexp.addRow(self.btn_export_active_segment)
        self.btn_export_nrrd = QPushButton("Export NRRD (.nrrd)")
        self.btn_export_nrrd.clicked.connect(self._export_nrrd)
        fexp.addRow(self.btn_export_nrrd)
        self.btn_export_dicom_seg = QPushButton("Export DICOM SEG (.dcm)")
        self.btn_export_dicom_seg.clicked.connect(self._export_dicom_seg)
        fexp.addRow(self.btn_export_dicom_seg)
        self.btn_export_slice_pngs = QPushButton("Export Segmented Slices (PNG)")
        self.btn_export_slice_pngs.clicked.connect(self._export_segmented_slice_pngs)
        fexp.addRow(self.btn_export_slice_pngs)
        self.btn_save_session = QPushButton("Save Session (.seg.npz)")
        self.btn_save_session.clicked.connect(self._save_segmentation_session)
        fexp.addRow(self.btn_save_session)
        self.btn_load_session = QPushButton("Load Session (.seg.npz)")
        self.btn_load_session.clicked.connect(self._load_segmentation_session)
        fexp.addRow(self.btn_load_session)
        self.btn_export_labels = QPushButton("Export Labels+Meta")
        self.btn_export_labels.clicked.connect(self._export_labels_bundle)
        fexp.addRow(self.btn_export_labels)
        self.btn_export_stl = QPushButton("Export Surface (STL/OBJ/PLY/VTK)")
        self.btn_export_stl.clicked.connect(self._export_surface)
        fexp.addRow(self.btn_export_stl)
        self.btn_import_mask = QPushButton("Import Mask (NIfTI/NRRD/NPZ/NPY)")
        self.btn_import_mask.clicked.connect(self._import_mask_file)
        fexp.addRow(self.btn_import_mask)
        right_tabs.addTab(tab_export, "Export")

        right_layout.addWidget(right_tabs, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([260, 840, 340])

        # toggle handlers
        self.btn_toggle_left.toggled.connect(left_panel.setVisible)
        self.btn_toggle_right.toggled.connect(right_panel.setVisible)
        left_panel.hide()
        right_panel.hide()
        splitter.setStretchFactor(1, 1)

        self._left_panel = left_panel
        self._right_panel = right_panel
        self._seed = None  # (z,y,x)
        if prepared_volume is not None:
            # The constructor performs one final render after all signals are wired.
            self._install_prepared_volume(prepared_volume, refresh=False)
        elif not self._defer_volume_build and self.images:
            self.prepare_volume_async()
        elif self._defer_volume_build:
            self.status.setText("Volume preparation has not started yet.")
        else:
            self._build_volume()
        self._wire()
        self._refresh_all()
        self._apply_style()

    def stop_all_cine(self) -> None:
        """Stop cine playback on every view (used before close / reload)."""
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            if v is None:
                continue
            try:
                if v.is_cine_playing():
                    v.stop_cine()
            except Exception:
                pass

    def any_cine_playing(self) -> bool:
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            if v is None:
                continue
            try:
                if v.is_cine_playing():
                    return True
            except Exception:
                pass
        return False

    def hideEvent(self, event):
        # Don't keep stepping sliders in a view the user cannot see.
        try:
            self.stop_all_cine()
        except Exception:
            pass
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        # First show: refresh after layout settles so slice images render at correct size.
        if not getattr(self, '_initial_refresh_done', False):
            self._initial_refresh_done = True
            QTimer.singleShot(0, self._safe_initial_refresh)
            QTimer.singleShot(80, self._safe_initial_refresh)

    def _safe_initial_refresh(self):
        try:
            if self.volume is not None:
                self._refresh_all()
        except Exception:
            pass

    def set_rotation_behavior(self, behavior: str) -> None:
        """Update how later segmentation-view rotations are handled."""
        self._rotation_behavior = (
            behavior if behavior in _ROTATION_BEHAVIORS else ROTATION_BEHAVIOR_ASK
        )

    def _apply_style(self):
        self._theme = "light"
        self.apply_theme("light")

    @staticmethod
    def _ensure_readable_tooltip_style() -> None:
        """Set an explicit high-contrast style for Qt's shared tooltip window."""
        app = QApplication.instance()
        if app is None:
            return
        rule = (
            "QToolTip { color: #f8fafc; background-color: #202833; "
            "border: 1px solid #718096; padding: 5px 7px; }"
        )
        current = app.styleSheet() or ""
        if rule not in current:
            app.setStyleSheet(f"{current.rstrip()}\n{rule}".strip())

    def apply_theme(self, theme: str) -> None:
        """Apply dark/light theme. Image display areas remain dark."""
        self._ensure_readable_tooltip_style()
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        dark = self._theme == "dark"
        if dark:
            self.setStyleSheet("""
                QWidget { background-color: #2f333b; color: #e4e8ee; font-size: 12px; }
                QLabel { background: transparent; color: #e4e8ee; }
                QSlider::groove:horizontal { height: 5px; background: #5e6875; border-radius: 2px; }
                QSlider::handle:horizontal { background: #e8edf3; border: 2px solid #7fb2e8; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #272b32; color: #e6eaef; border: 1px solid #5f6978; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #3d4450; color: #e6eaef; border: 1px solid #6a7585; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #4a5260; border-color: #8ab7e6; }
                QGroupBox { border: 1px solid #5d6776; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #2b2f37; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #e9edf2; }
                QTabWidget::pane { border: 1px solid #596373; background: #2f333b; }
                QTabBar::tab { background: #3a404a; color: #d8dee7; padding: 6px 10px; border: 1px solid #596373; border-bottom: none; }
                QTabBar::tab:selected { background: #454d59; color: #edf1f5; }
                QTextEdit, QPlainTextEdit { background: #272b32; color: #e4e8ee; border: 1px solid #5f6978; }
                QProgressBar { border: 1px solid #5f6978; border-radius: 4px; background: #272b32; text-align: center; color: #e4e8ee; }
                QProgressBar::chunk { background: #5a93d1; }
                QScrollArea { background: #2f333b; border: none; }
                QCheckBox { color: #e4e8ee; }
            """)
            title_c = "#edf1f6"; sub_c = "#e3e8ee"; muted = "#c5ced8"; hint = "#b7c2cf"; help_c = "#dbe2ea"
        else:
            # Light "old skool" style: only DICOM image areas stay dark.
            self.setStyleSheet("""
                QWidget { background-color: #f5f7fa; color: #1f2a33; font-size: 12px; }
                QLabel { background: transparent; color: #1f2a33; }
                QSlider::groove:horizontal { height: 5px; background: #c8d5e3; border-radius: 2px; }
                QSlider::handle:horizontal { background: #ffffff; border: 2px solid #4a90e2; width: 12px; margin: -5px 0; border-radius: 7px; }
                QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 4px 6px; }
                QPushButton { background: #f2f5f8; color: #1f2a33; border: 1px solid #bfcad7; border-radius: 4px; padding: 6px 10px; }
                QPushButton:hover { background: #e6eef8; border-color: #4a90e2; }
                QGroupBox { border: 1px solid #ccd7e3; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: 600; background-color: #fbfcfe; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #243242; }
                QTabWidget::pane { border: 1px solid #ccd7e3; background: #f5f7fa; }
                QTabBar::tab { background: #e9eef4; color: #415266; padding: 6px 10px; border: 1px solid #ccd7e3; border-bottom: none; }
                QTabBar::tab:selected { background: #f7f9fc; color: #1f2a33; }
                QTextEdit, QPlainTextEdit { background: #ffffff; color: #1f2a33; border: 1px solid #bfcad7; }
                QProgressBar { border: 1px solid #bfcad7; border-radius: 4px; background: #ffffff; text-align: center; color: #1f2a33; }
                QProgressBar::chunk { background: #4a90e2; }
                QScrollArea { background: #f5f7fa; border: none; }
                QCheckBox { color: #1f2a33; }
            """)
            title_c = "#1f2a33"; sub_c = "#243242"; muted = "#5f6f82"; hint = "#6b7c90"; help_c = "#334455"

        # Icons retain contrast in both themes; text is available as tooltips.
        icon_color = "#e4e8ee" if dark else "#1f2a33"
        self.btn_undo.setIcon(app_icons.icon_undo(icon_color))
        self.btn_redo.setIcon(app_icons.icon_redo(icon_color))
        self.btn_toggle_left.setIcon(app_icons.icon_panel_left(icon_color))
        self.btn_toggle_right.setIcon(app_icons.icon_panel_right(icon_color))

        # Image labels must remain dark (DICOM display) in both themes.
        for view in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None),
                     getattr(self, 'view_axial', None), getattr(self, 'view_coronal', None), getattr(self, 'view_sagittal', None)):
            if view is None:
                continue
            try:
                style_image_labels(view)
            except Exception:
                pass

        # Update known labels with hardcoded dark-theme colors.
        label_styles = {
            'workspace_title_label': f"font-size: 15px; font-weight: 700; color: {title_c}; background: transparent;",
            'draw_help_label': f"color: {help_c}; font-size: 11px; background: transparent;",
            'ai_title_label': f"font-weight: 700; color: {sub_c}; background: transparent;",
            'status': f"color: {muted}; padding: 4px; background: transparent;",
            'ai_status_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'ai_job_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'instruction_label': f"color: {help_c}; background: transparent;",
            'coord_label': f"color: {muted}; font-size: 11px; background: transparent;",
            'stats_label': f"color: {sub_c}; background: transparent;",
            'stats_detail': f"color: {muted}; font-size: 11px; background: transparent;",
        }
        for name, style in label_styles.items():
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.setStyleSheet(style)
                except Exception:
                    pass

        # Best-effort: fix other hardcoded inline-styled labels in this dialog.
        if not dark:
            remap = {
                '#e8f3ff': title_c, '#d7ecff': sub_c, '#9fb3c8': muted, '#7f8a96': hint, '#c8d7e6': help_c,
                '#f5f8fc': title_c, '#eef3f8': sub_c, '#d5dde7': muted, '#c8d2de': hint, '#e6ebf2': help_c,
                '#edf1f6': title_c, '#e3e8ee': sub_c, '#c5ced8': muted, '#b7c2cf': hint, '#dbe2ea': help_c,
                '#dce7f2': '#1f2a33', '#f1f3f6': '#1f2a33', '#e4e8ee': '#1f2a33',
            }
        else:
            remap = {
                '#e8f3ff': title_c, '#d7ecff': sub_c, '#9fb3c8': muted, '#7f8a96': hint, '#c8d7e6': help_c,
                '#dce7f2': '#e4e8ee', '#1f2a33': '#e4e8ee', '#243242': sub_c, '#334455': help_c,
                '#5f6f82': muted, '#6b7c90': hint, '#415266': '#d8dee7', '#44566b': '#d8dee7',
            }
        try:
            from PySide6.QtWidgets import QLabel as _QLabel
            for lbl in self.findChildren(_QLabel):
                ss = lbl.styleSheet()
                if not ss:
                    continue
                if 'background: #000' in ss or 'background:#000' in ss:
                    continue
                new_ss = ss
                for old_c, new_c in remap.items():
                    new_ss = new_ss.replace(old_c, new_c)
                if new_ss != ss:
                    lbl.setStyleSheet(new_ss)
        except Exception:
            pass

        # Re-apply key labels after best-effort remap.
        for name, style in label_styles.items():
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.setStyleSheet(style)
                except Exception:
                    pass

        # Keep bottom status hidden (user correction).
        try:
            self.status.setMaximumHeight(0)
            self.status.setVisible(False)
        except Exception:
            pass

        # Tab-bar scroll arrows are QToolButtons; keep them visible in both themes.
        from .tab_scroll import style_tab_scroll_buttons
        try:
            style_tab_scroll_buttons(self, self._theme)
        except Exception:
            pass

    # ------------------------------------------------------------------ segment model helpers
    def _sync_segment_combo(self):
        if not hasattr(self, 'segment_combo'):
            return
        self.segment_combo.blockSignals(True)
        self.segment_combo.clear()
        if self.seg_model is None:
            self.segment_combo.addItem("(no segment)", 0)
        else:
            for label, seg in sorted(self.seg_model.segments.items()):
                name = _display_segment_name(getattr(seg, "name", "")) or f"Segment {label}"
                text = f"{name}  ·  ID {int(label)}"
                self.segment_combo.addItem(text, label)
                self.segment_combo.setItemData(
                    self.segment_combo.count() - 1,
                    f"{name} (segment label {int(label)})",
                    Qt.ItemDataRole.ToolTipRole,
                )
            # select active
            idx = self.segment_combo.findData(self.seg_model.active_label)
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
        self.segment_combo.blockSignals(False)
        self._sync_segment_style_fields()
        self._sync_segment_table()

    def _sync_segment_table(self):
        if not hasattr(self, 'segment_table') or self.segment_table is None:
            return
        table = self.segment_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            if self.seg_model is None:
                return
            active = int(getattr(self.seg_model, 'active_label', 0))
            for label, seg in sorted(self.seg_model.segments.items()):
                row = table.rowCount()
                table.insertRow(row)
                it_label = QTableWidgetItem(str(int(label)))
                it_label.setData(Qt.ItemDataRole.UserRole, int(label))
                it_label.setFlags((it_label.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)

                it_name = QTableWidgetItem(str(seg.name))
                it_name.setData(Qt.ItemDataRole.UserRole, int(label))
                it_name.setFlags(it_name.flags() | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)

                it_vis = QTableWidgetItem("")
                it_vis.setData(Qt.ItemDataRole.UserRole, int(label))
                it_vis.setFlags((it_vis.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                it_vis.setCheckState(Qt.CheckState.Checked if bool(getattr(seg, 'visible', True)) else Qt.CheckState.Unchecked)

                it_op = QTableWidgetItem(f"{int(round(float(getattr(seg, 'opacity', 0.35)) * 100))}%")
                it_op.setData(Qt.ItemDataRole.UserRole, int(label))
                it_op.setFlags((it_op.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)

                it_color = QTableWidgetItem(str(getattr(seg, 'color', '#3DDC97')))
                it_color.setData(Qt.ItemDataRole.UserRole, int(label))
                it_color.setFlags((it_color.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                try:
                    c = QColor(str(getattr(seg, 'color', '#3DDC97')))
                    if c.isValid():
                        it_color.setForeground(c)
                except Exception:
                    pass

                it_lock = QTableWidgetItem("")
                it_lock.setData(Qt.ItemDataRole.UserRole, int(label))
                it_lock.setFlags((it_lock.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled) & ~Qt.ItemFlag.ItemIsEditable)
                it_lock.setCheckState(Qt.CheckState.Checked if bool(getattr(seg, 'locked', False)) else Qt.CheckState.Unchecked)

                table.setItem(row, 0, it_label)
                table.setItem(row, 1, it_name)
                table.setItem(row, 2, it_vis)
                table.setItem(row, 3, it_op)
                table.setItem(row, 4, it_color)
                table.setItem(row, 5, it_lock)
                if int(label) == active:
                    table.selectRow(row)
        finally:
            table.blockSignals(False)

    def _on_segment_table_selection(self):
        """Select and immediately render the clicked organ from the source labelmap."""
        if self.seg_model is None or not hasattr(self, 'segment_table'):
            return
        items = self.segment_table.selectedItems()
        if not items:
            return
        item = self.segment_table.item(items[0].row(), 0)
        if item is None:
            return
        try:
            label = int(item.data(Qt.ItemDataRole.UserRole))
        except (TypeError, ValueError):
            return
        if label != int(getattr(self.seg_model, 'active_label', -1)):
            idx = self.segment_combo.findData(label) if hasattr(self, 'segment_combo') else -1
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
            else:
                self._sync_mask_to_model()
                self.seg_model.set_active(label)
                self._sync_mask_from_model()
                self._sync_segment_style_fields()
                self._sync_segment_table()
                self._refresh_all()
        if np.any(np.asarray(self.seg_model.labels) == label):
            self._open_threejs_preview(segment_label=label)
        else:
            self.status.setText("This organ has no voxels in the current segmentation, so there is no surface to render.")

    def _set_all_segments_visible(self, visible: bool):
        if self.seg_model is None:
            return
        for seg in self.seg_model.segments.values():
            seg.visible = bool(visible)
        if hasattr(self, 'segment_visible_chk'):
            self.segment_visible_chk.blockSignals(True)
            try:
                active = self.seg_model.segments.get(self.seg_model.active_label)
                if active is not None:
                    self.segment_visible_chk.setChecked(bool(active.visible))
            except Exception:
                pass
            self.segment_visible_chk.blockSignals(False)
        self._sync_segment_table()
        self._refresh_all()

    def _on_segment_table_item_changed(self, item):
        if getattr(self, '_syncing_segment_table', False) or self.seg_model is None or item is None:
            return
        table = getattr(self, 'segment_table', None)
        if table is None:
            return
        row = item.row()
        col = item.column()
        it0 = table.item(row, 0)
        if it0 is None:
            return
        label = it0.data(Qt.ItemDataRole.UserRole)
        try:
            label = int(label)
        except Exception:
            return
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        if col == 1:
            name = str(item.text()).strip() or f"Segment {label}"
            seg.name = name
            self._syncing_segment_table = True
            try:
                self._sync_segment_combo()
            finally:
                self._syncing_segment_table = False
            self._sync_segment_style_fields()
            self.status.setText(f"Renamed segment {label} to '{name}'.")
        elif col == 2:
            seg.visible = (item.checkState() == Qt.CheckState.Checked)
            if hasattr(self, 'segment_visible_chk') and int(getattr(self.seg_model, 'active_label', -1)) == label:
                self.segment_visible_chk.blockSignals(True)
                self.segment_visible_chk.setChecked(bool(seg.visible))
                self.segment_visible_chk.blockSignals(False)
            self._refresh_all()
        elif col == 5:
            seg.locked = (item.checkState() == Qt.CheckState.Checked)
            if hasattr(self, 'segment_locked_chk') and int(getattr(self.seg_model, 'active_label', -1)) == label:
                self.segment_locked_chk.blockSignals(True)
                self.segment_locked_chk.setChecked(bool(seg.locked))
                self.segment_locked_chk.blockSignals(False)
            self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _selected_segment_label_from_table(self):
        table = getattr(self, 'segment_table', None)
        if table is None:
            return None
        items = table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        it0 = table.item(row, 0)
        if it0 is None:
            return None
        try:
            return int(it0.data(Qt.ItemDataRole.UserRole))
        except Exception:
            return None

    def _toggle_selected_segment_lock(self):
        if self.seg_model is None:
            return
        label = self._selected_segment_label_from_table()
        if label is None:
            label = int(getattr(self.seg_model, 'active_label', 0))
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        seg.locked = not bool(getattr(seg, 'locked', False))
        self._sync_segment_style_fields()
        self._sync_segment_table()
        self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _delete_selected_segment(self):
        if self.seg_model is None:
            return
        label = self._selected_segment_label_from_table()
        if label is None:
            notifications.information(self, "Delete segment", "Select a segment in the table first.")
            return
        seg = self.seg_model.segments.get(label)
        if seg is None:
            return
        if len(self.seg_model.segments) <= 1:
            notifications.information(self, "Delete segment", "Cannot delete the last remaining segment.")
            return

        model_ref = self.seg_model
        labels_source = model_ref.labels
        revision = self._segmentation_revision
        vox = self._count_array_value_background(
            labels_source, int(label), operation="Count segment"
        )
        if (vox is None or revision != self._segmentation_revision
                or self.seg_model is not model_ref or model_ref.labels is not labels_source):
            return
        res = notifications.question(
            self,
            "Delete segment",
            f"Delete segment [{label}] '{seg.name}'?\n\nThis will remove {vox} labeled voxel(s) from the mask.\nThis cannot be undone (except via Undo).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return
        if (revision != self._segmentation_revision
                or self.seg_model is not model_ref or model_ref.labels is not labels_source):
            self.status.setText("Segmentation changed during confirmation; delete was not started.")
            return
        history_snapshot = self._capture_edit_history(full=True)
        if history_snapshot is None or history_snapshot.get("_revision") != revision:
            self.status.setText("Segmentation changed while preparing undo; delete was not started.")
            return
        remaining_labels = sorted(key for key in model_ref.segments if int(key) != int(label))
        old_active = int(getattr(model_ref, "active_label", 1))
        new_active = old_active if old_active != int(label) else int(remaining_labels[0])

        def transform(arrays, progress=None):
            labels_result = arrays["labels"]
            flat = labels_result.flat
            elements = max(1, (8 * 1024 * 1024) // max(1, int(labels_result.dtype.itemsize)))
            total = max(1, (int(labels_result.size) + elements - 1) // elements)
            removed = 0
            for index, start in enumerate(range(0, int(labels_result.size), elements), start=1):
                stop = min(int(labels_result.size), start + elements)
                block = flat[start:stop]
                matches = block == int(label)
                removed += int(np.count_nonzero(matches))
                block[matches] = 0
                flat[start:stop] = block
                if progress:
                    progress(index, total, f"Removing segment {label}...")
            active_mask = _label_mask_background(
                labels_result, new_active, progress, description="active segment"
            )
            return labels_result, active_mask, removed

        def apply_result(result):
            labels_result, active_mask, removed = result
            if self.seg_model is not model_ref:
                return False
            model_ref.set_labels(labels_result, copy_data=False)
            model_ref.segments.pop(int(label), None)
            model_ref.active_label = new_active
            self.mask = active_mask
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
            self._update_stats(); self._refresh_all()
            self.maskChanged.emit(self.mask)
            self.status.setText(f"Deleted segment [{label}] '{seg.name}' ({removed} voxels removed).")
            return True

        self._run_segmentation_array_transform(
            {"labels": labels_source}, transform, apply_result,
            operation="Delete segment", history_snapshot=history_snapshot,
        )

    def _merge_selected_segment(self):
        if self.seg_model is None:
            return
        src_label = self._selected_segment_label_from_table()
        if src_label is None:
            notifications.information(self, "Merge segment", "Select a source segment in the table first.")
            return
        model_ref = self.seg_model
        src_seg = model_ref.segments.get(src_label)
        if src_seg is None:
            return
        targets = [(int(label), seg) for label, seg in sorted(model_ref.segments.items())
                   if int(label) != int(src_label)]
        if not targets:
            notifications.information(self, "Merge segment", "No other segment to merge into.")
            return
        items = [f"[{label}] {seg.name}" for label, seg in targets]
        from PySide6.QtWidgets import QInputDialog
        choice, ok = QInputDialog.getItem(
            self, "Merge segment", f"Merge [{src_label}] '{src_seg.name}' into:", items, 0, False
        )
        if not ok or not choice:
            return
        try:
            tgt_label = int(str(choice).split(']')[0].lstrip('[').strip())
        except Exception:
            notifications.warning(self, "Merge segment", "Could not parse target segment.")
            return
        if tgt_label == int(src_label) or tgt_label not in model_ref.segments:
            return
        tgt_seg = model_ref.segments.get(tgt_label)
        labels_source = model_ref.labels
        revision = self._segmentation_revision
        vox = self._count_array_value_background(
            labels_source, int(src_label), operation="Count merge source"
        )
        if (vox is None or revision != self._segmentation_revision
                or self.seg_model is not model_ref or model_ref.labels is not labels_source):
            return
        res = notifications.question(
            self,
            "Merge segment",
            f"Merge [{src_label}] '{src_seg.name}' into [{tgt_label}] '{getattr(tgt_seg, 'name', tgt_label)}'?\n\n"
            f"This will relabel {vox} voxel(s) and remove source segment [{src_label}].",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return
        if (revision != self._segmentation_revision
                or self.seg_model is not model_ref or model_ref.labels is not labels_source):
            self.status.setText("Segmentation changed during confirmation; merge was not started.")
            return
        history_snapshot = self._capture_edit_history(full=True)
        if history_snapshot is None or history_snapshot.get("_revision") != revision:
            self.status.setText("Segmentation changed while preparing undo; merge was not started.")
            return
        old_active = int(getattr(model_ref, "active_label", tgt_label))
        new_active = int(tgt_label) if old_active == int(src_label) else old_active

        def transform(arrays, progress=None):
            labels_result = arrays["labels"]
            flat = labels_result.flat
            elements = max(1, (8 * 1024 * 1024) // max(1, int(labels_result.dtype.itemsize)))
            total = max(1, (int(labels_result.size) + elements - 1) // elements)
            relabeled = 0
            for index, start in enumerate(range(0, int(labels_result.size), elements), start=1):
                stop = min(int(labels_result.size), start + elements)
                block = flat[start:stop]
                matches = block == int(src_label)
                relabeled += int(np.count_nonzero(matches))
                block[matches] = int(tgt_label)
                flat[start:stop] = block
                if progress:
                    progress(index, total, f"Merging segment {src_label} into {tgt_label}...")
            active_mask = _label_mask_background(
                labels_result, new_active, progress, description="active segment"
            )
            return labels_result, active_mask, relabeled

        def apply_result(result):
            labels_result, active_mask, relabeled = result
            if self.seg_model is not model_ref:
                return False
            model_ref.set_labels(labels_result, copy_data=False)
            model_ref.segments.pop(int(src_label), None)
            model_ref.active_label = new_active
            self.mask = active_mask
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
            self._update_stats(); self._refresh_all()
            self.maskChanged.emit(self.mask)
            self.status.setText(
                f"Merged segment [{src_label}] into [{tgt_label}] ({relabeled} voxels relabeled)."
            )
            return True

        self._run_segmentation_array_transform(
            {"labels": labels_source}, transform, apply_result,
            operation="Merge segment", history_snapshot=history_snapshot,
        )

    def _sync_segment_style_fields(self):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        if hasattr(self, 'segment_name_edit'):
            self.segment_name_edit.blockSignals(True)
            self.segment_name_edit.setText(seg.name)
            self.segment_name_edit.blockSignals(False)
        if hasattr(self, 'segment_color_combo'):
            # try to select matching color
            target = (seg.color or '').upper()
            for i in range(self.segment_color_combo.count()):
                if target and target in self.segment_color_combo.itemText(i).upper():
                    self.segment_color_combo.setCurrentIndex(i)
                    break
        if hasattr(self, 'segment_visible_chk'):
            self.segment_visible_chk.blockSignals(True)
            self.segment_visible_chk.setChecked(bool(getattr(seg, 'visible', True)))
            self.segment_visible_chk.blockSignals(False)
        if hasattr(self, 'segment_locked_chk'):
            self.segment_locked_chk.blockSignals(True)
            self.segment_locked_chk.setChecked(bool(getattr(seg, 'locked', False)))
            self.segment_locked_chk.blockSignals(False)
        if hasattr(self, 'segment_opacity_slider'):
            self.segment_opacity_slider.blockSignals(True)
            try:
                op = int(round(float(getattr(seg, 'opacity', 0.35)) * 100))
            except Exception:
                op = 40
            self.segment_opacity_slider.setValue(max(0, min(100, op)))
            self.segment_opacity_slider.blockSignals(False)

    def _on_segment_changed(self, _index: int):
        if self.seg_model is None:
            return
        label = self.segment_combo.currentData()
        if label is None:
            return
        # save current active mask into model before switching
        self._sync_mask_to_model()
        self.seg_model.set_active(int(label))
        self._sync_mask_from_model()
        self._sync_segment_style_fields()
        self._sync_segment_table()
        self._refresh_all()

    def _add_segment(self):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        seg = self.seg_model.add_segment()
        self._sync_segment_combo()
        idx = self.segment_combo.findData(seg.label)
        if idx >= 0:
            self.segment_combo.setCurrentIndex(idx)
        self._sync_mask_from_model()
        self._refresh_all()

    def _quick_new_segment(self, base_name: str, color: str):
        if self.seg_model is None:
            return
        self._sync_mask_to_model()
        # find unique name
        existing = {s.name.lower() for s in self.seg_model.segments.values()}
        name = base_name
        n = 1
        while name.lower() in existing:
            n += 1
            name = f"{base_name} {n}"
        seg = self.seg_model.add_segment(name=name, color=color)
        self._sync_segment_combo()
        idx = self.segment_combo.findData(seg.label)
        if idx >= 0:
            self.segment_combo.setCurrentIndex(idx)
        self._sync_mask_from_model()
        # set mode to brush paint for convenience
        try:
            self.mode_combo.setCurrentText("Brush Paint (slice)")
        except Exception:
            pass
        self.status.setText(f"Active segment: {seg.name}. Draw on the scan to mark it (brush/shape tools).")
        self._refresh_all()

    def _apply_segment_style(self):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        name = self.segment_name_edit.text().strip() if hasattr(self, 'segment_name_edit') else ''
        if name:
            seg.name = name
        if hasattr(self, 'segment_color_combo'):
            text = self.segment_color_combo.currentText()
            # extract #RRGGBB
            if '#' in text:
                color = text.split('#')[-1].split(')')[0].strip()
                if len(color) == 6:
                    seg.color = '#' + color
        self._sync_segment_combo()
        self._refresh_all()
        self.status.setText(f"Updated segment: {seg.name} ({seg.color})")

    def _apply_segment_visibility(self, checked: bool):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        seg.visible = bool(checked)
        self._sync_segment_table()
        self._refresh_all()

    def _apply_segment_opacity(self, value: int):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        try:
            seg.opacity = max(0.0, min(1.0, float(value) / 100.0))
        except Exception:
            seg.opacity = 0.35
        self._sync_segment_table()
        self._refresh_all()

    def _apply_segment_locked(self, checked: bool):
        if self.seg_model is None:
            return
        seg = self.seg_model.segments.get(self.seg_model.active_label)
        if seg is None:
            return
        seg.locked = bool(checked)
        self._sync_segment_table()
        self.status.setText(f"Segment '{seg.name}' {'locked' if seg.locked else 'unlocked'}.")

    def _remove_segment(self):
        if self.seg_model is None:
            return
        model_ref = self.seg_model
        label = int(model_ref.active_label)
        if label not in model_ref.segments:
            return
        if len(model_ref.segments) <= 1:
            notifications.information(self, "Remove segment", "Cannot remove the last remaining segment.")
            return
        labels_source = model_ref.labels
        revision = self._segmentation_revision
        history_snapshot = self._capture_edit_history(full=True)
        if (history_snapshot is None or history_snapshot.get("_revision") != revision
                or self.seg_model is not model_ref or model_ref.labels is not labels_source):
            self.status.setText("Segmentation changed while preparing undo; remove was not started.")
            return
        remaining = sorted(key for key in model_ref.segments if int(key) != label)
        new_active = int(remaining[0]) if remaining else 0

        def transform(arrays, progress=None):
            labels = arrays["labels"]
            flat = labels.flat
            elements = max(1, (8 * 1024 * 1024) // max(1, int(labels.dtype.itemsize)))
            total = max(1, (int(labels.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(labels.size), elements), start=1):
                stop = min(int(labels.size), start + elements)
                block = flat[start:stop]
                block[block == label] = 0
                flat[start:stop] = block
                if progress:
                    progress(index, total, f"Removing active segment {label}...")
            active_mask = _label_mask_background(labels, new_active, progress)
            return labels, active_mask

        def apply_result(result):
            labels_result, active_mask = result
            if self.seg_model is not model_ref:
                return False
            model_ref.set_labels(labels_result, copy_data=False)
            model_ref.segments.pop(label, None)
            model_ref.active_label = new_active
            self.mask = active_mask
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
            self._refresh_all(); self._update_stats(); self.maskChanged.emit(self.mask)
            self.status.setText(f"Removed segment [{label}].")
            return True

        self._run_segmentation_array_transform(
            {"labels": labels_source}, transform, apply_result,
            operation="Remove segment", history_snapshot=history_snapshot,
        )

    def _sync_mask_to_model(self, *, force_binary: bool = False):
        """Synchronize the editable mask into the model without large GUI work.

        Normal painting uses chunked worker-side label updates; imports can
        preserve a full multi-label mask. Source arrays are validated by both
        revision and identity before a worker result is installed.
        """
        if self.seg_model is None or self.mask is None or self._closing:
            return False
        model_ref = self.seg_model
        mask_ref = self.mask
        labels_ref = model_ref.labels
        if mask_ref.shape != labels_ref.shape:
            return False
        active_label = int(model_ref.ensure_active())
        protect = True
        try:
            if hasattr(self, "protect_other_labels_chk"):
                protect = bool(self.protect_other_labels_chk.isChecked())
        except Exception:
            pass
        revision = self._segmentation_revision
        chunk_bytes = 8 * 1024 * 1024

        def work(progress=None):
            mask_copy = _copy_array_background(mask_ref, progress, label="editable mask")
            labels_copy = _copy_array_background(labels_ref, progress, label="model label volume")
            total = max(1, (int(mask_copy.size) + max(1, chunk_bytes // max(1, mask_copy.dtype.itemsize)) - 1)
                        // max(1, chunk_bytes // max(1, mask_copy.dtype.itemsize)))
            elements = max(1, chunk_bytes // max(1, int(mask_copy.dtype.itemsize)))
            min_value = None
            max_value = None
            for start in range(0, int(mask_copy.size), elements):
                stop = min(int(mask_copy.size), start + elements)
                block = mask_copy.flat[start:stop]
                if block.size:
                    lo = np.min(block).item()
                    hi = np.max(block).item()
                    min_value = lo if min_value is None else min(min_value, lo)
                    max_value = hi if max_value is None else max(max_value, hi)
                if progress:
                    progress(0, total, "Checking mask labels...")
            is_binary_like = bool(force_binary or (
                min_value is None or (min_value >= 0 and max_value <= 1)
            ))

            if is_binary_like:
                labels_flat = labels_copy.flat
                mask_flat = mask_copy.flat
                label_elements = max(1, chunk_bytes // max(1, int(labels_copy.dtype.itemsize)))
                chunks = max(1, (int(labels_copy.size) + label_elements - 1) // label_elements)
                changed_mask = False
                for index, start in enumerate(range(0, int(labels_copy.size), label_elements), start=1):
                    stop = min(int(labels_copy.size), start + label_elements)
                    current = labels_flat[start:stop]
                    mask_block = np.asarray(mask_flat[start:stop])
                    active = mask_block > 0
                    if protect:
                        blocked = active & (current != 0) & (current != active_label)
                        if np.any(blocked):
                            mask_block[blocked] = 0
                            mask_copy.flat[start:stop] = mask_block
                            active[blocked] = False
                            changed_mask = True
                    current[(current == active_label) & (~active)] = 0
                    current[active & ((current == 0) | (current == active_label))] = active_label
                    labels_flat[start:stop] = current
                    if progress:
                        progress(index, chunks, "Synchronizing active segment labels...")
                return labels_copy, (mask_copy if changed_mask else None), ()

            labels_copy = np.clip(mask_copy, 0, 65535).astype(labels_copy.dtype, copy=False)
            unique_labels = tuple(int(value) for value in np.unique(mask_copy) if int(value) != 0)
            if progress:
                progress(1, 1, "Synchronizing multi-label mask...")
            return labels_copy, None, unique_labels

        try:
            result = self._run_array_task_sync(
                "Synchronize Segmentation",
                "Updating the segment label volume off the UI thread...",
                work,
            )
        except Exception as exc:
            self.status.setText(f"Could not synchronize segmentation labels: {exc}")
            return False
        if result is None:
            return False
        if (revision != self._segmentation_revision
                or self.seg_model is not model_ref
                or self.mask is not mask_ref
                or model_ref.labels is not labels_ref):
            self.status.setText("Segmentation changed during synchronization; please retry.")
            return False

        new_labels, adjusted_mask, unique_labels = result
        model_ref.labels = new_labels
        if adjusted_mask is not None:
            self.mask = adjusted_mask
        if unique_labels:
            try:
                from ..segmentation_model import SegmentDef
                palette = [
                    "#00ff66", "#ff4444", "#44aaff", "#ffcc00", "#ff66ff", "#00ffff",
                    "#ffaa44", "#88ff00", "#ff8844", "#99ddff", "#cc88ff", "#66ffcc",
                ]
                for value in unique_labels:
                    if value not in model_ref.segments:
                        model_ref.segments[value] = SegmentDef(
                            label=value,
                            name=f"Segment {value}",
                            color=palette[(max(1, value) - 1) % len(palette)],
                        )
                if model_ref.active_label not in model_ref.segments and model_ref.segments:
                    model_ref.active_label = sorted(model_ref.segments)[0]
            except Exception:
                pass
        self._invalidate_segment_report()
        return True

    def _sync_mask_from_model(self):
        if self.seg_model is None:
            return False
        return self._mask_from_model_labels()

    def _mask_from_model_labels(self, active_label=None):
        """Build the editable active-label mask in a worker thread."""
        model_ref = self.seg_model
        if model_ref is None or self._closing:
            return False
        try:
            if active_label is not None and int(active_label) in model_ref.segments:
                model_ref.active_label = int(active_label)
            active = int(model_ref.ensure_active())
            labels_ref = model_ref.labels
            shape = tuple(labels_ref.shape)
            revision = self._segmentation_revision
        except Exception:
            return False
        chunk_bytes = 8 * 1024 * 1024

        def work(progress=None):
            mask = np.empty(shape, dtype=np.uint8)
            elements = max(1, chunk_bytes // max(1, int(labels_ref.dtype.itemsize)))
            total = max(1, (int(labels_ref.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(labels_ref.size), elements), start=1):
                stop = min(int(labels_ref.size), start + elements)
                mask.flat[start:stop] = labels_ref.flat[start:stop] == active
                if progress:
                    progress(index, total, "Building active segment mask...")
            return mask

        try:
            mask = self._run_array_task_sync(
                "Switch Active Segment",
                "Preparing active segment mask off the UI thread...",
                work,
            )
        except Exception as exc:
            self.status.setText(f"Could not build active segment mask: {exc}")
            return False
        if mask is None:
            return False
        if (revision != self._segmentation_revision
                or self.seg_model is not model_ref
                or model_ref.labels is not labels_ref):
            self.status.setText("Segmentation changed while switching segments; please retry.")
            return False
        self.mask = mask
        return True

    def _active_label_value(self) -> int:
        if self.seg_model is None:
            return 1
        return int(self.seg_model.ensure_active())

    def _invalidate_segment_report(self) -> None:
        """Advance the data revision and cancel reports based on older labels."""
        self._segmentation_revision += 1
        handle = getattr(self, "_segment_report_task", None)
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass

    def _on_segmentation_data_changed(self, *_args) -> None:
        """Invalidate reports whose worker snapshot overlaps a later edit."""
        self._invalidate_segment_report()
        self._update_stats()

    def _snapshot_arrays_for_export(
        self,
        arrays: dict[str, np.ndarray | None],
        on_ready,
        *,
        operation: str = "Export",
    ):
        """Copy mutable source arrays in a cancellable worker before file I/O.

        The modal progress dialog prevents ordinary editing while the copy is
        in flight. A revision check on the GUI-thread completion callback also
        rejects snapshots if a programmatic or asynchronous edit overlapped it.
        This keeps large-volume copies off the GUI thread without letting an
        export consume a torn or stale segmentation.
        """
        from ..qt_tasks import run_background_task

        try:
            references = {
                str(name): None if array is None else np.asarray(array)
                for name, array in arrays.items()
            }
        except Exception as exc:
            notifications.warning(self, f"{operation} failed", f"Could not prepare data snapshot: {exc}")
            return None

        revision = self._segmentation_revision
        chunk_bytes = 8 * 1024 * 1024
        chunk_counts = {}
        for name, array in references.items():
            if array is None:
                chunk_counts[name] = 0
            else:
                elements_per_chunk = max(1, chunk_bytes // max(1, int(array.dtype.itemsize)))
                chunk_counts[name] = max(1, (int(array.size) + elements_per_chunk - 1) // elements_per_chunk)
        total_chunks = max(1, sum(chunk_counts.values()))

        def work(progress=None):
            snapshots = {}
            completed = 0
            for name, source in references.items():
                if source is None:
                    snapshots[name] = None
                    continue
                destination = np.empty(source.shape, dtype=source.dtype, order="C")
                elements_per_chunk = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))
                for start in range(0, int(source.size), elements_per_chunk):
                    stop = min(int(source.size), start + elements_per_chunk)
                    if progress:
                        progress(completed, total_chunks, f"Snapshotting {name} for {operation.lower()}...")
                    destination.flat[start:stop] = source.flat[start:stop]
                    completed += 1
                snapshots[name] = destination
            if progress:
                progress(total_chunks, total_chunks, f"Snapshot ready for {operation.lower()}.")
            return snapshots

        def ready(snapshots):
            if self._closing:
                return
            if revision != self._segmentation_revision:
                message = (
                    f"Segmentation changed while preparing {operation.lower()}; "
                    "no file was written. Please retry the export."
                )
                self.status.setText(message)
                notifications.warning(self, f"{operation} cancelled", message)
                return
            on_ready(snapshots)

        def failed(message):
            if not self._closing:
                notifications.warning(self, f"{operation} failed", str(message))

        def cancelled():
            if not self._closing:
                self.status.setText(f"{operation} cancelled before writing any files.")

        return run_background_task(
            self,
            title=f"Prepare {operation}",
            label="Copying segmentation data off the UI thread...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=total_chunks,
            cancellable=True,
            modal=True,
            minimum_duration_ms=0,
        )

    def _open_threejs_preview(self, *, include_visible: bool = False, include_all: bool = False, segment_label: int | None = None):
        """Reconstruct active, visible, or all labels as derived GLB surfaces."""
        if self.seg_model is None or self.geometry is None:
            notifications.information(self, "3D surface preview", "Load a volume and create or select a segment first.")
            return
        append_to_scene = False
        existing_preview = getattr(self, "_threejs_widget", None)
        existing_models = getattr(existing_preview, "_models_by_id", {})
        if existing_models:
            answer = notifications.question(
                self,
                "3D surface preview",
                f"The 3D view already contains {len(existing_models)} segment surface(s). "
                "Add the new surface(s) to the current view?\n\n"
                "Choose No to clear the current 3D view and render only this selection.",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if answer not in {
                QMessageBox.StandardButton.Yes,
                QMessageBox.StandardButton.No,
            }:
                return
            append_to_scene = answer == QMessageBox.StandardButton.Yes
        model_ref = self.seg_model
        active_label = int(segment_label if segment_label is not None else self._active_label_value())
        def segment_info(label, seg):
            from ..segmentation.rendering.threejs_groups import classify_segment_group
            name = str(getattr(seg, "name", f"Segment {label}"))
            from ..segmentation.rendering.organ_palette import organ_display_style
            color, _opacity = organ_display_style(name, str(getattr(seg, "color", "#d88770")))
            return (
                int(label), name, color,
                bool(getattr(seg, "visible", True)), classify_segment_group(name),
            )
        segment_catalog = {}
        if include_all:
            segment_catalog = {
                int(label): segment_info(label, seg)
                for label, seg in model_ref.segments.items()
            }
            segments = []
        elif include_visible:
            segments = [segment_info(label, seg) for label, seg in sorted(model_ref.segments.items())
                        if bool(getattr(seg, "visible", True))]
        else:
            segment = model_ref.segments.get(active_label)
            if segment is None:
                notifications.warning(self, "3D surface preview", "The active segment definition is unavailable.")
                return
            segments = [segment_info(active_label, segment)]
        if not include_all and not segments:
            notifications.information(self, "3D surface preview", "No segment definitions are available for preview.")
            return
        try:
            from ..segmentation.organ_reconstruction import grid_from_volume_geometry
            from ..segmentation.mesh_reconstruction import build_preview_organ_glb, preview_mesh_options
            from ..qt_tasks import run_background_task
            from ..segmentation.rendering.threejs_view import ThreeJSSurfacePane
        except Exception as exc:
            notifications.warning(
                self, "3D surface preview unavailable",
                f"Could not load the Three.js preview components: {exc}\nInstall the optional 3D requirements and restart MedView.",
            )
            return

        labels_ref = np.asarray(model_ref.labels)
        revision = self._segmentation_revision
        grid = grid_from_volume_geometry(self.geometry)
        options = preview_mesh_options(grid)
        self.btn_3d_preview.setEnabled(False)
        total_steps = 0 if include_all else max(1, 5 * len(segments))

        def work(progress=None):
            # Copy and reconstruct off-thread. A revision/stroke check on return
            # discards the preview if the source was edited during this snapshot.
            labels = np.array(labels_ref, copy=True)
            if labels.shape != grid.shape_zyx:
                raise ValueError("Segmentation labelmap and patient geometry shapes differ")
            results = []
            reconstruction_failures = []
            if include_all:
                from ..segmentation.rendering.threejs_groups import classify_segment_group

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
                nonzero = None
            else:
                selected_segments = segments
                nonzero = set(int(value) for value in np.unique(labels) if int(value) != 0)

            if not selected_segments:
                return [], reconstruction_failures
            worker_total_steps = max(1, 5 * len(selected_segments))
            if include_all and progress:
                progress(0, worker_total_steps, f"Found {len(selected_segments)} segment(s); building surfaces…")

            for index, (label, name, color, visible, group) in enumerate(selected_segments):
                if nonzero is not None and label not in nonzero:
                    continue
                mask = np.ascontiguousarray(labels == label, dtype=np.uint8)
                if not np.any(mask):
                    continue
                def report(value, maximum, text, offset=index):
                    if progress:
                        fraction = float(value) / max(1.0, float(maximum))
                        progress(
                            min(worker_total_steps, int(offset * 5 + round(fraction * 5))),
                            worker_total_steps,
                            text,
                        )
                try:
                    asset = build_preview_organ_glb(
                        mask, grid, organ_id=f"segment-{label}", name=name,
                        options=options, progress=report,
                    )
                except Exception as exc:
                    # A degenerate label should not abort other organs in an
                    # all-segments preview. Record it for diagnostics instead.
                    reconstruction_failures.append((name, str(exc)))
                    continue
                results.append((asset, label, name, color, visible, group))
            if not results:
                details = "; ".join(f"{name}: {message}" for name, message in reconstruction_failures[:5])
                raise ValueError("No selected organs could be reconstructed as surfaces." + (f" Details: {details}" if details else ""))
            return results, reconstruction_failures

        def done(work_result):
            results, reconstruction_failures = work_result
            self.btn_3d_preview.setEnabled(True)
            if (self._closing or self.seg_model is not model_ref
                    or self._segmentation_revision != revision
                    or bool(getattr(self, "_brush_stroke_dirty", False))
                    or (not include_visible and not include_all
                        and int(getattr(model_ref, "active_label", -1)) != active_label)):
                self.status.setText("The segmentation changed during reconstruction; discard this stale preview and run it again.")
                return
            if include_all and not results:
                self.status.setText("No segment definitions are available for preview.")
                notifications.information(
                    self,
                    "3D surface preview",
                    "No segment definitions are available for preview.",
                )
                return
            try:
                preview = getattr(self, "_threejs_widget", None)
                if preview is None:
                    preview = ThreeJSSurfacePane(self)
                    preview.pointPickedLPS.connect(self._on_3d_surface_pick)
                    preview.toggleMaximizeRequested.connect(
                        lambda: self._toggle_maximize(self.three_d_viewport)
                    )
                    if not self._view_layout.replace_view(self.three_d_viewport, preview):
                        raise RuntimeError("Could not attach the Three.js viewport to the MPR grid.")
                    self._threejs_widget = preview
                    self.three_d_viewport = preview
                from ..segmentation.rendering.organ_palette import organ_display_style
                preview.load_glbs(
                    [
                        (asset.glb_bytes, f"segment-{label}", name, color, 1.0, True, group,
                         organ_display_style(name, color)[1])
                        for asset, label, name, color, _visible, group in results
                    ],
                    append=append_to_scene,
                )
                self._sync_threejs_crosshair()
                face_count = sum(asset.face_count for asset, *_rest in results)
                qa_lines = []
                for asset, _label, name, _color, _visible, _group in results:
                    meta = asset.metadata if isinstance(asset.metadata, dict) else {}
                    qa_lines.append(
                        f"{name}: {asset.face_count:,} faces; watertight={asset.watertight}; "
                        f"{len(meta.get('warnings', []) or [])} reconstruction warning(s)"
                    )
                    for warning in (meta.get("warnings", []) or []):
                        qa_lines.append(f"  • {warning}")
                warning_count = sum(len((asset.metadata or {}).get("warnings", []) or []) for asset, *_ in results)
                qa_lines.extend(f"Not rendered — {name}: {message}" for name, message in reconstruction_failures)
                self.status.setToolTip("Display-mesh QA only; source segmentation is unchanged.\n" + "\n".join(qa_lines))
                skipped_text = f"; {len(reconstruction_failures)} organ(s) skipped (see status tooltip)" if reconstruction_failures else ""
                self.status.setText(
                    f"3D preview ready: {len(results)} segment(s), {face_count:,} faces; "
                    f"{warning_count} QA warning(s){skipped_text}; source segmentation unchanged."
                )
            except Exception as exc:
                notifications.warning(self, "3D preview failed", str(exc))

        def failed(message):
            self.btn_3d_preview.setEnabled(True)
            notifications.warning(self, "3D reconstruction failed", str(message))

        def cancelled():
            self.btn_3d_preview.setEnabled(True)
            self.status.setText("3D surface reconstruction cancelled.")

        title = ("Reconstruct All Segments" if include_all else
                 "Reconstruct Visible Surfaces" if include_visible else "Reconstruct Active Surface")
        label_text = (
            "Scanning the labelmap and preparing 3D surfaces…"
            if include_all
            else f"Building {len(segments)} segment surface(s)…"
        )
        self._threejs_task = run_background_task(
            self, title=title, label=label_text, fn=work, on_done=done,
            on_error=failed, on_cancel=cancelled, maximum=total_steps,
            cancellable=True, modal=False, minimum_duration_ms=350,
        )

    def _on_3d_segment_selected(self, segment_id: str) -> None:
        """Keep the segmentation tools' active label in sync with organ selection."""
        try:
            prefix, raw_label = str(segment_id).rsplit("-", 1)
            if prefix != "segment":
                return
            label = int(raw_label)
            index = self.segment_combo.findData(label)
            if index >= 0 and index != self.segment_combo.currentIndex():
                self.segment_combo.setCurrentIndex(index)
        except Exception:
            return

    def _on_3d_surface_pick(self, x: float, y: float, z: float) -> None:
        """Link a Three.js surface pick back to the orthogonal MPR crosshair."""
        if self.geometry is None or self.volume is None:
            return
        try:
            point = np.asarray((x, y, z), dtype=np.float64)
            zi, yi, xi = self.geometry.patient_to_voxel(point)
            zdim, ydim, xdim = self.volume.shape
            zi = int(np.clip(round(float(zi)), 0, zdim - 1))
            yi = int(np.clip(round(float(yi)), 0, ydim - 1))
            xi = int(np.clip(round(float(xi)), 0, xdim - 1))
            self._seed = (zi, yi, xi)
            for view, value in ((self.axial, zi), (self.coronal, yi), (self.sagittal, xi)):
                view.slider.blockSignals(True)
                view.slider.setValue(value)
                view.slider.blockSignals(False)
            self._update_seed_label()
            self._refresh_all()
        except Exception as exc:
            self.status.setText(f"Could not map 3D pick to MPR: {exc}")

    def _sync_threejs_crosshair(self) -> None:
        dialog = getattr(self, "_threejs_widget", None)
        if dialog is None or self.geometry is None:
            return
        seed = getattr(self, "_seed", None)
        if seed is None and self.volume is not None:
            seed = tuple((int(value) - 1) / 2.0 for value in self.volume.shape)
        if seed is None:
            return
        try:
            dialog.set_crosshair_lps(self.geometry.voxel_to_patient(*seed))
        except Exception:
            pass

    def _export_surface(self):
        if self.seg_model is None:
            return
        label = self._active_label_value()
        protect_other_labels = True
        try:
            protect_other_labels = bool(self.protect_other_labels_chk.isChecked())
        except Exception:
            pass
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Export surface mesh",
            f"segment_{label}.stl",
            "GLB (*.glb);;STL (*.stl);;OBJ (*.obj);;PLY (*.ply);;VTK (*.vtk)",
        )
        if not path:
            return
        # Keep references here; _snapshot_arrays_for_export copies them in a
        # worker while the modal progress UI prevents ordinary edits.
        labels_source = self.seg_model.labels
        mask_source = self.mask
        labels_snapshot = None
        mask_snapshot = None
        geometry = self.geometry
        segment_sidecar_metadata = self._segment_sidecar_metadata()
        export_segment = self.seg_model.segments.get(label)
        export_segment_name = str(getattr(export_segment, "name", f"Segment {label}"))

        def work(progress=None):
            import os
            destination = Path(path)
            temporary = destination.with_name(
                f"{destination.stem}.tmp{destination.suffix}"
            )
            try:
                if progress:
                    progress(0, 100, "Preparing surface mesh...")
                labels = labels_snapshot
                if mask_snapshot is not None and mask_snapshot.shape == labels.shape:
                    m_arr = mask_snapshot
                    try:
                        binary = int(m_arr.min()) >= 0 and int(m_arr.max()) <= 1
                    except Exception:
                        binary = False
                    if binary:
                        active = m_arr > 0
                        has_other = bool(np.any((labels != 0) & (labels != label)))
                        if not protect_other_labels or not has_other:
                            labels[(labels == label) & (~active)] = 0
                            labels[active] = label
                        else:
                            blocked = active & (labels != 0) & (labels != label)
                            safe = active & (~blocked)
                            labels[(labels == label) & (~safe)] = 0
                            labels[safe & ((labels == 0) | (labels == label))] = label
                    else:
                        labels[:] = np.clip(m_arr, 0, 65535).astype(labels.dtype)
                mask_copy = np.ascontiguousarray(labels == label, dtype=np.uint8)
                if not np.any(mask_copy):
                    return {"empty": True, "label": int(label)}
                if progress:
                    progress(10, 100, "Generating surface mesh...")
                from ..segmentation_model import (
                    export_surface_mesh_obj,
                    export_surface_mesh_ply,
                    export_surface_mesh_stl,
                    export_surface_mesh_vtk,
                )
                file_type = (path.lower(), selected)
                if file_type[0].endswith('.glb') or 'GLB' in selected:
                    from ..segmentation.organ_reconstruction import grid_from_volume_geometry
                    from ..segmentation.mesh_reconstruction import build_organ_glb, preview_mesh_options
                    grid = grid_from_volume_geometry(geometry)
                    def glb_progress(value, maximum, text):
                        if progress:
                            fraction = float(value) / max(1.0, float(maximum))
                            progress(10 + int(round(80 * fraction)), 100, text)
                    asset = build_organ_glb(
                        mask_copy, grid, organ_id=f"segment-{label}",
                        name=export_segment_name,
                        options=preview_mesh_options(grid),
                        progress=glb_progress,
                    )
                    temporary.write_bytes(asset.glb_bytes)
                    info = {
                        "vertices": asset.vertex_count,
                        "triangles": asset.face_count,
                        "watertight": asset.watertight,
                        "bounds_lps_mm": asset.metadata.get("bounds_lps_mm"),
                        "mesh_metadata": asset.metadata,
                    }
                elif file_type[0].endswith('.obj') or 'OBJ' in selected:
                    info = export_surface_mesh_obj(temporary, mask_copy, geometry=geometry)
                elif file_type[0].endswith('.ply') or 'PLY' in selected:
                    info = export_surface_mesh_ply(temporary, mask_copy, geometry=geometry)
                elif file_type[0].endswith('.vtk') or 'VTK' in selected:
                    info = export_surface_mesh_vtk(temporary, mask_copy, geometry=geometry)
                else:
                    info = export_surface_mesh_stl(temporary, mask_copy, geometry=geometry)
                label_counts = _label_counts_for_summary(labels)
                if progress:
                    progress(100, 100, "Finalizing surface mesh...")
                os.replace(temporary, destination)
                return {
                    "empty": False,
                    "path": str(destination),
                    "info": info,
                    "label": int(label),
                    "label_counts": label_counts,
                }
            except BaseException:
                try:
                    temporary.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        def done(result):
            if result.get("empty"):
                notifications.information(self, "Export surface", "Active segment is empty.")
                return
            sidecar = self._write_export_sidecar(
                result['path'],
                kind='surface_mesh',
                extra={'mesh': result.get('info', {}), 'active_label': int(result['label'])},
                label_counts=result.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            info = result['info']
            msg = (
                f"Saved: {result['path']}\nTriangles: {info.get('triangles')}\n"
                f"Vertices: {info.get('vertices')}"
            )
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            notifications.information(self, "Surface exported", msg)

        def start_io(snapshots):
            nonlocal labels_snapshot, mask_snapshot
            labels_snapshot = snapshots["labels"]
            mask_snapshot = snapshots["mask"]
            self._run_io_with_progress(
                "Export Surface",
                "Exporting surface mesh...",
                work,
                on_done=done,
                on_error=lambda message: notifications.warning(self, "Export failed", str(message)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"labels": labels_source, "mask": mask_source},
            start_io,
            operation="Surface export",
        )

    def _export_labels_bundle(self):
        if self.seg_model is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export labels (.npy)", "segmentation_labels.npy", "NumPy mask (*.npy)")
        if not path:
            return
        self._sync_mask_to_model()
        self._invalidate_segment_report()
        try:
            labels_source = np.asarray(self.seg_model.labels)
            labels = None
            metadata = self.seg_model.to_metadata()
            segments_snapshot = copy.deepcopy(self.seg_model.segments)
            segment_sidecar_metadata = self._segment_sidecar_metadata()
            active_label = int(self.seg_model.active_label)
            geometry = self.geometry
            volume = None if self.volume is None else np.asarray(self.volume)
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))
            return

        def work(progress=None):
            if progress: progress(5, 100, "Saving label mask (.npy)...")
            np.save(path, labels)
            meta_path = str(path) + ".json"
            if progress: progress(25, 100, "Saving metadata (.json)...")
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
            stats_path = str(path) + ".stats.json"
            if progress: progress(50, 100, "Computing/saving stats...")
            try:
                stats_model = SegmentationModel(labels.shape)
                stats_model.labels = labels
                stats_model.segments = segments_snapshot
                stats_model.active_label = active_label
                stats_model.save_stats_json(stats_path, volume_zyx=volume, geometry=geometry)
            except Exception:
                with open(stats_path, 'w', encoding='utf-8') as f:
                    json.dump({"error": "stats export failed", "shape_zyx": list(labels.shape)}, f, indent=2)
            npz_path = str(path) + ".npz"
            if progress: progress(75, 100, "Saving NPZ bundle...")
            export_labelmap_nifti_like_npz(npz_path, labels, geometry=geometry, metadata=metadata)
            if progress: progress(100, 100, "Done")
            return {
                "path": path,
                "meta_path": meta_path,
                "stats_path": stats_path,
                "npz_path": npz_path,
                "label_counts": _label_counts_for_summary(labels),
            }

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'],
                kind='labels_bundle',
                extra={'meta_path': r.get('meta_path'), 'stats_path': r.get('stats_path'), 'npz_path': r.get('npz_path')},
                label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            msg = f"Saved:\n{r['path']}\n{r['meta_path']}\n{r['stats_path']}\n{r['npz_path']}"
            if sidecar:
                msg += f"\n{sidecar}"
            self.status.setText(f"Labels exported: {r['path']}")
            notifications.information(self, "Labels exported", msg)

        def start_io(snapshots):
            nonlocal labels
            labels = snapshots["labels"]
            self._run_io_with_progress(
                "Export Labels+Meta", "Exporting labels and metadata...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"labels": labels_source},
            start_io,
            operation="Labels bundle export",
        )

    def _add_landmark_at_crosshair(self):
        if self.volume is None:
            return
        z = int(self.axial.slider.value())
        y = int(self.coronal.slider.value())
        x = int(self.sagittal.slider.value())
        patient = [0.0, 0.0, 0.0]
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                patient = [float(p[0]), float(p[1]), float(p[2])]
            except Exception:
                pass
        name = f"Landmark {len(self.localization.landmarks) + 1}"
        lm = self.localization.add_landmark(name=name, patient_xyz=patient, voxel_zyx=[z, y, x], category="User")
        if hasattr(self, 'landmark_list'):
            self.landmark_list.addItem(f"{lm.landmark_id}: {lm.name} ({patient[0]:.1f},{patient[1]:.1f},{patient[2]:.1f})", lm.landmark_id)
        self.status.setText(f"Added {lm.landmark_id} at patient LPS ({patient[0]:.1f},{patient[1]:.1f},{patient[2]:.1f}) mm, voxel (z={z},y={y},x={x})")

    def _export_landmarks(self):
        if not self.localization.landmarks and not self.localization.lesions:
            notifications.information(self, "Export landmarks", "No landmarks to export.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export landmarks", "landmarks.json", "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        try:
            if path.lower().endswith('.csv') or 'CSV' in selected:
                self.localization.export_csv(path)
            else:
                self.localization.save_json(path)
            notifications.information(self, "Landmarks exported", f"Saved: {path}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def _update_coord_label(self, z: int, y: int, x: int):
        if not hasattr(self, 'coord_label'):
            return
        text = f"Voxel: z={z}, y={y}, x={x}"
        if self.geometry is not None:
            try:
                p = self.geometry.voxel_to_patient(z, y, x)
                text += f"\nPatient LPS mm: {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}"
            except Exception:
                pass
        if self.volume is not None and 0 <= z < self.volume.shape[0] and 0 <= y < self.volume.shape[1] and 0 <= x < self.volume.shape[2]:
            try:
                text += f"\nValue: {float(self.volume[z,y,x]):.2f}"
            except Exception:
                pass
        self.coord_label.setText(text)

    def _plane_name_from_normal(self, normal) -> str:
        try:
            a = np.abs(np.asarray(normal, dtype=float)).reshape(3)
            idx = int(np.argmax(a))
            return ['Sagittal', 'Coronal', 'Axial'][idx]
        except Exception:
            return 'Unknown'

    def _update_view_orientation_labels(self):
        # Label views by actual patient-plane orientation (not just array axis names).
        if self.geometry is None:
            return
        try:
            axial_name = self._plane_name_from_normal(self.geometry.slice_dir)
            coronal_name = self._plane_name_from_normal(self.geometry.col_dir)
            sagittal_name = self._plane_name_from_normal(self.geometry.row_dir)
            self.axial.title_label.setText(f"{axial_name} (slice axis)")
            self.coronal.title_label.setText(f"{coronal_name} (row axis)")
            self.sagittal.title_label.setText(f"{sagittal_name} (col axis)")
        except Exception:
            pass

    def _build_volume(self):
        """Build a volume from pixels already available (synchronous fallback)."""
        self.stop_all_cine()
        loaded = [
            im for im in self.images
            if getattr(im, "modality_pixels", None) is not None
            and np.asarray(im.modality_pixels).ndim == 2
        ]
        if not loaded:
            # Slice buffers are released once a stacked volume duplicates them,
            # so "nothing decoded" no longer means "nothing usable". Decode on
            # demand rather than refusing to build the volume.
            self.status.setText("Decoding slices to build the volume...")
            try:
                prepared = prepare_series_volume(self.images, decode_missing=True, min_slices=2)
            except Exception as exc:
                self.status.setText(f"Volume preparation failed: {exc}")
                self._slice_spacing_report = None
                self._update_geometry_warning()
                return
            self._install_prepared_volume(prepared)
            return
        rows, cols = int(loaded[0].rows), int(loaded[0].cols)
        compatible = [im for im in loaded if int(im.rows) == rows and int(im.cols) == cols]
        if len(compatible) < 2:
            self._volume_images = list(compatible)
            self.volume = np.stack([np.asarray(compatible[0].modality_pixels)], axis=0) if compatible else None
            self.status.setText("Need at least 2 slices.")
            self._slice_spacing_report = None
            self._update_geometry_warning()
            return
        try:
            prepared = prepare_series_volume(self.images, decode_missing=False, min_slices=2)
        except Exception as exc:
            self.status.setText(f"Volume preparation failed: {exc}")
            self._slice_spacing_report = None
            self._update_geometry_warning()
            return
        self._install_prepared_volume(prepared)

    def prepare_volume_async(self):
        """Decode and stack the series in a worker while showing progress."""
        if self.volume is not None or self._volume_prepare_task is not None:
            return self._volume_prepare_task
        if self._closing:
            return None

        from ..qt_tasks import run_background_task

        self._volume_prepare_generation += 1
        generation = self._volume_prepare_generation
        images = list(self.images)
        self.status.setText("Preparing 3-D volume in the background...")

        def work(progress=None):
            return prepare_series_volume(
                images,
                progress=progress,
                decode_missing=True,
                min_slices=2,
            )

        def is_current() -> bool:
            return not self._closing and generation == self._volume_prepare_generation

        def ready(prepared):
            if not is_current():
                return
            self._volume_prepare_task = None
            self._install_prepared_volume(prepared)
            if prepared.decode_errors:
                self.status.setText(
                    f"Volume ready ({len(prepared.images)} slices); "
                    f"{len(prepared.decode_errors)} image(s) could not be decoded."
                )

        def failed(message):
            if not is_current():
                return
            self._volume_prepare_task = None
            self.status.setText(f"Volume preparation failed: {message}")
            notifications.warning(self, "Volume preparation failed", str(message))

        def cancelled():
            if not is_current():
                return
            self._volume_prepare_task = None
            self.status.setText("Volume preparation cancelled.")

        self._volume_prepare_task = run_background_task(
            self,
            title="Prepare Segmentation Volume",
            label="Decoding slices and preparing the 3-D volume...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=len(self.images),
            cancellable=True,
            modal=False,
            minimum_duration_ms=350,
        )
        return self._volume_prepare_task

    def use_prepared_volume(self, prepared: PreparedVolume) -> bool:
        """Adopt a cached/shared volume and discard redundant preparation work."""
        if self._closing or self.volume is not None or not isinstance(prepared, PreparedVolume):
            return False
        self._volume_prepare_generation += 1
        handle = self._volume_prepare_task
        self._volume_prepare_task = None
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass
        self._install_prepared_volume(prepared)
        return True

    def _install_prepared_volume(
        self, prepared: PreparedVolume, *, refresh: bool = True
    ) -> None:
        """Commit prepared data to widgets on the GUI thread."""
        self.stop_all_cine()
        self._prepared_volume = prepared
        self._volume_images = list(prepared.images)
        self._source_images = list(prepared.source_images or prepared.images)
        self.volume = prepared.volume
        self.geometry = prepared.geometry
        self._slice_spacing_report = prepared.slice_spacing_report
        self._spacing_row = float(prepared.spacing_row)
        self._spacing_col = float(prepared.spacing_col)
        self._slice_spacing = float(prepared.spacing_slice)
        middle = prepared.images[len(prepared.images) // 2]
        self._wc = float(middle.window_center)
        self._ww = float(middle.window_width)

        z, y, x = self.volume.shape
        for slider, maximum, value in (
            (self.axial.slider, z, z // 2),
            (self.coronal.slider, y, y // 2),
            (self.sagittal.slider, x, x // 2),
        ):
            slider.blockSignals(True)
            slider.setRange(0, max(0, maximum - 1))
            slider.setValue(value)
            slider.blockSignals(False)
        self.status.setText(f"Volume {z}x{y}x{x} ready. Click on a view to set seed.")
        self._update_geometry_warning()

        if z >= 2:
            try:
                self.seg_model = SegmentationModel((z, y, x))
                self._sync_segment_combo()
            except Exception:
                self.seg_model = None
        else:
            self.seg_model = None
            self.status.setText("Need at least 2 slices for segmentation.")

        initial_mask = getattr(self, "_pending_initial_mask", None)
        if initial_mask is not None:
            if initial_mask.shape == self.volume.shape:
                # The pending initial mask is transferred into the dialog; avoid a
                # second full-volume copy during GUI-thread installation.
                self.mask = initial_mask
            self._pending_initial_mask = None
        self._update_view_orientation_labels()
        try:
            self._load_slice_labels()
        except Exception:
            self._slice_labels = []
        self._update_stats()
        if refresh:
            self._refresh_all()
        self.volumeReady.emit(prepared)

    def _geometry_warnings(self) -> list[str]:
        """Human-readable geometry warnings for the loaded series."""
        out: list[str] = []
        try:
            rep = getattr(self, '_slice_spacing_report', None)
            if isinstance(rep, dict):
                out.extend(str(w) for w in (rep.get('warnings') or []))
        except Exception:
            pass
        try:
            geom = getattr(self, 'geometry', None)
            if geom is not None:
                for w in (getattr(geom, 'warnings', None) or []):
                    sw = str(w)
                    # "Irregular slice spacing detected; using median spacing" is
                    # already covered by the report above (with numbers).
                    if 'irregular slice spacing' in sw.lower():
                        continue
                    if sw not in out:
                        out.append(sw)
        except Exception:
            pass
        return out

    def _update_geometry_warning(self) -> None:
        """Show/hide the geometry warning banner above the slice views."""
        try:
            label = getattr(self, 'geometry_warning_label', None)
            if label is None:
                return
            warns = self._geometry_warnings()
            if warns:
                text = " \u26a0 Geometry warning: " + " ".join(warns[:2])
                if len(warns) > 2:
                    text += f" (+{len(warns) - 2} more)"
                label.setText(text)
                label.setToolTip("\n".join(warns))
                label.setVisible(True)
            else:
                label.setText("")
                label.setToolTip("")
                label.setVisible(False)
        except Exception:
            pass

    def _wire(self):
        self.axial.slider.valueChanged.connect(self._schedule_view_refresh)
        self.coronal.slider.valueChanged.connect(self._schedule_view_refresh)
        self.sagittal.slider.valueChanged.connect(self._schedule_view_refresh)
        self.axial.seedPicked.connect(self._on_axial_pick)
        self.coronal.seedPicked.connect(self._on_coronal_pick)
        self.sagittal.seedPicked.connect(self._on_sagittal_pick)
        self.axial.doubleClicked.connect(lambda: self._toggle_maximize(self.axial))
        self.coronal.doubleClicked.connect(lambda: self._toggle_maximize(self.coronal))
        self.sagittal.doubleClicked.connect(lambda: self._toggle_maximize(self.sagittal))
        self.axial.mousePressed.connect(lambda _x, _y: self._start_freehand('axial'))
        self.coronal.mousePressed.connect(lambda _x, _y: self._start_freehand('coronal'))
        self.sagittal.mousePressed.connect(lambda _x, _y: self._start_freehand('sagittal'))
        self.axial.mouseReleased.connect(lambda: self._finalize_freehand('axial'))
        self.coronal.mouseReleased.connect(lambda: self._finalize_freehand('coronal'))
        self.sagittal.mouseReleased.connect(lambda: self._finalize_freehand('sagittal'))
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        if hasattr(self, 'brush_size_spin'):
            try:
                self.brush_size_spin.valueChanged.connect(lambda _v: self._refresh_brush_cursor_previews())
            except Exception:
                pass
        if hasattr(self, 'chk_3d_brush'):
            try:
                self.chk_3d_brush.toggled.connect(lambda _v: self._refresh_brush_cursor_previews())
            except Exception:
                pass
        # AI wiring
        if hasattr(self, 'btn_ai_start'):
            self.btn_ai_start.clicked.connect(self._ai_start_service)
            self.btn_ai_stop.clicked.connect(self._ai_stop_service)
            self.btn_ai_refresh.clicked.connect(self._ai_refresh)
            self.btn_ai_load_model.clicked.connect(self._ai_refresh)
            try:
                self.ai_model_combo.currentIndexChanged.connect(self._on_ai_model_changed)
            except Exception:
                pass
            self.btn_ai_load_selected.clicked.connect(self._ai_load_selected_model)
            self.btn_ai_install.clicked.connect(self._ai_install_selected_model)
            self.btn_ai_run.clicked.connect(self._ai_run_segmentation)
            self.btn_ai_cancel.clicked.connect(self._ai_cancel_job)
            self.btn_ai_import.clicked.connect(self._ai_import_result)
            # Auto-check if service is already running.
            QTimer.singleShot(800, self._ai_refresh)

    # ---------------------------- Slice labels (DB-backed) ----------------------------
    def _ensure_label_store(self):
        if self._label_store is None:
            try:
                from ..label_store import LabelStore
                self._label_store = LabelStore()
            except Exception:
                self._label_store = None
        return self._label_store

    def _current_series_uid(self) -> str:
        try:
            imgs = self.images or []
            if imgs:
                return str(getattr(imgs[0], 'series_instance_uid', '') or '')
        except Exception:
            pass
        return ''

    def _current_study_uid(self) -> str:
        try:
            imgs = self.images or []
            if imgs:
                return str(getattr(imgs[0], 'study_instance_uid', '') or '')
        except Exception:
            pass
        return ''

    def _load_slice_labels(self):
        store = self._ensure_label_store()
        if store is None:
            self._slice_labels = []
            return
        try:
            self._slice_labels = store.list_labels(series_uid=self._current_series_uid())
        except Exception:
            self._slice_labels = []

    def _on_toggle_slice_labels(self, checked: bool):
        self._show_slice_labels = bool(checked)
        if self._show_slice_labels:
            # Always reload so labels from DB / other sessions are visible.
            self._load_slice_labels()
        self._refresh_hover_tooltips()
        self._refresh_all()

    def _image_point_to_voxel(self, plane: str, x: int, y: int) -> Optional[tuple[int, int, int]]:
        if self.volume is None:
            return None
        zdim, ydim, xdim = self.volume.shape
        # x,y are image coordinates of the view (the composed slice image, which is
        # spacing-stretched by _scale_image() in _refresh_all). Convert to voxel
        # indices with the same scale factors the seed-pick handlers use
        # (_on_axial_pick / _on_coronal_pick / _on_sagittal_pick), otherwise clicks
        # on coronal/sagittal views land on the wrong slice whenever slice spacing
        # differs from pixel spacing.
        if plane == 'axial':
            view = getattr(self, 'axial', None)
            img_w = max(1, int(getattr(view, '_image_size', (xdim, ydim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (xdim, ydim))[1]))
            zi = int(self.axial.slider.value())
            xi = int(max(0, min(xdim - 1, round(x * (xdim / img_w)))))
            yi = int(max(0, min(ydim - 1, round(y * (ydim / img_h)))))
            return (zi, yi, xi)
        if plane == 'coronal':
            view = getattr(self, 'coronal', None)
            img_w = max(1, int(getattr(view, '_image_size', (xdim, zdim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (xdim, zdim))[1]))
            yi = int(self.coronal.slider.value())
            xi = int(max(0, min(xdim - 1, round(x * (xdim / img_w)))))
            # y here is display-row in coronal image (0 top = max z). Convert to zi.
            zi_display = int(round(y * (zdim / img_h)))
            zi_display = max(0, min(zdim - 1, zi_display))
            zi = int((zdim - 1) - zi_display)
            return (zi, yi, xi)
        if plane == 'sagittal':
            view = getattr(self, 'sagittal', None)
            img_w = max(1, int(getattr(view, '_image_size', (ydim, zdim))[0]))
            img_h = max(1, int(getattr(view, '_image_size', (ydim, zdim))[1]))
            xi = int(self.sagittal.slider.value())
            yi = int(max(0, min(ydim - 1, round(x * (ydim / img_w)))))
            zi_display = int(round(y * (zdim / img_h)))
            zi_display = max(0, min(zdim - 1, zi_display))
            zi = int((zdim - 1) - zi_display)
            return (zi, yi, xi)
        return None

    # ---------- physical (mm) measurement helpers ----------

    def _mm_per_image_px(self, plane: str) -> tuple[float, float]:
        """Millimetres per (x, y) pixel of a plane's composed view image.

        The composed slice images are anisotropically stretched by _scale_image()
        in _refresh_all() (aspect ratio follows voxel spacing), so a view-image
        pixel is not a voxel and not a fixed length. Deliberately keeping the
        layout simple: use the actual rendered image size to recover the scale
        factors actually applied (including _scale_image's clamping), then map
        view-image pixels back to patient millimetres.
        """
        try:
            if self.volume is None:
                return (1.0, 1.0)
            zdim, ydim, xdim = self.volume.shape
            col = float(getattr(self, '_spacing_col', 1.0) or 1.0)
            row = float(getattr(self, '_spacing_row', 1.0) or 1.0)
            sl = float(getattr(self, '_slice_spacing', 1.0) or 1.0)
            plane = str(plane or 'axial')
            if plane == 'coronal':
                view = getattr(self, 'coronal', None)
                ow, oh, mm_x, mm_y = xdim, zdim, col, sl
            elif plane == 'sagittal':
                view = getattr(self, 'sagittal', None)
                ow, oh, mm_x, mm_y = ydim, zdim, row, sl
            else:
                view = getattr(self, 'axial', None)
                ow, oh, mm_x, mm_y = xdim, ydim, col, row
            iw, ih = getattr(view, '_image_size', (0, 0)) or (0, 0)
            sx = (float(iw) / float(ow)) if (iw and ow > 0) else 1.0
            sy = (float(ih) / float(oh)) if (ih and oh > 0) else 1.0
            if sx <= 1e-9:
                sx = 1.0
            if sy <= 1e-9:
                sy = 1.0
            return (mm_x / sx, mm_y / sy)
        except Exception:
            return (1.0, 1.0)

    def _measurement_geometry(self, m: dict) -> dict:
        """Compute pixel and millimetre geometry for a measurement dict.

        Points are stored in view-image coordinates; mm is derived from the
        plane's spacing calibration (see _mm_per_image_px) so the result is a
        patient-space length, not a display length.
        """
        out: dict = {'type': m.get('type'), 'px': (0.0, 0.0), 'mm': (0.0, 0.0), 'angle': None}
        try:
            mtype = m.get('type')
            pts = m.get('points', []) or []
            plane = str(m.get('plane') or 'axial')
            mpx, mpy = self._mm_per_image_px(plane)
            if mtype == 'length' and len(pts) >= 2:
                dx = float(pts[1][0] - pts[0][0]); dy = float(pts[1][1] - pts[0][1])
                out['px'] = (abs(dx), abs(dy))
                out['mm'] = (abs(dx) * mpx, abs(dy) * mpy)
                out['dist_px'] = (dx * dx + dy * dy) ** 0.5
                out['dist_mm'] = (( dx * mpx) ** 2 + (dy * mpy) ** 2) ** 0.5
            elif mtype in ('rect', 'ellipse') and len(pts) >= 2:
                dx = abs(float(pts[1][0] - pts[0][0])); dy = abs(float(pts[1][1] - pts[0][1]))
                out['px'] = (dx, dy)
                out['mm'] = (dx * mpx, dy * mpy)
            elif mtype == 'angle' and len(pts) >= 3:
                import math
                p1, p2, p3 = pts[0], pts[1], pts[2]
                a1 = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                a2 = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]))
                ang = abs(a2 - a1)
                if ang > 180:
                    ang = 360 - ang
                out['angle'] = ang
        except Exception:
            pass
        return out

    def _measurement_text(self, m: dict, *, compact: bool = False) -> str:
        """Human-readable measurement label; millimetres are the primary unit."""
        geo = self._measurement_geometry(m)
        mtype = geo.get('type')
        mm_w, mm_h = geo.get('mm', (0.0, 0.0))
        px_w, px_h = geo.get('px', (0.0, 0.0))
        if mtype == 'length':
            dist_mm = float(geo.get('dist_mm', 0.0) or 0.0)
            dist_px = float(geo.get('dist_px', 0.0) or 0.0)
            if compact:
                return f"{dist_mm:.1f} mm"
            return f"Length: {dist_mm:.2f} mm ({dist_px:.1f} px)"
        if mtype in ('rect', 'ellipse'):
            if compact:
                return f"{mm_w:.1f} \u00d7 {mm_h:.1f} mm"
            return f"{str(mtype).title()} ROI: {mm_w:.1f} \u00d7 {mm_h:.1f} mm ({px_w:.1f} \u00d7 {px_h:.1f} px)"
        if mtype == 'angle':
            ang = geo.get('angle')
            if ang is None:
                return ""
            return f"{ang:.1f}\u00b0"
        return ""

    def _add_slice_label_at(self, view, image_point: tuple[int, int]):
        if self.volume is None:
            return
        plane = str(getattr(view, '_plane', 'axial'))
        try:
            slice_index = int(view.slider.value())
        except Exception:
            slice_index = 0
        x, y = int(image_point[0]), int(image_point[1])
        voxel = self._image_point_to_voxel(plane, x, y)
        if voxel is None:
            return

        # Prefill with active segment name if any (helps accuracy/consistency).
        default_text = ""
        try:
            if self.seg_model is not None:
                seg = self.seg_model.get_active_segment()
                if seg is not None and getattr(seg, 'name', ''):
                    # Only prefill if this voxel belongs to that segment or if mask is present
                    try:
                        if self.mask is not None and tuple(voxel) < self.mask.shape and int(self.mask[voxel]) > 0:
                            default_text = str(seg.name)
                    except Exception:
                        pass
        except Exception:
            default_text = ""
        text, ok = QInputDialog.getText(self, "Add Slice Label", "Label text (structure name):", text=default_text)
        if not ok:
            return
        text = str(text).strip()
        if not text:
            return

        patient = None
        try:
            if self.geometry is not None:
                z, yy, xx = voxel
                p = self.geometry.voxel_to_patient(int(z), int(yy), int(xx))
                patient = (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            patient = None

        # Capture segment identity at the labeled voxel (for structure-hover accuracy).
        seg_name = ""
        seg_label_val = None
        try:
            if self.seg_model is not None:
                seg = self.seg_model.get_active_segment()
                if seg is not None:
                    seg_name = str(getattr(seg, 'name', '') or '')
                    try:
                        seg_label_val = int(getattr(seg, 'label', None))
                    except Exception:
                        seg_label_val = None
            # If the voxel is inside any nonzero mask, prefer that segment label for hover matching.
            if self.mask is not None and voxel is not None:
                z, yy, xx = voxel
                if 0 <= z < self.mask.shape[0] and 0 <= yy < self.mask.shape[1] and 0 <= xx < self.mask.shape[2]:
                    mv = int(self.mask[z, yy, xx])
                    if mv > 0:
                        seg_label_val = mv
                        # try to resolve name from model
                        try:
                            if self.seg_model is not None:
                                for s in (getattr(self.seg_model, 'segments', []) or []):
                                    if int(getattr(s, 'label', -1)) == mv:
                                        seg_name = str(getattr(s, 'name', '') or seg_name)
                                        break
                        except Exception:
                            pass
        except Exception:
            pass

        store = self._ensure_label_store()
        row = None
        if store is not None:
            try:
                row = store.add_label(
                    text=text,
                    plane=plane,
                    slice_index=slice_index,
                    image_x=float(x),
                    image_y=float(y),
                    voxel_zyx=voxel,
                    patient_xyz=patient,
                    series_uid=self._current_series_uid(),
                    study_uid=self._current_study_uid(),
                    source_path=str(getattr(self.images[0], 'path', '') if self.images else ''),
                    segment_name=seg_name,
                    segment_label=seg_label_val,
                )
            except Exception as e:
                notifications.warning(self, "Label save failed", str(e))
                return
        else:
            row = {
                'id': f"LBL_{len(self._slice_labels)+1}",
                'text': text, 'plane': plane, 'slice_index': slice_index,
                'image_x': float(x), 'image_y': float(y),
                'voxel_z': voxel[0], 'voxel_y': voxel[1], 'voxel_x': voxel[2],
                'patient_x': (patient[0] if patient else None),
                'patient_y': (patient[1] if patient else None),
                'patient_z': (patient[2] if patient else None),
                'series_uid': self._current_series_uid(),
                'study_uid': self._current_study_uid(),
                'source_path': str(getattr(self.images[0], 'path', '') if self.images else ''),
                'created_at': '',
                'segment_name': seg_name,
                'segment_label': seg_label_val,
            }
        self._slice_labels.insert(0, row)
        # auto-enable display so user sees the label they just added
        if hasattr(self, 'chk_show_slice_labels') and not self.chk_show_slice_labels.isChecked():
            self.chk_show_slice_labels.setChecked(True)
        else:
            self._refresh_all()
        self.status.setText(f"Label saved: '{text}' ({plane} slice {slice_index}, voxel z={voxel[0]} y={voxel[1]} x={voxel[2]})")

    def _export_slice_labels(self):
        store = self._ensure_label_store()
        if store is None:
            notifications.warning(self, "Labels", "Label store is not available.")
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export Slice Labels", "slice_labels.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            if path.lower().endswith('.csv') or 'CSV' in str(selected):
                out = store.export_csv(path, series_uid=self._current_series_uid())
            else:
                out = store.export_xlsx(path, series_uid=self._current_series_uid())
            notifications.information(self, "Labels exported", f"Saved labels to:\n{out}")
        except Exception as e:
            notifications.warning(self, "Export failed", str(e))

    def _delete_slice_label(self, row: dict) -> None:
        if not row:
            return
        label_id = str(row.get('id', '') or '')
        if not label_id:
            return
        try:
            store = self._ensure_label_store()
            if store is not None:
                store.delete_label(label_id)
        except Exception:
            pass
        self._slice_labels = [r for r in (self._slice_labels or []) if str(r.get('id', '')) != label_id]
        try:
            QToolTip.hideText()
        except Exception:
            pass
        self._refresh_all()
        try:
            self.status.setText(f"Deleted label: {row.get('text', '')}")
        except Exception:
            pass

    def _labels_for_view(self, plane: str, slice_index: int) -> list[dict]:
        if not self._show_slice_labels:
            return []
        out = []
        for row in (self._slice_labels or []):
            try:
                if str(row.get('plane')) != str(plane):
                    continue
                if int(row.get('slice_index', -999999)) != int(slice_index):
                    continue
                out.append(row)
            except Exception:
                continue
        return out

    def _segment_name_tooltip(self, view, image_point: tuple[int, int]) -> Optional[str]:
        """Return the named segment under the cursor in this displayed plane."""
        checkbox = getattr(self, "chk_show_segment_tooltips", None)
        if checkbox is None or not checkbox.isChecked() or self.volume is None or self.seg_model is None:
            return None
        try:
            plane = str(getattr(view, "_plane", ""))
            voxel = self._image_point_to_voxel(
                plane, int(round(image_point[0])), int(round(image_point[1]))
            )
            if voxel is None:
                return None
            z, y, x = (int(value) for value in voxel)
            labels = self.seg_model.labels
            if not (0 <= z < labels.shape[0] and 0 <= y < labels.shape[1] and 0 <= x < labels.shape[2]):
                return None
            label = int(labels[z, y, x])
            # While a brush stroke is in progress the editable active mask may
            # be newer than the multi-label model volume; prefer that live voxel.
            if label == 0 and self.mask is not None and self.mask.shape == labels.shape:
                if int(self.mask[z, y, x]) > 0:
                    label = int(getattr(self.seg_model, "active_label", 0) or 0)
            if label <= 0:
                return None
            segment = self.seg_model.segments.get(label)
            if segment is None or not bool(getattr(segment, "visible", True)):
                return None
            raw_name = str(getattr(segment, "name", "") or "").strip()
            if _is_generic_segment_name(raw_name, label):
                return None
            name = _display_segment_name(raw_name)
            provenance = getattr(segment, "provenance", {}) or {}
            provenance_text = " ".join(
                str(provenance.get(key, ""))
                for key in ("name", "model_id", "source")
            ).casefold()
            if "totalsegmentator" in provenance_text:
                suffix = f"TotalSegmentator · label ID {label}"
            else:
                suffix = f"Segment ID {label}"
            return f"{name}\n{suffix}"
        except Exception:
            return None

    def _hover_tooltip_for_view(self, view, image_point: Optional[tuple[int, int]]) -> Optional[str]:
        if image_point is None:
            return None
        parts = []
        segment_tip = self._segment_name_tooltip(view, image_point)
        if segment_tip:
            parts.append(segment_tip)
        if self._show_slice_labels:
            slice_tip = self._slice_label_tooltip(view, image_point)
            if slice_tip:
                parts.append(slice_tip)
        return "\n\n".join(parts) if parts else None

    def _show_hover_tooltip(self, view, image_point: Optional[tuple[int, int]]) -> None:
        tip = self._hover_tooltip_for_view(view, image_point)
        if tip:
            try:
                from PySide6.QtGui import QCursor
                if not QToolTip.isVisible() or QToolTip.text() != tip:
                    QToolTip.showText(QCursor.pos(), tip, view.image_label)
            except Exception:
                pass
        elif QToolTip.isVisible():
            QToolTip.hideText()

    def _refresh_hover_tooltips(self) -> None:
        active_view = None
        for view in (getattr(self, "axial", None), getattr(self, "coronal", None), getattr(self, "sagittal", None)):
            if view is None:
                continue
            point = getattr(view, "_hover_img_point", None)
            if point is not None:
                active_view = view
                self._show_hover_tooltip(view, point)
                break
        if active_view is None:
            QToolTip.hideText()

    def _on_toggle_segment_tooltips(self, checked: bool) -> None:
        # The divider hint competes with organ-name tips near view boundaries.
        # Keep the resize hint available only when voxel hover tips are off.
        try:
            self._view_layout.set_divider_tooltips_enabled(not bool(checked))
        except Exception:
            pass
        self._refresh_hover_tooltips()

    def _slice_label_tooltip(self, view, image_point: tuple[int, int]) -> Optional[str]:
        if not self._show_slice_labels or self.volume is None:
            return None
        plane = str(getattr(view, '_plane', ''))
        try:
            slice_index = int(view.slider.value())
        except Exception:
            return None
        labels = self._labels_for_view(plane, slice_index)
        x, y = float(image_point[0]), float(image_point[1])
        # 1) Nearest explicit label marker on this slice/plane (most precise).
        best = None
        best_d2 = None
        radius = 12.0
        for row in labels:
            try:
                lx = float(row.get('image_x', 0.0))
                ly = float(row.get('image_y', 0.0))
            except Exception:
                continue
            d2 = (lx - x) * (lx - x) + (ly - y) * (ly - y)
            if d2 <= radius * radius and (best_d2 is None or d2 < best_d2):
                best = row
                best_d2 = d2
        if best is not None:
            return self._format_label_tooltip(best)

        # 2) Structure hover: if hovered voxel belongs to a labeled segment, show that label.
        try:
            voxel = self._image_point_to_voxel(plane, int(round(x)), int(round(y)))
            if voxel is None:
                return None
            z, yy, xx = voxel
            # Determine segment label at voxel (prefer composed model/mask).
            seg_label_val = None
            if self.mask is not None and 0 <= z < self.mask.shape[0] and 0 <= yy < self.mask.shape[1] and 0 <= xx < self.mask.shape[2]:
                mv = int(self.mask[z, yy, xx])
                if mv > 0:
                    seg_label_val = mv
            # If no mask hit, try seg_model active/label volumes (cheap-ish single voxel checks).
            if seg_label_val is None and self.seg_model is not None:
                try:
                    for seg in (getattr(self.seg_model, 'segments', []) or []):
                        if not bool(getattr(seg, 'visible', True)):
                            continue
                        m = getattr(seg, 'mask', None)
                        if m is not None and 0 <= z < m.shape[0] and 0 <= yy < m.shape[1] and 0 <= xx < m.shape[2]:
                            if int(m[z, yy, xx]) > 0:
                                seg_label_val = int(getattr(seg, 'label', 0) or 0)
                                break
                except Exception:
                    pass
            if seg_label_val is None:
                return None
            # Find a label record for this segment (prefer same series; most recent).
            candidates = []
            series_uid = self._current_series_uid()
            for row in (self._slice_labels or []):
                try:
                    sl = row.get('segment_label', None)
                    if sl is None:
                        continue
                    if int(sl) != int(seg_label_val):
                        continue
                    # Prefer same series
                    row_series = str(row.get('series_uid', '') or '')
                    if series_uid and row_series and row_series != series_uid:
                        continue
                    candidates.append(row)
                except Exception:
                    continue
            if candidates:
                # Prefer one from same plane+slice, else most recent (list is already desc by created_at)
                same_slice = [r for r in candidates if str(r.get('plane')) == plane and int(r.get('slice_index', -1)) == slice_index]
                chosen = same_slice[0] if same_slice else candidates[0]
                return self._format_label_tooltip(chosen, voxel=voxel)
            # No explicit user label, but maybe show segment name as fallback? No: only user labels.
            return None
        except Exception:
            return None

    def _format_label_tooltip(self, row: dict, *, voxel: Optional[tuple[int, int, int]] = None) -> str:
        parts = [str(row.get('text', 'Label'))]
        seg_name = str(row.get('segment_name', '') or '').strip()
        if seg_name and seg_name.lower() != str(row.get('text', '')).strip().lower():
            parts.append(f"Segment: {seg_name}")
        try:
            vz = row.get('voxel_z'); vy = row.get('voxel_y'); vx = row.get('voxel_x')
            if voxel is not None:
                vz, vy, vx = voxel
            if vz is not None and vy is not None and vx is not None:
                parts.append(f"voxel(z={int(vz)}, y={int(vy)}, x={int(vx)})")
        except Exception:
            pass
        return "\n".join(parts)

    def set_external_tool(self, tool: str) -> None:
        """Receive tool selection from main window (pan/select/zoom/wl/length/etc.)."""
        new_tool = str(tool or 'select')
        old_tool = str(getattr(self, '_external_tool', 'select') or 'select')
        self._external_tool = new_tool
        # Cancel in-progress measurement when switching tools.
        if new_tool != old_tool:
            try:
                am = getattr(self, '_active_measurement', None)
                if am is not None:
                    # Keep only if same tool is still active and it's an angle mid-way? No - be safe and clear.
                    self._active_measurement = None
                    self._refresh_all()
            except Exception:
                self._active_measurement = None

    def set_invert(self, inverted: bool, *, refresh: bool = True) -> None:
        self._invert = bool(inverted)
        if refresh:
            try:
                self._refresh_all()
            except Exception:
                pass

    def toggle_invert(self) -> bool:
        self._invert = not bool(getattr(self, '_invert', False))
        try:
            self._refresh_all()
        except Exception:
            pass
        return bool(self._invert)

    def _active_measurement_tool(self):
        # Main toolbar tool takes precedence for pan/select; measurement modes via combo.
        ext = getattr(self, '_external_tool', None)
        if ext in ('pan', 'select', 'zoom', 'wl'):
            return None
        mode = self.mode_combo.currentText() if hasattr(self, 'mode_combo') else ''
        if mode == 'Measure Length':
            return 'length'
        if mode == 'Measure Angle':
            return 'angle'
        if mode == 'Measure Rect ROI':
            return 'rect'
        if mode == 'Measure Ellipse ROI':
            return 'ellipse'
        # Also allow external toolbar measurement tool to activate measurements.
        if ext == 'length':
            return 'length'
        if ext == 'angle':
            return 'angle'
        if ext == 'rect':
            return 'rect'
        if ext == 'ellipse':
            return 'ellipse'
        return None

    def _refresh_brush_cursor_previews(self):
        # Refresh slice view overlays so brush cursor size/visibility stays in sync.
        try:
            mode = self.mode_combo.currentText() if hasattr(self, 'mode_combo') else ''
        except Exception:
            mode = ''
        if 'Brush' not in str(mode):
            return
        # Keep status in sync with brush settings.
        try:
            r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
            dim = "3D sphere" if (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked()) or "3D" in mode else "2D slice"
            self.status.setText(f"{mode}: radius={r}px ({dim}). Cursor preview shows brush size.")
        except Exception:
            pass
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            try:
                if v is not None and getattr(v, '_hover_img_point', None) is not None:
                    v._update_scaled()
            except Exception:
                pass

    def _on_mode_changed(self, _mode: str):
        self._polygon_points = []
        self._freehand_points = []
        self._freehand_plane = None
        self._freehand_slice_index = None
        self._active_measurement = None
        mode = self.mode_combo.currentText()
        # Remember last non-measure mode so toolbar tool toggles can restore it.
        if mode and not str(mode).startswith("Measure "):
            self._last_non_measure_mode = str(mode)
        if "Freehand" in mode:
            self.status.setText("Freehand draw: press and drag on any slice view to draw around a lesion, then release to fill the contour with the active segment color.")
        elif "Polygon" in mode:
            self.status.setText("Polygon mode: click points on axial slice; click near the first point (or place 20 points) to close/fill.")
        elif "Rectangle" in mode or "Ellipse" in mode:
            if mode.startswith('Measure '):
                self.status.setText(f"{mode}: drag on a slice view to measure.")
            else:
                self.status.setText(f"{mode}: click 2 corners on the axial slice.")
        elif "Brush" in mode:
            r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
            dim = "3D sphere" if (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked()) or "3D" in mode else "2D slice"
            self.status.setText(f"{mode}: drag/click to paint. Radius={r}px ({dim}). Cursor preview shows brush size.")
        elif mode.startswith('Measure '):
            self.status.setText(f"{mode}: drag on any slice view to place measurement. Ctrl+wheel to zoom, middle-drag to pan.")
        # Refresh to show/hide brush cursor preview.
        try:
            for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
                if v is not None and getattr(v, '_hover_img_point', None) is not None:
                    v._update_scaled()
        except Exception:
            pass

    def _toggle_maximize(self, view):
        maximized = self._view_layout.toggle_maximize(view)
        self._maximized_view = view if maximized else None
        for v in (self.axial, self.coronal, self.sagittal):
            v.hint_label.setText("Double-click: restore" if maximized and v is view else "Click: seed · Double-click: maximize")
        self._refresh_all()
        # Keep the cine hint in sync on every view (a view may be animating).
        for v in (getattr(self, 'axial', None), getattr(self, 'coronal', None), getattr(self, 'sagittal', None)):
            try:
                v._update_cine_hint()
            except Exception:
                pass

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._maximized_view is not None:
            self._toggle_maximize(self._maximized_view)
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_axial_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        zi = self.axial.slider.value()
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.axial, '_image_size', (x_dim, y_dim))[0]))
        img_h = max(1, int(getattr(self.axial, '_image_size', (x_dim, y_dim))[1]))
        vx = int(round(x * (x_dim / img_w)))
        vy = int(round(y * (y_dim / img_h)))
        self._seed = (zi, max(0, min(y_dim-1, vy)), max(0, min(x_dim-1, vx)))
        if self._record_freehand_point('axial', self._seed[2], self._seed[1]):
            return
        self.sagittal.slider.blockSignals(True)
        self.sagittal.slider.setValue(self._seed[2])
        self.sagittal.slider.blockSignals(False)
        self.coronal.slider.blockSignals(True)
        self.coronal.slider.setValue(self._seed[1])
        self.coronal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'axial'
        self._brush_refresh_axis = 'axial'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            # Dragging the crosshair emits many picks per second. Coalesce
            # expensive multi-label MPR composition while keeping the latest seed.
            self._schedule_view_refresh()

    def _on_coronal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.coronal, '_image_size', (x_dim, z))[0]))
        img_h = max(1, int(getattr(self.coronal, '_image_size', (x_dim, z))[1]))
        vx = int(round(x * (x_dim / img_w)))
        vzi_display = int(round(y * (z / img_h)))
        zi_display = max(0, min(z-1, vzi_display))
        zi = (z - 1 - zi_display)
        xi = max(0, min(x_dim-1, vx))
        yi = self.coronal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('coronal', xi, zi_display):
            return
        self.axial.slider.blockSignals(True)
        self.axial.slider.setValue(zi)
        self.axial.slider.blockSignals(False)
        self.sagittal.slider.blockSignals(True)
        self.sagittal.slider.setValue(xi)
        self.sagittal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'coronal'
        self._brush_refresh_axis = 'coronal'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            # Dragging the crosshair emits many picks per second. Coalesce
            # expensive multi-label MPR composition while keeping the latest seed.
            self._schedule_view_refresh()

    def _on_sagittal_pick(self, x, y):
        if self.volume is None: return
        z,y_dim,x_dim = self.volume.shape
        # Map from scaled-image coords to volume voxel coords.
        img_w = max(1, int(getattr(self.sagittal, '_image_size', (y_dim, z))[0]))
        img_h = max(1, int(getattr(self.sagittal, '_image_size', (y_dim, z))[1]))
        vyi = int(round(x * (y_dim / img_w)))
        vzi_display = int(round(y * (z / img_h)))
        zi_display = max(0, min(z-1, vzi_display))
        zi = (z - 1 - zi_display)
        yi = max(0, min(y_dim-1, vyi))
        xi = self.sagittal.slider.value()
        self._seed = (zi, yi, xi)
        if self._record_freehand_point('sagittal', yi, zi_display):
            return
        self.axial.slider.blockSignals(True)
        self.axial.slider.setValue(zi)
        self.axial.slider.blockSignals(False)
        self.coronal.slider.blockSignals(True)
        self.coronal.slider.setValue(yi)
        self.coronal.slider.blockSignals(False)
        self._update_seed_label()
        self._last_brush_plane = 'sagittal'
        self._brush_refresh_axis = 'sagittal'
        self._maybe_brush(self._seed)
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            # Dragging the crosshair emits many picks per second. Coalesce
            # expensive multi-label MPR composition while keeping the latest seed.
            self._schedule_view_refresh()

    def _update_seed_label(self):
        if self._seed is None:
            self.seed_label.setText("No seed selected")
            return
        z,y,x = self._seed
        val = float(self.volume[z,y,x]) if self.volume is not None else 0
        self.seed_label.setText(f"Seed (z,y,x)=({z},{y},{x})  value={val:.0f}")
        self._sync_threejs_crosshair()

    def _maybe_brush(self, seed):
        mode = self.mode_combo.currentText()
        if mode not in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
            # shape tools handled on click
            self._maybe_shape_tool(seed)
            return
        if self.volume is None:
            return
        # Respect locked active segment.
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg is not None and bool(getattr(seg, 'locked', False)):
                    self.status.setText(f"Segment '{seg.name}' is locked. Unlock it before editing.")
                    return
        except Exception:
            pass
        if not self._ensure_mask():
            return
        z, y, x = seed
        r = int(self.brush_size_spin.value()) if hasattr(self, 'brush_size_spin') else 5
        use_3d = ("3D" in mode) or (hasattr(self, 'chk_3d_brush') and self.chk_3d_brush.isChecked() and 'Brush' in mode)
        self._brush_refresh_all_axes = bool(use_3d)
        if use_3d:
            z0, z1 = max(0, z - r), min(self.volume.shape[0], z + r + 1)
        else:
            z0, z1 = z, z + 1
        y0, y1 = max(0, y - r), min(self.volume.shape[1], y + r + 1)
        x0, x1 = max(0, x - r), min(self.volume.shape[2], x + r + 1)
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        if use_3d:
            d2 = ((zz - z) ** 2) + ((yy - y) ** 2) + ((xx - x) ** 2)
            region = d2 <= r * r
        else:
            d2 = ((yy - y) ** 2) + ((xx - x) ** 2)
            region = d2 <= r * r
            if region.shape[0] != (z1 - z0):
                region = np.broadcast_to(region, (z1 - z0, y1 - y0, x1 - x0))
        # Local protect-other-labels enforcement (cheap: brush bounding box only).
        if "Paint" in mode and self.seg_model is not None:
            protect = True
            try:
                if hasattr(self, 'protect_other_labels_chk') and self.protect_other_labels_chk is not None:
                    protect = bool(self.protect_other_labels_chk.isChecked())
            except Exception:
                protect = True
            if protect:
                try:
                    lbl = int(getattr(self.seg_model, 'active_label', 1) or 1)
                    local_labels = self.seg_model.labels[z0:z1, y0:y1, x0:x1]
                    blocked = (local_labels != 0) & (local_labels != lbl)
                    if np.any(blocked):
                        region = region & (~blocked)
                except Exception:
                    pass

        # Keep undo data only for voxels touched by this stroke. Full-volume
        # snapshots used to open modal progress dialogs and interrupt drawing.
        if not getattr(self, '_brush_stroke_dirty', False):
            self._brush_stroke_before = {}
        dz, dy, dx = np.nonzero(region)
        zz_idx, yy_idx, xx_idx = dz + z0, dy + y0, dx + x0
        flat_idx = np.ravel_multi_index((zz_idx, yy_idx, xx_idx), self.mask.shape)
        old_mask = self.mask.flat[flat_idx].copy()
        labels = self.seg_model.labels if self.seg_model is not None else None
        old_labels = labels.flat[flat_idx].copy() if labels is not None else np.zeros(flat_idx.shape, dtype=np.uint16)
        before = self._brush_stroke_before
        for i, flat in enumerate(flat_idx):
            key = int(flat)
            if key not in before:
                before[key] = (int(old_mask[i]), int(old_labels[i]))
        if "Paint" in mode:
            self.mask.flat[flat_idx] = 1
            if labels is not None:
                labels.flat[flat_idx] = int(self.seg_model.active_label)
        else:
            self.mask.flat[flat_idx] = 0
            if labels is not None:
                active_label = int(self.seg_model.active_label)
                current_labels = labels.flat[flat_idx]
                current_labels[current_labels == active_label] = 0
                labels.flat[flat_idx] = current_labels
        # Manual brush edit: an AUTOMATIC (AI) result becomes SEMIAUTOMATIC once
        # a human has edited it; a purely manual segment stays MANUAL.
        self._mark_segment_edited()
        # Show active segment context (useful for multi-label editing).
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg is not None:
                    action = "Painting" if "Paint" in mode else "Erasing"
                    self.status.setText(f"{action} segment [{seg.label}] {seg.name} ({seg.color})  r={r}{' 3D' if use_3d else ''}")
        except Exception:
            pass
        # Smooth drawing: defer heavy refresh/stats during drag.
        self._brush_stroke_dirty = True
        self._schedule_brush_refresh()

    def _active_segment_is_locked(self) -> bool:
        try:
            if self.seg_model is None:
                return False
            seg = self.seg_model.segments.get(self.seg_model.active_label)
            return bool(seg is not None and bool(getattr(seg, 'locked', False)))
        except Exception:
            return False

    def _ensure_brush_refresh_timer(self):
        if not hasattr(self, '_brush_refresh_timer'):
            self._brush_refresh_timer = QTimer(self)
            self._brush_refresh_timer.setSingleShot(True)
            self._brush_refresh_timer.setInterval(30)
            self._brush_refresh_timer.timeout.connect(self._do_brush_refresh)
        if not hasattr(self, '_brush_stroke_dirty'):
            self._brush_stroke_dirty = False

    def _schedule_brush_refresh(self):
        # Coalesce rapid mouse-move paints into a single refresh.
        self._ensure_brush_refresh_timer()
        if not self._brush_refresh_timer.isActive():
            self._brush_refresh_timer.start()

    def _schedule_view_refresh(self, *_args):
        # Cine playback drives one view's slider rapidly: refresh only that
        # view, immediately, so playback is smooth and the other planes are
        # not recomposed on every frame.
        axis = self._cine_axis_for_sender()
        if axis is not None:
            try:
                self._refresh_all(only_axes={axis})
            except Exception:
                pass
            return
        # Coalesce rapid slider/wheel/opacity updates for smooth scrolling.
        self._ensure_brush_refresh_timer()
        if not self._brush_refresh_timer.isActive():
            self._brush_refresh_timer.start()

    def _cine_axis_for_sender(self):
        """Return the view axis whose slider emitted the current signal
        and is playing cine, otherwise None."""
        try:
            s = self.sender()
        except Exception:
            s = None
        if s is None:
            return None
        for name in ('axial', 'coronal', 'sagittal'):
            view = getattr(self, name, None)
            if view is None or getattr(view, 'slider', None) is not s:
                continue
            try:
                return name if view.is_cine_playing() else None
            except Exception:
                return None
        return None

    def _do_brush_refresh(self):
        # Refresh views during drag (fast). Stats/emit are finalized on release.
        # Expensive full-model sync is intentionally NOT done here (done on stroke end).
        try:
            # Crosshair/slider navigation must refresh all MPR planes so the
            # linked coordinates stay synchronized. Only an active 2D brush
            # stroke can safely refresh its single plane; 3D brush edits affect
            # all planes and therefore also refresh every view.
            if not getattr(self, '_brush_stroke_dirty', False):
                self._refresh_all()
            elif getattr(self, '_brush_refresh_all_axes', False):
                self._refresh_all()
            else:
                axis = getattr(self, '_brush_refresh_axis', None)
                self._refresh_all(only_axes={axis} if axis in {'axial', 'coronal', 'sagittal'} else None)
        except Exception:
            pass

    def _finish_brush_stroke(self):
        # Called on mouse release after brush painting.
        if not getattr(self, '_brush_stroke_dirty', False):
            return
        self._brush_stroke_dirty = False
        self._brush_stroke_history_pushed = False
        before = getattr(self, '_brush_stroke_before', {}) or {}
        if before:
            indices = np.fromiter(before.keys(), dtype=np.int64, count=len(before))
            previous = [before[int(index)] for index in indices]
            snapshot = {
                'kind': 'brush_delta', 'indices': indices,
                'mask': np.asarray([item[0] for item in previous], dtype=np.uint8),
                'labels': np.asarray([item[1] for item in previous], dtype=self.seg_model.labels.dtype if self.seg_model is not None else np.uint16),
            }
            self._record_history_snapshot(snapshot)
        self._brush_stroke_before = {}
        try:
            if hasattr(self, '_brush_refresh_timer') and self._brush_refresh_timer.isActive():
                self._brush_refresh_timer.stop()
        except Exception:
            pass
        # Brush voxels were applied directly to both the active mask and the
        # model labelmap as the stroke was drawn; no full-volume sync is needed.
        try:
            self._refresh_all()
        except Exception:
            pass
        try:
            self._update_stats()
        except Exception:
            pass
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _start_freehand(self, plane: str):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            self._freehand_points = []
            self._freehand_plane = None
            self._freehand_slice_index = None
            return
        if self.volume is None:
            return
        if self._active_segment_is_locked():
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
            return
        self._freehand_points = []
        self._freehand_plane = plane
        if plane == 'axial':
            self._freehand_slice_index = int(self.axial.slider.value())
        elif plane == 'coronal':
            self._freehand_slice_index = int(self.coronal.slider.value())
        else:
            self._freehand_slice_index = int(self.sagittal.slider.value())

    def _record_freehand_point(self, plane: str, col: int, row: int):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            return False
        if self._freehand_plane != plane:
            return False
        pt = (int(col), int(row))
        if not self._freehand_points:
            self._freehand_points.append(pt)
            return True
        last = self._freehand_points[-1]
        dx = pt[0] - last[0]
        dy = pt[1] - last[1]
        dist = max(abs(dx), abs(dy))
        if dist <= 1:
            if pt != last:
                self._freehand_points.append(pt)
            return True
        # Interpolate dense points for a smooth contour
        steps = int(dist)
        for i in range(1, steps + 1):
            tt = i / float(steps)
            ip = (int(round(last[0] + dx * tt)), int(round(last[1] + dy * tt)))
            if not self._freehand_points or self._freehand_points[-1] != ip:
                self._freehand_points.append(ip)
        # lightweight status feedback (throttled)
        n = len(self._freehand_points)
        if n % 25 == 0:
            try:
                self.status.setText(f"Freehand drawing... {n} points (release mouse to fill)")
            except Exception:
                pass
        return True

    def _finalize_freehand(self, plane: str):
        mode = self.mode_combo.currentText()
        if mode != "Freehand Draw (fill)":
            # For brush modes, finalize the stroke on mouse release.
            if mode in ("Brush Paint (slice)", "Brush Erase (slice)", "3D Brush Paint", "3D Brush Erase"):
                self._finish_brush_stroke()
            return
        if self._freehand_plane != plane:
            return
        if self._active_segment_is_locked():
            self._freehand_points = []
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
            return
        pts = self._freehand_points
        self._freehand_points = []
        if self.volume is None or len(pts) < 3:
            self.status.setText("Freehand: draw a larger closed shape (need at least 3 points).")
            return
        if not self._ensure_mask():
            return

        zdim, ydim, xdim = self.volume.shape
        plane_name = self._freehand_plane
        idx = int(self._freehand_slice_index) if self._freehand_slice_index is not None else 0

        # Determine 2D slice shape and map points to mask coordinates
        if plane_name == 'axial':
            idx = max(0, min(zdim - 1, idx))
            slice_shape = (ydim, xdim)
            # displayed == mask[idx,:,:], point (col=x,row=y)
            rr_in = [max(0, min(ydim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(xdim - 1, p[0])) for p in pts]
        elif plane_name == 'coronal':
            idx = max(0, min(ydim - 1, idx))
            slice_shape = (zdim, xdim)
            # displayed == mask[::-1, idx, :] shape (z, x); row=y_display => z = zdim-1-y_display
            rr_in = [max(0, min(zdim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(xdim - 1, p[0])) for p in pts]
        else:  # sagittal
            idx = max(0, min(xdim - 1, idx))
            slice_shape = (zdim, ydim)
            # displayed == mask[::-1, :, idx] shape (z, y); row=y_display => z = zdim-1-y_display, col=>y
            rr_in = [max(0, min(zdim - 1, p[1])) for p in pts]
            cc_in = [max(0, min(ydim - 1, p[0])) for p in pts]

        try:
            from skimage.draw import polygon as sk_polygon
            # Smooth contour slightly for a cleaner fill (dense points are already interpolated).
            rr_arr = np.array(rr_in, dtype=np.float32)
            cc_arr = np.array(cc_in, dtype=np.float32)
            if len(rr_arr) >= 7:
                # simple circular moving average
                k = 3  # window radius
                kernel = np.ones(2 * k + 1, dtype=np.float32)
                kernel /= kernel.sum()
                rr_pad = np.concatenate([rr_arr[-k:], rr_arr, rr_arr[:k]])
                cc_pad = np.concatenate([cc_arr[-k:], cc_arr, cc_arr[:k]])
                rr_s = np.convolve(rr_pad, kernel, mode='same')[k:-k]
                cc_s = np.convolve(cc_pad, kernel, mode='same')[k:-k]
                rr_arr, cc_arr = rr_s, cc_s
            rr, cc = sk_polygon(rr_arr, cc_arr, shape=slice_shape)
            self._push_history()
            if plane_name == 'axial':
                self.mask[idx, rr, cc] = 1
            elif plane_name == 'coronal':
                # displayed row r corresponds to z = zdim-1-r
                zz = (zdim - 1 - rr).astype(np.intp)
                valid = (zz >= 0) & (zz < zdim)
                self.mask[zz[valid], idx, cc[valid]] = 1
            else:
                zz = (zdim - 1 - rr).astype(np.intp)
                valid = (zz >= 0) & (zz < zdim)
                self.mask[zz[valid], cc[valid], idx] = 1
            self._update_stats()
            self._refresh_all()
            self.maskChanged.emit(self.mask)
            self.status.setText(f"Freehand contour filled on {plane_name} slice ({len(pts)} points).")
            # Manual hand-drawn contour: invalidate any prior AI (AUTOMATIC) provenance.
            self._mark_segment_edited()
        except Exception as e:
            self.status.setText(f"Freehand fill failed: {e}")
        finally:
            self._freehand_plane = None
            self._freehand_slice_index = None

    def _maybe_shape_tool(self, seed):
        mode = self.mode_combo.currentText()
        if mode not in ("Polygon Fill (slice)", "Rectangle Fill (slice)", "Ellipse Fill (slice)"):
            return
        if self.volume is None:
            return
        if self._active_segment_is_locked():
            seg = self.seg_model.segments.get(self.seg_model.active_label) if self.seg_model else None
            self.status.setText(f"Segment '{getattr(seg, 'name', 'active')}' is locked. Unlock it before editing.")
            return
        if not self._ensure_mask():
            return
        z, y, x = seed
        # axial-slice shape workflow (uses x,y image coords and current axial z)
        self._polygon_points.append((int(x), int(y)))
        self.status.setText(f"{mode}: point {len(self._polygon_points)} added (x={x}, y={y}, z={z}). Rectangle/Ellipse need 2 points; Polygon closes when you click near first point.")
        if mode == "Rectangle Fill (slice)" and len(self._polygon_points) == 2:
            (x0, y0), (x1, y1) = self._polygon_points
            x0, x1 = sorted([max(0, x0), min(self.volume.shape[2] - 1, x1)])
            y0, y1 = sorted([max(0, y0), min(self.volume.shape[1] - 1, y1)])
            self._push_history()
            self.mask[z, y0:y1 + 1, x0:x1 + 1] = 1
            self._polygon_points.clear()
            try: self._sync_mask_to_model()
            except Exception: pass
            self._mark_segment_edited()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText("Rectangle filled on current axial slice.")
        elif mode == "Ellipse Fill (slice)" and len(self._polygon_points) == 2:
            (x0, y0), (x1, y1) = self._polygon_points
            x0, x1 = sorted([x0, x1]); y0, y1 = sorted([y0, y1])
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx = max(1.0, (x1 - x0) / 2.0); ry = max(1.0, (y1 - y0) / 2.0)
            yy, xx = np.ogrid[0:self.volume.shape[1], 0:self.volume.shape[2]]
            region = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            self._push_history()
            self.mask[z][region] = 1
            self._polygon_points.clear()
            try: self._sync_mask_to_model()
            except Exception: pass
            self._mark_segment_edited()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText("Ellipse filled on current axial slice.")
        elif mode == "Polygon Fill (slice)" and len(self._polygon_points) >= 3:
            pts = self._polygon_points
            x_first, y_first = pts[0]
            x_last, y_last = pts[-1]
            dist = ((x_first - x_last) ** 2 + (y_first - y_last) ** 2) ** 0.5
            if dist < 8 or len(pts) >= 20:
                try:
                    from skimage.draw import polygon as sk_polygon
                    rr, cc = sk_polygon([p[1] for p in pts], [p[0] for p in pts], shape=self.volume[z].shape)
                    self._push_history()
                    self.mask[z, rr, cc] = 1
                    self.status.setText(f"Polygon filled on current axial slice ({len(pts)} points).")
                except Exception as e:
                    self.status.setText(f"Polygon fill failed: {e}")
                self._polygon_points.clear()
                self._mark_segment_edited()
                self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)

    def _apply_preset(self, name: str):
        name = (name or "").lower()
        if "skull" in name or "head bone" in name:
            self.thr_min.setValue(250); self.thr_max.setValue(3071)
        elif "trunk bone" in name:
            self.thr_min.setValue(200); self.thr_max.setValue(3071)
        elif "bone" in name:
            self.thr_min.setValue(200); self.thr_max.setValue(3071)
        elif "body contour" in name:
            self.thr_min.setValue(-500); self.thr_max.setValue(3071)
        elif "soft" in name:
            self.thr_min.setValue(-150); self.thr_max.setValue(250)
        elif "lung" in name:
            self.thr_min.setValue(-1000); self.thr_max.setValue(-400)
        elif "angio" in name or "contrast" in name:
            self.thr_min.setValue(150); self.thr_max.setValue(900)

    def _report_measurement(self, m: dict) -> None:
        try:
            txt = self._measurement_text(m)
            if txt:
                m['text'] = txt
                self.status.setText(txt)
        except Exception:
            pass

    def set_window_level(self, wc: float, ww: float, refresh: bool = True) -> None:
        """Set display window/level (for W/L presets from main viewer)."""
        try:
            self._wc = float(wc)
            self._ww = max(1.0, float(ww))
            if refresh:
                self._refresh_all()
        except Exception:
            pass

    def zoom_views(self, factor: float) -> None:
        """Zoom all slice views (used by main toolbar zoom actions)."""
        for v in (getattr(self, 'view_axial', None), getattr(self, 'view_coronal', None), getattr(self, 'view_sagittal', None)):
            if v is None:
                continue
            try:
                old = float(getattr(v, '_zoom_factor', 1.0))
                v._zoom_factor = max(0.2, min(10.0, old * float(factor)))
                v._update_scaled()
            except Exception:
                pass

    def _ensure_mask(self):
        if self.volume is None:
            return False
        if self.mask is None:
            shape = tuple(self.volume.shape)
            try:
                empty = self._run_array_task_sync(
                    "Initialize Mask", "Allocating an empty segmentation mask off the UI thread...",
                    lambda progress=None: np.zeros(shape, dtype=np.uint8),
                )
            except Exception as exc:
                self.status.setText(f"Could not initialize segmentation mask: {exc}")
                return False
            if empty is None:
                return False
            self.mask = empty
        return True

    def _run_array_task_sync(
        self, title: str, label: str, fn, *, cancellable: bool = False
    ):
        """Wait cooperatively for a worker while the Qt event loop stays responsive.

        Cancellation is opt-in: history capture/restore must finish atomically,
        while preview/count operations can safely discard their result.
        """
        if self._closing:
            return None
        from ..qt_tasks import run_background_task

        state = {}
        loop = QEventLoop(self)

        def ready(result):
            state["result"] = result
            loop.quit()

        def failed(message):
            state["error"] = str(message)
            loop.quit()

        def cancelled():
            state["cancelled"] = True
            loop.quit()

        handle = run_background_task(
            self,
            title=title,
            label=label,
            fn=fn,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=0,
            cancellable=bool(cancellable),
            modal=True,
            minimum_duration_ms=0,
        )
        loop.exec()
        try:
            # The result callback can arrive just before QThread has completed
            # its shutdown. Do not stack another synchronous task on a worker
            # that is still unwinding.
            if handle.thread.isRunning() and not handle.thread.wait(1000):
                self.status.setText("Background array task did not stop cleanly.")
                return None
        except RuntimeError:
            pass
        if self._closing or state.get("cancelled"):
            return None
        if "error" in state:
            raise RuntimeError(state["error"])
        return state.get("result")

    def _count_array_value_background(self, array, value, *, operation: str):
        """Count a label/value in chunks on a cancellable worker thread."""
        source = np.asarray(array)
        revision = self._segmentation_revision
        chunk_bytes = 8 * 1024 * 1024
        elements = max(1, chunk_bytes // max(1, int(source.dtype.itemsize)))

        def work(progress=None):
            count = 0
            total = max(1, (int(source.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(source.size), elements), start=1):
                stop = min(int(source.size), start + elements)
                count += int(np.count_nonzero(source.flat[start:stop] == value))
                if progress:
                    progress(index, total, f"Counting voxels for {operation.lower()}...")
            return count

        try:
            result = self._run_array_task_sync(
                operation,
                f"Counting segmentation voxels for {operation.lower()}...",
                work,
                cancellable=True,
            )
        except Exception as exc:
            self.status.setText(f"{operation} cancelled: {exc}")
            return None
        if result is None or revision != self._segmentation_revision:
            return None
        return int(result)

    def _count_nonzero_background(self, array, *, operation: str):
        """Count nonzero voxels in cancellable chunks off the GUI thread."""
        source = np.asarray(array)
        revision = self._segmentation_revision
        elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))

        def work(progress=None):
            count = 0
            total = max(1, (int(source.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(source.size), elements), start=1):
                stop = min(int(source.size), start + elements)
                count += int(np.count_nonzero(source.flat[start:stop]))
                if progress:
                    progress(index, total, f"Counting nonzero voxels for {operation.lower()}...")
            return count

        try:
            result = self._run_array_task_sync(
                operation, f"Counting segmentation voxels for {operation.lower()}...",
                work, cancellable=True,
            )
        except Exception as exc:
            self.status.setText(f"{operation} cancelled: {exc}")
            return None
        if result is None or revision != self._segmentation_revision:
            return None
        return int(result)

    def _record_history_snapshot(self, snapshot) -> None:
        """Commit a prepared undo snapshot after its edit successfully finishes."""
        if snapshot is None:
            return
        self._history.append(snapshot)
        self._trim_history_stack(self._history)
        self._redo.clear()
        self._history_update_ui()

    def _capture_edit_history(self, *, full: bool = False):
        """Prepare an undo state or fail closed before a destructive edit."""
        try:
            snapshot = self._history_snapshot(full=full)
        except Exception as exc:
            notifications.warning(self, "Undo snapshot failed", str(exc))
            return None
        if snapshot is None:
            if not self._closing:
                self.status.setText("Edit was not started because undo state could not be prepared.")
            return None
        return snapshot

    def _run_segmentation_array_transform(
        self,
        arrays: dict[str, np.ndarray],
        transform,
        on_ready,
        *,
        operation: str,
        history_snapshot=None,
        expected_revision: int | None = None,
        current_check=None,
        cancellable: bool = True,
    ):
        """Copy/transform large segmentation arrays off-thread, then commit on GUI.

        An optional undo snapshot is only added after a current worker result is
        accepted. Cancellation, errors, and stale revisions therefore leave
        both the segmentation and undo/redo stacks unchanged.
        """
        if self._closing:
            return None
        from ..qt_tasks import run_background_task

        try:
            references = {name: np.asarray(array) for name, array in arrays.items()}
        except Exception as exc:
            notifications.warning(self, f"{operation} failed", f"Could not prepare inputs: {exc}")
            return None
        revision = self._segmentation_revision
        model_ref = self.seg_model
        labels_ref = getattr(model_ref, "labels", None) if model_ref is not None else None
        mask_ref = self.mask
        volume_ref = self.volume
        if expected_revision is None and isinstance(history_snapshot, dict):
            expected_revision = history_snapshot.get("_revision")
        if ("mask" in references and references["mask"] is not mask_ref
                or "labels" in references and model_ref is not None
                and references["labels"] is not labels_ref
                or "volume" in references and references["volume"] is not volume_ref):
            self.status.setText(f"Segmentation changed before {operation.lower()} could start; please retry.")
            return None
        if expected_revision is not None and int(expected_revision) != revision:
            message = f"Segmentation changed before {operation.lower()} could start; please retry."
            self.status.setText(message)
            return None

        def work(progress=None):
            snapshots = {}
            for name, source in references.items():
                snapshots[name] = _copy_array_background(
                    source, progress, label=f"{name} for {operation.lower()}"
                )
            return transform(snapshots, progress)

        def ready(result):
            if self._closing:
                return
            state_is_current = (
                revision == self._segmentation_revision
                and self.seg_model is model_ref
                and self.mask is mask_ref
                and self.volume is volume_ref
                and (model_ref is None or model_ref.labels is labels_ref)
            )
            if current_check is not None:
                try:
                    state_is_current = state_is_current and bool(current_check())
                except Exception:
                    state_is_current = False
            if not state_is_current:
                message = f"Segmentation changed during {operation.lower()}; the operation was discarded."
                self.status.setText(message)
                notifications.warning(self, f"{operation} cancelled", message)
                return
            try:
                applied = on_ready(result)
            except Exception as exc:
                notifications.warning(self, f"{operation} failed", str(exc))
                return
            if applied is not False:
                self._record_history_snapshot(history_snapshot)

        def failed(message):
            if not self._closing:
                notifications.warning(self, f"{operation} failed", str(message))

        def cancelled():
            if not self._closing:
                self.status.setText(f"{operation} cancelled; no changes were committed.")

        return run_background_task(
            self,
            title=operation,
            label=f"Processing segmentation data for {operation.lower()}...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=0,
            cancellable=bool(cancellable),
            modal=True,
            minimum_duration_ms=0,
        )

    def _history_snapshot(self, *, full: bool = False):
        """Capture undo state without copying/compressing a volume on the GUI thread.

        The method remains synchronous to its callers, but waits in a nested Qt
        event loop while a modal progress dialog keeps editing disabled. The
        copy and streaming compression happen in a worker. A revision/reference
        check rejects a snapshot if any asynchronous edit replaces or changes
        the segmentation before the worker returns.
        """
        if self._closing:
            return None

        labels_ref = None
        active_label = 1
        segments_snapshot = None

        # Segment metadata is lightweight; only the array payload crosses the
        # worker boundary. Re-capture after an overlapping asynchronous edit.
        for _attempt in range(3):
            revision = self._segmentation_revision
            model_at_request = self.seg_model
            volume_at_request = self.volume
            volume_shape = (
                tuple(int(value) for value in volume_at_request.shape)
                if volume_at_request is not None else None
            )
            labels_at_request = getattr(model_at_request, "labels", None) if model_at_request is not None else None
            mask_at_request = self.mask
            if model_at_request is not None:
                try:
                    active_label = int(model_at_request.ensure_active())
                    labels_ref = np.asarray(labels_at_request)
                    if full:
                        segments_snapshot = {
                            int(key): {
                                "name": str(value.name),
                                "color": str(value.color),
                                "opacity": float(getattr(value, "opacity", 0.35)),
                                "visible": bool(getattr(value, "visible", True)),
                                "locked": bool(getattr(value, "locked", False)),
                                "category": str(getattr(value, "category", "General")),
                                "note": str(getattr(value, "note", "")),
                                "algorithm_type": str(getattr(value, "algorithm_type", "MANUAL") or "MANUAL"),
                                "provenance": copy.deepcopy(getattr(value, "provenance", {}) or {}),
                            }
                            for key, value in model_at_request.segments.items()
                        }
                except Exception:
                    model_at_request = None
                    labels_ref = None
            if full and labels_ref is not None:
                kind = "labels"

                # Default-bind the loop variable so the closure cannot pick up
                # a later iteration's value (B023).
                def work(progress=None, _labels_ref=labels_ref):
                    return _pack_history_array_background(
                        _labels_ref, progress, copy_source=True, label="label-volume"
                    )
            elif mask_at_request is not None:
                kind = "mask"
                _mask_at_request = mask_at_request

                def work(progress=None, _mask=_mask_at_request):
                    return _pack_history_array_background(
                        _mask, progress, copy_source=True, label="active-mask"
                    )
            elif labels_ref is not None:
                kind = "mask"
                captured_labels = labels_ref
                captured_active = active_label

                def work(progress=None, _labels=captured_labels, _active=captured_active):
                    if progress:
                        progress(0, 0, "Building active-mask undo snapshot...")
                    active = (_labels == _active).astype(np.uint8)
                    return _pack_history_array_background(
                        active, progress, copy_source=False, label="active-mask"
                    )
            elif volume_shape is not None:
                kind = "mask"
                captured_shape = volume_shape

                def work(progress=None, _shape=captured_shape):
                    if progress:
                        progress(0, 0, "Building empty-mask undo snapshot...")
                    empty_mask = np.zeros(_shape, dtype=np.uint8)
                    return _pack_history_array_background(
                        empty_mask, progress, copy_source=False, label="empty-mask"
                    )
            else:
                return None

            payload = self._run_array_task_sync(
                "Save Undo Snapshot",
                "Preparing undo state off the UI thread...",
                work,
            )
            if self._closing or payload is None:
                return None

            if (revision == self._segmentation_revision
                    and model_at_request is self.seg_model
                    and (model_at_request is None or labels_at_request is model_at_request.labels)
                    and mask_at_request is self.mask
                    and volume_at_request is self.volume):
                if kind == "labels":
                    return {
                        "kind": "labels",
                        "labels": payload,
                        "active_label": active_label,
                        "segments": segments_snapshot or {},
                        "_revision": revision,
                    }
                return {
                    "kind": "mask",
                    "mask": payload,
                    "active_label": active_label,
                    "_revision": revision,
                }

        raise RuntimeError("Segmentation changed repeatedly while preparing undo state; edit was not applied.")

    def _restore_history_snapshot(self, snap):
        if snap is None:
            return
        # Dict snapshot (new format)
        if isinstance(snap, dict):
            kind = snap.get('kind')
            if kind == 'brush_delta':
                indices = np.asarray(snap.get('indices', []), dtype=np.int64)
                if self.mask is not None and indices.size:
                    self.mask.flat[indices] = np.asarray(snap.get('mask', []), dtype=self.mask.dtype)
                if self.seg_model is not None and indices.size:
                    self.seg_model.labels.flat[indices] = np.asarray(snap.get('labels', []), dtype=self.seg_model.labels.dtype)
                return
            if kind == 'labels' and self.seg_model is not None and 'labels' in snap:
                has_segment_snapshot = 'segments' in snap
                segs = snap.get('segments') or {}
                active = int(snap.get('active_label', getattr(self.seg_model, 'active_label', 1)))
                try:
                    segment_labels = {int(key) for key in segs}
                except Exception:
                    segment_labels = set()
                if not segment_labels and not has_segment_snapshot:
                    segment_labels = set(getattr(self.seg_model, "segments", {}))
                if active not in segment_labels and segment_labels:
                    active = min(segment_labels)
                elif has_segment_snapshot and not segment_labels:
                    active = 0
                target_shape = tuple(self.seg_model.labels.shape)
                target_dtype = np.dtype(self.seg_model.labels.dtype)
                history_labels = snap['labels']

                def unpack_labels(progress=None):
                    if progress:
                        progress(0, 2, "Restoring label history...")
                    labels = _unpack_history_array(history_labels)
                    labels = np.asarray(labels).astype(target_dtype, copy=False)
                    if progress:
                        progress(1, 2, "Restoring active mask...")
                    active_mask = (labels == active).astype(np.uint8)
                    if progress:
                        progress(2, 2, "Undo state restored.")
                    return labels, active_mask

                restored = self._run_array_task_sync(
                    "Restore Undo Snapshot", "Restoring labels off the UI thread...", unpack_labels
                )
                if restored is None:
                    return
                labels, active_mask = restored
                if tuple(labels.shape) == target_shape:
                    # Transfer worker-owned arrays; do not make another full
                    # copy on the GUI thread during undo/redo installation.
                    self.seg_model.labels = labels
                    try:
                        from ..segmentation_model import SegmentDef
                        new_segments = {}
                        for key, value in segs.items():
                            try:
                                label_value = int(key)
                            except Exception:
                                continue
                            if not isinstance(value, dict):
                                continue
                            new_segments[label_value] = SegmentDef(
                                label=label_value,
                                name=str(value.get('name') or f'Segment {label_value}'),
                                color=str(value.get('color') or '#3DDC97'),
                                opacity=float(value.get('opacity', 0.35)),
                                visible=bool(value.get('visible', True)),
                                locked=bool(value.get('locked', False)),
                                category=str(value.get('category', 'General')),
                                note=str(value.get('note', '')),
                                algorithm_type=str(value.get('algorithm_type') or 'MANUAL'),
                                provenance=dict(value.get('provenance') or {}),
                            )
                        if has_segment_snapshot:
                            self.seg_model.segments = new_segments
                    except Exception:
                        pass
                    if active not in self.seg_model.segments and self.seg_model.segments:
                        active = sorted(self.seg_model.segments.keys())[0]
                    self.seg_model.active_label = active
                    self.mask = active_mask
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                        self._sync_segment_table()
                    except Exception:
                        pass
                    return
            if kind == 'mask' and 'mask' in snap:
                packed_mask = snap['mask']
                active = int(snap.get('active_label', getattr(self.seg_model, 'active_label', 1) if self.seg_model is not None else 1))

                def unpack_mask(progress=None):
                    if progress:
                        progress(0, 1, "Restoring mask history...")
                    result = _unpack_history_array(packed_mask)
                    if progress:
                        progress(1, 1, "Mask history restored.")
                    return result

                arr = self._run_array_task_sync(
                    "Restore Undo Snapshot", "Restoring mask off the UI thread...", unpack_mask
                )
                if arr is None:
                    return
                self.mask = arr
                try:
                    if self.seg_model is not None:
                        # Ensure active label exists.
                        if active in getattr(self.seg_model, 'segments', {}):
                            self.seg_model.active_label = active
                        self._sync_mask_to_model(force_binary=True)
                        # _sync_mask_to_model also clears protected conflicts in
                        # self.mask; retain this owned snapshot instead of
                        # rebuilding another full-volume active mask here.
                        self._sync_segment_style_fields()
                        self._sync_segment_table()
                except Exception:
                    pass
                return
            # Backward compat: dict with 'labels' but no 'kind'
            if 'labels' in snap and self.seg_model is not None:
                snap2 = dict(snap)
                snap2['kind'] = 'labels'
                return self._restore_history_snapshot(snap2)

        # Legacy/plain mask snapshot (old format)
        arr = np.asarray(snap)
        # History entries are popped before restore; take ownership rather than
        # allocating another full-volume copy on the GUI thread.
        self.mask = arr
        try:
            if self.seg_model is not None:
                self._sync_mask_to_model(force_binary=True)
        except Exception:
            pass

    def _history_used_bytes(self) -> int:
        return sum(_history_snapshot_nbytes(s) for s in (self._history or [])) + \
               sum(_history_snapshot_nbytes(s) for s in (self._redo or []))

    def _history_update_ui(self) -> None:
        """Show the undo/redo stack size against the memory budget in the toolbar."""
        try:
            if hasattr(self, 'btn_undo') and self.btn_undo is not None:
                used = self._history_used_bytes() / (1024.0 * 1024.0)
                limit = self._history_bytes_limit / (1024.0 * 1024.0)
                self.btn_undo.setToolTip(
                    f"Undo — {len(self._history)}/{self._history_limit} steps, "
                    f"{used:.0f} of {limit:.0f} MB history budget"
                )
        except Exception:
            pass

    def _trim_history_stack(self, stack: list) -> list:
        """Enforce the step limit and the memory budget (oldest-first eviction)."""
        limit = max(1, int(getattr(self, '_history_bytes_limit', 512 * 1024 * 1024)))
        try:
            while len(stack) > self._history_limit:
                stack.pop(0)
            used = sum(_history_snapshot_nbytes(s) for s in stack)
            while len(stack) > 1 and used > limit:
                dropped = stack.pop(0)
                used -= _history_snapshot_nbytes(dropped)
        except Exception:
            pass
        return stack

    def _push_history(self, *, full: bool = False):
        snap = self._history_snapshot(full=full)
        self._record_history_snapshot(snap)

    @staticmethod
    def _history_snapshot_is_full(snap) -> bool:
        if not isinstance(snap, dict):
            return False
        return snap.get("kind") == "labels" or (
            "kind" not in snap and "labels" in snap
        )

    def _append_history_entry(self, stack: list, snapshot) -> None:
        stack.append(snapshot)
        self._trim_history_stack(stack)

    def _capture_current_for_history(self, target):
        if isinstance(target, dict) and target.get('kind') == 'brush_delta':
            indices = np.asarray(target.get('indices', []), dtype=np.int64)
            return {
                'kind': 'brush_delta', 'indices': indices.copy(),
                'mask': self.mask.flat[indices].copy() if self.mask is not None and indices.size else np.asarray([], dtype=np.uint8),
                'labels': self.seg_model.labels.flat[indices].copy() if self.seg_model is not None and indices.size else np.asarray([], dtype=np.uint16),
            }
        return self._history_snapshot(full=self._history_snapshot_is_full(target))

    def _undo_mask(self):
        if not self._history:
            return
        target = self._history[-1]
        current = self._capture_current_for_history(target)
        if current is None:
            return
        snap = self._history.pop()
        self._append_history_entry(self._redo, current)
        try:
            self._restore_history_snapshot(snap)
        except Exception as exc:
            self._redo.pop()
            self._history.append(snap)
            self._history_update_ui()
            notifications.warning(self, "Undo failed", str(exc))
            return
        self._update_stats(); self._refresh_all()
        self._history_update_ui()
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _redo_mask(self):
        if not self._redo:
            return
        target = self._redo[-1]
        current = self._capture_current_for_history(target)
        if current is None:
            return
        snap = self._redo.pop()
        self._append_history_entry(self._history, current)
        try:
            self._restore_history_snapshot(snap)
        except Exception as exc:
            self._history.pop()
            self._redo.append(snap)
            self._history_update_ui()
            notifications.warning(self, "Redo failed", str(exc))
            return
        self._update_stats(); self._refresh_all()
        self._history_update_ui()
        try:
            self.maskChanged.emit(self.mask)
        except Exception:
            pass

    def _apply_threshold(self):
        if self.volume is None:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        volume_ref = self.volume
        lo = int(self.thr_min.value())
        hi = int(self.thr_max.value())

        def transform(arrays, progress=None):
            source = arrays["volume"]
            mask = np.empty(source.shape, dtype=np.uint8)
            elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
            total = max(1, (int(source.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(source.size), elements), start=1):
                stop = min(int(source.size), start + elements)
                block = source.flat[start:stop]
                mask.flat[start:stop] = (block >= lo) & (block <= hi)
                if progress:
                    progress(index, total, f"Applying threshold ({index}/{total})...")
            return mask

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool(
                "Threshold", algorithm_type="SEMIAUTOMATIC", family="HistogramAnalysis",
                parameters={"min": lo, "max": hi},
            )
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText(f"Threshold mask applied: [{lo}, {hi}]")
            return True

        self._run_segmentation_array_transform(
            {"volume": volume_ref}, transform, apply_result,
            operation="Apply threshold", history_snapshot=history_snapshot,
        )

    def _apply_region_grow(self):
        if self.volume is None or self._seed is None:
            notifications.information(self, "Seed required", "Click on a slice to select a seed point first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image/scipy is required for region growing.")
            return
        seed = tuple(int(value) for value in self._seed)
        volume_ref = self.volume
        try:
            seed_val = float(volume_ref[seed])
        except Exception:
            notifications.warning(self, "Region grow failed", "The selected seed is outside the volume.")
            return
        tolerance = float(self.tolerance_spin.value())
        lo, hi = seed_val - tolerance, seed_val + tolerance
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return

        def transform(arrays, progress=None):
            volume = arrays["volume"]
            condition = np.empty(volume.shape, dtype=bool)
            elements = max(1, (8 * 1024 * 1024) // max(1, int(volume.dtype.itemsize)))
            total = max(1, (int(volume.size) + elements - 1) // elements)
            for index, start in enumerate(range(0, int(volume.size), elements), start=1):
                stop = min(int(volume.size), start + elements)
                values = volume.flat[start:stop]
                condition.flat[start:stop] = (values >= lo) & (values <= hi)
                if progress:
                    progress(index, total, f"Preparing region-grow range ({index}/{total})...")
            if progress:
                progress(0, 0, "Finding the connected region from the seed...")
            labeled, _component_count = ndi.label(condition)
            label_at_seed = int(labeled[seed])
            if label_at_seed == 0:
                result = condition.astype(np.uint8)
            else:
                result = (labeled == label_at_seed).astype(np.uint8)
            if progress:
                progress(1, 1, "Region-grow mask ready.")
            return result

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool(
                "Region grow", algorithm_type="SEMIAUTOMATIC", family="NeighborhoodAnalysis",
                parameters={"seed_value": round(seed_val, 2), "tolerance": round(tolerance, 2)},
            )
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText(f"Region growing done (seed={seed_val:.0f}, tol=±{tolerance:.0f}).")
            return True

        self._run_segmentation_array_transform(
            {"volume": volume_ref}, transform, apply_result,
            operation="Region growing", history_snapshot=history_snapshot,
        )

    def _fill_holes(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return

        def transform(arrays, progress=None):
            source = arrays["mask"]
            out = np.empty(source.shape, dtype=np.uint8)
            total = max(1, int(source.shape[0]))
            for index in range(source.shape[0]):
                out[index] = ndi.binary_fill_holes(source[index])
                if progress:
                    progress(index + 1, total + 1, f"Filling holes in slice {index + 1}/{total}...")
            filled = ndi.binary_fill_holes(out).astype(np.uint8)
            if progress:
                progress(total + 1, total + 1, "Finishing 3D hole fill...")
            return filled

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool("Fill holes", family="MorphologicalOperations")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"mask": self.mask}, transform, apply_result,
            operation="Fill holes", history_snapshot=history_snapshot,
        )

    def _morph(self, kind: str):
        if self.mask is None or not _SKIMAGE_OK:
            return
        if kind not in {"open", "close", "dilate", "erode"}:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        from skimage.morphology import (
            ball,
            binary_closing,
            binary_dilation,
            binary_erosion,
            binary_opening,
        )
        operations = {
            "open": binary_opening,
            "close": binary_closing,
            "dilate": binary_dilation,
            "erode": binary_erosion,
        }

        def transform(arrays, progress=None):
            if progress:
                progress(0, 0, f"Applying {kind} morphology...")
            result = operations[kind](arrays["mask"] > 0, ball(1)).astype(np.uint8)
            if progress:
                progress(1, 1, "Morphological mask ready.")
            return result

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool(f"Morphological {kind}", family="MorphologicalOperations")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"mask": self.mask}, transform, apply_result,
            operation=f"Morphological {kind}", history_snapshot=history_snapshot,
        )

    def _remove_small_islands(self, min_size: int = 500) -> None:
        if self.mask is None or not _SKIMAGE_OK:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        try:
            from skimage.morphology import remove_small_objects
        except Exception as exc:
            notifications.warning(self, "Remove small islands failed", str(exc))
            return

        def transform(arrays, progress=None):
            if progress:
                progress(0, 0, "Removing small connected islands...")
            result = remove_small_objects(arrays["mask"] > 0, min_size=int(min_size)).astype(np.uint8)
            if progress:
                progress(1, 1, "Island removal complete.")
            return result

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool(
                "Remove small islands", family="MorphologicalOperations",
                parameters={"min_size_voxels": int(min_size)},
            )
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            self.status.setText(f"Removed small islands (< {min_size} voxels).")
            return True

        self._run_segmentation_array_transform(
            {"mask": self.mask}, transform, apply_result,
            operation="Remove small islands", history_snapshot=history_snapshot,
        )

    def _keep_largest(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return

        def transform(arrays, progress=None):
            if progress:
                progress(0, 0, "Finding connected components...")
            labeled, count = ndi.label(arrays["mask"])
            if count == 0:
                return None
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            if progress:
                progress(1, 1, "Preparing largest component...")
            return (labeled == largest).astype(np.uint8)

        def apply_result(mask):
            if mask is None:
                self.status.setText("No mask components found.")
                return False
            self.mask = mask
            self._mark_segment_tool("Keep largest component", family="MorphologicalOperations")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"mask": self.mask}, transform, apply_result,
            operation="Keep largest component", history_snapshot=history_snapshot,
        )

    def _clear_mask(self, _checked=False):
        """Compatibility action used by Refine and the active-segment controls."""
        self._clear_current_mask()

    def _clear_legacy_mask(self, operation: str):
        """Clear the single binary mask when no multi-label model is installed."""
        if self.volume is None:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        shape = tuple(self.volume.shape)

        def transform(_arrays, progress=None):
            mask = np.zeros(shape, dtype=np.uint8)
            if progress:
                progress(1, 1, "Empty mask ready.")
            return mask

        def apply_result(mask):
            self.mask = mask
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {}, transform, apply_result,
            operation=operation, history_snapshot=history_snapshot,
        )

    def _clear_current_mask(self):
        """Clear only the active segment, preserving every other label."""
        if self.volume is None:
            return
        if self.seg_model is None:
            self._clear_legacy_mask("Clear current mask")
            return
        if not self._sync_mask_to_model():
            return
        model_ref = self.seg_model
        labels_ref = model_ref.labels
        active_label = int(model_ref.ensure_active())
        shape = tuple(int(value) for value in labels_ref.shape)
        history_snapshot = self._capture_edit_history(full=True)
        if history_snapshot is None:
            return
        chunk_bytes = 8 * 1024 * 1024

        def transform(arrays, progress=None):
            labels = arrays["labels"]
            elements = max(1, chunk_bytes // max(1, int(labels.dtype.itemsize)))
            total = max(1, (int(labels.size) + elements - 1) // elements)
            changed = False
            labels_flat = labels.flat
            for index, start in enumerate(range(0, int(labels.size), elements), start=1):
                stop = min(int(labels.size), start + elements)
                block = labels_flat[start:stop]
                active = block == active_label
                if np.any(active):
                    block[active] = 0
                    labels_flat[start:stop] = block
                    changed = True
                if progress:
                    progress(index, total, "Clearing the active segment...")
            return labels, np.zeros(shape, dtype=np.uint8), changed

        def apply_result(result):
            labels, empty_mask, changed = result
            if not changed:
                self.status.setText("The active segment is already empty.")
                return False
            model_ref.labels = labels
            self.mask = empty_mask
            self._mark_segment_edited(active_label)
            self._sync_segment_combo()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"labels": labels_ref}, transform, apply_result,
            operation="Clear current mask", history_snapshot=history_snapshot,
        )

    def _clear_all_masks(self, *, confirm: bool = True):
        """Clear voxels for all segments but retain their definitions and colors."""
        if self.volume is None:
            return
        if confirm:
            answer = notifications.question(
                self,
                "Clear all masks",
                "Clear all labeled voxels? Segment names, colors, and settings will be kept. Undo is available.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        if self.seg_model is None:
            self._clear_legacy_mask("Clear all masks")
            return
        if not self._sync_mask_to_model():
            return
        model_ref = self.seg_model
        labels_ref = model_ref.labels
        shape = tuple(int(value) for value in labels_ref.shape)
        history_snapshot = self._capture_edit_history(full=True)
        if history_snapshot is None:
            return
        chunk_bytes = 8 * 1024 * 1024

        def transform(arrays, progress=None):
            labels = arrays["labels"]
            elements = max(1, chunk_bytes // max(1, int(labels.dtype.itemsize)))
            total = max(1, (int(labels.size) + elements - 1) // elements)
            cleared_labels = set()
            labels_flat = labels.flat
            for index, start in enumerate(range(0, int(labels.size), elements), start=1):
                stop = min(int(labels.size), start + elements)
                block = labels_flat[start:stop]
                cleared_labels.update(int(value) for value in np.unique(block) if int(value) != 0)
                block.fill(0)
                labels_flat[start:stop] = block
                if progress:
                    progress(index, total, "Clearing all segment masks...")
            return labels, np.zeros(shape, dtype=np.uint8), tuple(sorted(cleared_labels))

        def apply_result(result):
            labels, empty_mask, cleared_labels = result
            if not cleared_labels:
                self.status.setText("All masks are already empty.")
                return False
            model_ref.labels = labels
            self.mask = empty_mask
            for label in cleared_labels:
                self._mark_segment_edited(label)
            self._sync_segment_combo()
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"labels": labels_ref}, transform, apply_result,
            operation="Clear all masks", history_snapshot=history_snapshot,
        )

    # ---------- per-segment provenance (DICOM SEG algorithm type) ----------

    _AI_PROVENANCE_KEYS = ('algorithm_type', 'name', 'version', 'source', 'family',
                           'parameters', 'job_id', 'model_id', 'model_hash')

    def _set_segment_provenance(self, label: int, prov: dict | None) -> None:
        """Record provenance for one segment (kept in SegmentDef fields)."""
        try:
            if self.seg_model is None:
                return
            seg = self.seg_model.segments.get(int(label))
            if seg is None:
                return
            p = dict(getattr(seg, 'provenance', {}) or {})
            for k in self._AI_PROVENANCE_KEYS:
                if prov and k in prov and prov[k] is not None:
                    p[k] = prov[k]
            seg.provenance = p
            if prov and prov.get('algorithm_type'):
                seg.algorithm_type = str(prov['algorithm_type']).upper()
        except Exception:
            pass

    def _mark_segment_edited(self, label=None) -> None:
        """Record that a segment was edited with a built-in tool.

        A manual edit invalidates a prior AUTOMATIC (AI) or SEMIAUTOMATIC
        provenance: the result is no longer purely algorithmic output, so it
        is exported as SEMIAUTOMATIC (refined), never as AUTOMATIC again.
        """
        try:
            if self.seg_model is None:
                return
            if label is None:
                label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            seg = self.seg_model.segments.get(int(label))
            if seg is None:
                return
            cur = str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL').upper()
            if cur == 'AUTOMATIC':
                seg.algorithm_type = 'SEMIAUTOMATIC'
                p = dict(getattr(seg, 'provenance', {}) or {})
                p['refined_manually'] = True
                p.setdefault('name', 'MedView manual refinement')
                seg.provenance = p
        except Exception:
            pass

    def _mark_segment_tool(self, tool_name: str, *, algorithm_type: str = 'SEMIAUTOMATIC',
                           family: str = 'MorphologicalOperations', parameters: dict | None = None) -> None:
        """Record that the active segment was produced by a built-in tool."""
        try:
            lbl = int(getattr(self.seg_model, 'active_label', 1) or 1) if self.seg_model is not None else 1
            prov = {
                'algorithm_type': algorithm_type,
                'name': f'MedView {tool_name}',
                'version': _medview_version(),
                'source': 'MedView',
                'family': family,
            }
            if parameters:
                prov['parameters'] = dict(parameters)
            self._set_segment_provenance(lbl, prov)
        except Exception:
            pass

    def _mark_segments_ai(
        self, labels, job_id: str, model_id: str, model_hash: str = '',
        *, present_labels=None,
    ) -> None:
        """Record AUTOMATIC provenance using worker-supplied present labels."""
        try:
            if self.seg_model is None:
                return
            if present_labels is None:
                label_volume = self.seg_model.labels
                summary = self._run_array_task_sync(
                    "Check AI label provenance",
                    "Checking imported segment labels off the UI thread...",
                    lambda progress=None: _summarize_label_volume_background(label_volume, progress),
                )
                present_labels = summary["labels"] if summary is not None else ()
            present = {int(value) for value in present_labels if int(value) != 0}
            provenance = {
                'algorithm_type': 'AUTOMATIC',
                'name': str(model_id or 'MedView AI model'),
                'version': _medview_version(),
                'source': 'MedView AI service',
                'family': 'ArtificialIntelligence',
                'job_id': str(job_id or ''),
                'model_id': str(model_id or ''),
                'model_hash': str(model_hash or ''),
            }
            for raw_label in labels:
                try:
                    label = int(raw_label)
                except (TypeError, ValueError):
                    continue
                if label in present:
                    self._set_segment_provenance(label, provenance)
        except Exception:
            pass

    def _mark_all_present_segments_ai(self, job_id: str, model_id: str, model_hash: str = '') -> None:
        """Record AUTOMATIC provenance for present labels, computed in a worker."""
        try:
            if self.seg_model is None:
                return
            labels_ref = self.seg_model.labels
            summary = self._run_array_task_sync(
                "Check AI label provenance",
                "Checking imported segment labels off the UI thread...",
                lambda progress=None: _summarize_label_volume_background(labels_ref, progress),
            )
            if summary is not None:
                present = summary["labels"]
                self._mark_segments_ai(
                    present, job_id, model_id, model_hash, present_labels=present
                )
        except Exception:
            pass

    def _segment_provenance_map(self) -> dict:
        """Provenance dict keyed by label value, for export_dicom_seg()."""
        out = {}
        try:
            if self.seg_model is not None:
                for lbl, seg in (self.seg_model.segments or {}).items():
                    p = dict(getattr(seg, 'provenance', {}) or {})
                    p.setdefault('algorithm_type', str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL'))
                    out[int(lbl)] = p
        except Exception:
            pass
        return out

    def _apply_imported_seg_metadata(self, meta: dict | None) -> None:
        """Carry DICOM SEG segment names/provenance onto the imported segments.

        The SEG labelmap uses segment numbers as voxel values, so the SEG
        ``segment_number`` maps directly to the model's label value.
        """
        if self.seg_model is None or not isinstance(meta, dict):
            return
        segs_meta = meta.get('segments')
        medview_summary = meta.get('medview_summary')
        if isinstance(medview_summary, dict) and isinstance(medview_summary.get('labels'), list):
            # MedView's multi-label NIfTI export stores one descriptor per
            # original label in <volume>.summary.json. Restore display metadata
            # by label value; never alter the voxel labelmap itself.
            segs_meta = [
                {
                    "segment_number": entry.get("label"),
                    "segment_label": entry.get("name"),
                    "color": entry.get("color"),
                    "visible": entry.get("visible", True),
                    "locked": entry.get("locked", False),
                }
                for entry in medview_summary["labels"] if isinstance(entry, dict)
            ]
        if not isinstance(segs_meta, list) or not segs_meta:
            return
        from ..segmentation_model import SegmentDef
        for s in segs_meta:
            try:
                if not isinstance(s, dict):
                    continue
                lbl = int(s.get('segment_number') or 0)
                if lbl <= 0:
                    continue
                seg = self.seg_model.segments.get(lbl)
                if seg is None:
                    seg = SegmentDef(label=lbl, name=f"Segment {lbl}")
                    self.seg_model.segments[lbl] = seg
                seg_name = str(s.get('segment_label') or '').strip()
                if seg_name and (seg.name in (f"Segment {lbl}", "") or seg.name.startswith("Segment ")):
                    seg.name = seg_name
                color = s.get('color')
                if isinstance(color, str) and color.strip():
                    seg.color = color.strip()
                if 'visible' in s:
                    seg.visible = bool(s.get('visible'))
                if 'locked' in s:
                    seg.locked = bool(s.get('locked'))
                at = str(s.get('algorithm_type') or '').upper().strip()
                if at in ('MANUAL', 'SEMIAUTOMATIC', 'AUTOMATIC'):
                    seg.algorithm_type = at
                ident = s.get('algorithm_identification') if isinstance(s.get('algorithm_identification'), dict) else {}
                alg_name = str(s.get('algorithm_name') or ident.get('name') or '').strip()
                if at and at != 'MANUAL':
                    prov = dict(getattr(seg, 'provenance', {}) or {})
                    prov['algorithm_type'] = at
                    if alg_name:
                        prov['name'] = alg_name
                    if ident.get('version'):
                        prov['version'] = str(ident['version'])
                    if ident.get('source'):
                        prov['source'] = str(ident['source'])
                    if ident.get('family'):
                        prov['family'] = str(ident['family'])
                    if ident.get('parameters'):
                        # AlgorithmParameters is a flat "k=v,k=v" string in DICOM.
                        prov['parameters_raw'] = str(ident['parameters'])
                    seg.provenance = prov
                elif at == 'MANUAL':
                    seg.provenance = dict(getattr(seg, 'provenance', {}) or {})
                    seg.provenance['algorithm_type'] = 'MANUAL'
            except Exception:
                continue
        try:
            self._sync_segment_combo()
            self._sync_segment_style_fields()
            self._sync_segment_table()
        except Exception:
            pass

    def _update_stats(self):
        """Debounce volume-wide mask counting and calculate it in a worker."""
        self._quick_stats_generation += 1
        generation = self._quick_stats_generation
        # Any report computed from older labels/mask state is no longer valid.
        self._segment_report_generation += 1
        report_task = self._segment_report_task
        if report_task is not None:
            try:
                report_task.cancel()
            except Exception:
                pass

        if self.mask is None or self.volume is None:
            self._pending_quick_stats = None
            self._quick_stats_timer.stop()
            self.stats_label.setText("Mask: empty")
            return
        if self._closing:
            return

        self._pending_quick_stats = (
            self.mask,
            int(np.asarray(self.mask).size),
            float(
                getattr(self.geometry, "voxel_volume_mm3", None)
                or self._spacing_col * self._spacing_row * self._slice_spacing
            ),
            generation,
        )
        self.stats_label.setText("Updating mask statistics...")
        self._quick_stats_timer.start()

    def _start_pending_quick_stats(self):
        request = self._pending_quick_stats
        if request is None or self._closing:
            return
        if self._quick_stats_task is not None:
            try:
                self._quick_stats_task.cancel()
            except Exception:
                pass
            return

        from ..qt_tasks import run_background_task
        mask_ref, total, voxel_volume, generation = request
        self._pending_quick_stats = None
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._quick_stats_task is handle:
                self._quick_stats_task = None

        def is_current() -> bool:
            return not self._closing and generation == self._quick_stats_generation

        def work(progress=None):
            if progress:
                progress(0, 1, "Counting mask voxels...")
            count = int(np.count_nonzero(mask_ref))
            if progress:
                progress(1, 1, "Updating mask summary...")
            return count

        def ready(count):
            clear_handle()
            if is_current():
                percent = (count / total * 100.0) if total else 0.0
                volume_mm3 = count * voxel_volume
                self.stats_label.setText(
                    f"Mask voxels: {count} ({percent:.2f}%)\n"
                    f"Volume: {volume_mm3:.0f} mm³ ({volume_mm3/1000.0:.2f} cm³)"
                )
            if self._pending_quick_stats is not None:
                QTimer.singleShot(0, self._start_pending_quick_stats)

        def failed(message):
            clear_handle()
            if is_current():
                self.stats_label.setText(f"Mask statistics failed: {message}")
            if self._pending_quick_stats is not None:
                QTimer.singleShot(0, self._start_pending_quick_stats)

        def cancelled():
            clear_handle()
            if is_current():
                self.stats_label.setText("Mask statistics cancelled.")
            if self._pending_quick_stats is not None:
                QTimer.singleShot(0, self._start_pending_quick_stats)

        handle = run_background_task(
            self,
            title="Update Mask Statistics",
            label="Counting mask voxels...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=1,
            cancellable=True,
            modal=False,
            minimum_duration_ms=700,
        )
        handle_ref["handle"] = handle
        self._quick_stats_task = handle

    def _show_segment_stats(self):
        if self.seg_model is None or self.volume is None:
            return
        if self._closing:
            return
        if self._segment_report_task is not None:
            self.status.setText("Segment statistics are already being calculated.")
            return

        # Retain references cheaply; snapshot/copy large arrays in the worker so
        # the GUI does not block on multi-hundred-megabyte mask copies.
        labels_ref = self.seg_model.labels
        mask_ref = self.mask
        volume_ref = self.volume
        geometry = self.geometry
        active_label = int(self.seg_model.ensure_active())
        protect_other_labels = True
        try:
            protect_other_labels = bool(self.protect_other_labels_chk.isChecked())
        except Exception:
            pass
        segments_snapshot = copy.deepcopy(self.seg_model.segments)
        revision = self._segmentation_revision

        self._segment_report_generation += 1
        generation = self._segment_report_generation
        from ..qt_tasks import run_background_task
        handle_ref = {}

        def clear_handle():
            handle = handle_ref.get("handle")
            if self._segment_report_task is handle:
                self._segment_report_task = None

        def is_current() -> bool:
            return (
                not self._closing
                and generation == self._segment_report_generation
                and revision == self._segmentation_revision
            )

        def work(progress=None):
            from ..segmentation_model import SegmentDef

            labels = np.array(labels_ref, copy=True)
            if mask_ref is not None and np.asarray(mask_ref).shape == labels.shape:
                mask_array = np.asarray(mask_ref)
                try:
                    is_binary = (int(mask_array.min()) >= 0 and int(mask_array.max()) <= 1)
                except Exception:
                    is_binary = False
                if is_binary:
                    active_mask = mask_array > 0
                    has_other = bool(np.any((labels != 0) & (labels != active_label)))
                    if not protect_other_labels or not has_other:
                        labels[(labels == active_label) & (~active_mask)] = 0
                        labels[active_mask] = active_label
                    else:
                        blocked = active_mask & (labels != 0) & (labels != active_label)
                        safe_mask = active_mask & (~blocked)
                        labels[(labels == active_label) & (~safe_mask)] = 0
                        labels[safe_mask & ((labels == 0) | (labels == active_label))] = active_label
                else:
                    labels[:] = np.clip(mask_array, 0, 65535).astype(labels.dtype)

            model = SegmentationModel(labels.shape)
            model.labels = labels.astype(np.uint8, copy=False)
            model.segments = copy.deepcopy(segments_snapshot)
            if active_label in model.segments:
                model.active_label = active_label

            found_labels = {int(v) for v in np.unique(model.labels) if int(v) != 0}
            palette = ['#00ff66', '#ff4444', '#44aaff', '#ffcc00', '#ff66ff', '#00ffff',
                       '#ffaa44', '#88ff00', '#ff8844', '#99ddff', '#cc88ff', '#66ffcc']
            for label in sorted(found_labels):
                if label not in model.segments:
                    model.segments[label] = SegmentDef(
                        label=label,
                        name=f"Segment {label}",
                        color=palette[(max(1, label) - 1) % len(palette)],
                    )
            if not model.segments:
                return "No segments."

            lines = []
            labels_to_report = sorted(model.segments)
            for index, label in enumerate(labels_to_report, start=1):
                if progress:
                    progress(index - 1, len(labels_to_report), f"Calculating statistics for segment {label}...")
                stats = model.stats_for_label(label, volume_zyx=volume_ref, geometry=geometry)
                lines.append(f"[{stats.label}] {stats.name}")
                lines.append(f"  Voxels: {stats.voxel_count}")
                lines.append(f"  Volume: {stats.volume_mm3:.2f} mm³ ({stats.volume_cm3:.3f} cm³)")
                if stats.surface_area_mm2 is not None:
                    lines.append(f"  Surface area: {stats.surface_area_mm2:.2f} mm²")
                if stats.bbox_size_mm_zyx:
                    z_size, y_size, x_size = stats.bbox_size_mm_zyx
                    lines.append(f"  BBox size (z,y,x mm): {z_size:.2f}, {y_size:.2f}, {x_size:.2f}")
                if stats.centroid_patient_xyz:
                    px, py, pz = stats.centroid_patient_xyz
                    lines.append(f"  Centroid patient (LPS mm): {px:.2f}, {py:.2f}, {pz:.2f}")
                if stats.intensity_mean is not None:
                    lines.append(
                        f"  Intensity: mean {stats.intensity_mean:.2f}, min {stats.intensity_min:.2f}, "
                        f"max {stats.intensity_max:.2f}, std {stats.intensity_std:.2f}"
                    )
                lines.append("")
                if progress:
                    progress(index, len(labels_to_report), f"Calculated segment {label} ({index}/{len(labels_to_report)})")
            return "\n".join(lines)

        def ready(text):
            clear_handle()
            if is_current():
                notifications.information(self, "Segment Statistics", text or "No segments.")

        def failed(message):
            clear_handle()
            if is_current():
                notifications.warning(self, "Segment Statistics", f"Could not calculate statistics: {message}")

        def cancelled():
            clear_handle()
            if is_current():
                self.status.setText("Segment statistics cancelled.")

        handle = run_background_task(
            self,
            title="Segment Statistics",
            label="Calculating per-segment geometry and intensity...",
            fn=work,
            on_done=ready,
            on_error=failed,
            on_cancel=cancelled,
            maximum=max(1, len(segments_snapshot)),
            cancellable=True,
            modal=False,
            minimum_duration_ms=500,
        )
        handle_ref["handle"] = handle
        self._segment_report_task = handle
        self.status.setText("Calculating segment statistics in the background...")

    def _export_mask(self):
        logging.getLogger("medview.segmentation").info("Mask export requested")
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Mask", "mask.npy", "NumPy Array (*.npy)")
        if not path:
            return
        self._sync_mask_to_model()
        self._invalidate_segment_report()
        mask_source = np.asarray(self.mask)
        mask = None
        segment_sidecar_metadata = self._segment_sidecar_metadata()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing mask export...")
            np.save(path, mask)
            label_counts = _label_counts_for_summary(mask)
            if progress: progress(100, 100, "Done")
            return {"path": path, "label_counts": label_counts}

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'], kind='mask_npy', label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            msg = f"Mask saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Mask saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        def start_io(snapshots):
            nonlocal mask
            mask = snapshots["mask"]
            self._run_io_with_progress(
                "Export Mask", "Exporting mask (.npy)...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"mask": mask_source}, start_io, operation="Mask export"
        )

    def _export_nifti(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export NIfTI", "segmentation.nii.gz", "NIfTI (*.nii.gz *.nii)")
        if not path:
            return
        self._sync_mask_to_model()
        self._invalidate_segment_report()
        geom = getattr(self, 'geometry', None)
        geometry = self._geometry_manifest_dict() if geom is not None else None
        export_mask = self.mask
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                export_mask = self.seg_model.labels
        except Exception:
            export_mask = self.mask
        mask_source = np.asarray(export_mask)
        mask = None
        segment_sidecar_metadata = self._segment_sidecar_metadata()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing NIfTI export...")
            export_array = np.asarray(mask).astype(np.uint16, copy=False)
            from ..segmentation.io.nifti_io import export_labelmap_nifti
            if progress: progress(30, 100, "Writing NIfTI file...")
            export_labelmap_nifti(path, export_array, geometry=geometry, metadata={"source": "medview"})
            label_counts = _label_counts_for_summary(export_array)
            if progress: progress(100, 100, "Done")
            return {"path": path, "label_counts": label_counts}

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'], kind='mask_nifti', label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            msg = f"NIfTI saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"NIfTI saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        def start_io(snapshots):
            nonlocal mask
            mask = snapshots["mask"]
            self._run_io_with_progress(
                "Export NIfTI", "Exporting NIfTI mask...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "NIfTI export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"mask": mask_source}, start_io, operation="NIfTI export"
        )

    def _export_active_segment_nifti(self):
        """Export only the selected segment as a geometry-preserving binary NIfTI."""
        if self.mask is None:
            notifications.information(self, "No mask", "Create or import a segment first.")
            return
        self._sync_mask_to_model()
        active_label = self._active_label_value()
        segment = None
        labels_source = np.asarray(self.mask)
        if self.seg_model is not None:
            labels_source = np.asarray(self.seg_model.labels)
            segment = self.seg_model.segments.get(active_label)
        segment_name = str(getattr(segment, "name", f"Segment {active_label}"))
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in segment_name).strip("_") or f"segment_{active_label}"
        default_path = f"{safe_name}_mask.nii.gz"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Active Segment Mask", default_path,
            "NIfTI mask (*.nii.gz *.nii)",
        )
        if not path:
            return
        geometry = self._geometry_manifest_dict() if getattr(self, "geometry", None) is not None else None
        segment_sidecar_metadata = self._segment_sidecar_metadata()
        binary_mask = None

        def work(progress=None):
            if progress: progress(10, 100, "Preparing selected binary segment...")
            export_array = np.asarray(binary_mask, dtype=np.uint8)
            if not np.any(export_array):
                raise ValueError("The active segment contains no voxels to export")
            from ..segmentation.io.nifti_io import export_labelmap_nifti
            if progress: progress(45, 100, "Writing geometry-preserving NIfTI mask...")
            export_labelmap_nifti(
                path, export_array, geometry=geometry,
                metadata={"source": "medview", "export_kind": "active_segment_binary_mask",
                          "active_label": int(active_label), "segment_name": segment_name},
            )
            if progress: progress(100, 100, "Done")
            return {"path": path, "label": int(active_label), "name": segment_name,
                    "voxel_count": int(np.count_nonzero(export_array))}

        def done(result):
            sidecar = self._write_export_sidecar(
                result["path"], kind="active_segment_binary_nifti",
                label_counts={1: result["voxel_count"]},
                segment_metadata=segment_sidecar_metadata,
            )
            message = (f"Binary mask for [{result['label']}] {result['name']} saved:\n"
                       f"{result['path']}\n\nForeground voxels: {result['voxel_count']:,}")
            if sidecar:
                message += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Active segment mask saved: {result['path']}")
            notifications.information(self, "Export complete", message)

        def start_io(snapshots):
            nonlocal binary_mask
            source = snapshots["labels"]
            if self.seg_model is None:
                binary_mask = np.asarray(source != 0, dtype=np.uint8)
            else:
                binary_mask = np.asarray(source == int(active_label), dtype=np.uint8)
            self._run_io_with_progress(
                "Export Active Segment", "Exporting selected segment as NIfTI mask...", work,
                on_done=done,
                on_error=lambda msg: notifications.warning(self, "Active segment export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"labels": labels_source}, start_io,
            operation="Active segment binary NIfTI export",
        )

    def _export_nrrd(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export NRRD", "segmentation.nrrd", "NRRD (*.nrrd)")
        if not path:
            return
        self._sync_mask_to_model()
        self._invalidate_segment_report()
        geom = getattr(self, 'geometry', None)
        geometry = self._geometry_manifest_dict() if geom is not None else None
        export_mask = self.mask
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                export_mask = self.seg_model.labels
        except Exception:
            export_mask = self.mask
        mask_source = np.asarray(export_mask)
        mask = None
        segment_sidecar_metadata = self._segment_sidecar_metadata()

        def work(progress=None):
            if progress: progress(10, 100, "Preparing NRRD export...")
            export_array = np.asarray(mask).astype(np.uint16, copy=False)
            from ..segmentation.io.nrrd_io import save_nrrd
            if progress: progress(30, 100, "Writing NRRD file...")
            save_nrrd(path, export_array, geometry=geometry, metadata={"source": "medview"})
            label_counts = _label_counts_for_summary(export_array)
            if progress: progress(100, 100, "Done")
            return {"path": path, "label_counts": label_counts}

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'], kind='mask_nrrd', label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            msg = f"NRRD saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"NRRD saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        def start_io(snapshots):
            nonlocal mask
            mask = snapshots["mask"]
            self._run_io_with_progress(
                "Export NRRD", "Exporting NRRD mask...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "NRRD export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"mask": mask_source}, start_io, operation="NRRD export"
        )

    def _export_dicom_seg(self):
        if self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export DICOM SEG", "segmentation.dcm", "DICOM SEG (*.dcm)")
        if not path:
            return
        try:
            self._sync_mask_to_model()
            self._invalidate_segment_report()
            # Resampled masks live on the output geometry, not the source frame
            # grid. Keep original DICOMs as references and encode the SEG with
            # its own patient-space geometry in that case.
            resampled = bool(getattr(self._prepared_volume, "resampled", False))
            volume_images = list(
                (getattr(self, "_source_images", None) if resampled else
                 getattr(self, "_volume_images", None)) or []
            )
            if not volume_images:
                # SEG export only needs each source instance's dataset for
                # geometry/provenance, not its decoded pixels - which may have
                # been released once the volume was stacked. Keep one entry per
                # distinct instance so multi-frame series do not repeat theirs.
                seen_sources: set[str] = set()
                for im in (self.images or []):
                    ds = getattr(im, "dataset", None)
                    if ds is None:
                        continue
                    key = str(getattr(ds, "SOPInstanceUID", "") or "") or f"obj:{id(ds)}"
                    if key in seen_sources:
                        continue
                    seen_sources.add(key)
                    volume_images.append(im)
            source_datasets = []
            for im in volume_images:
                ds = getattr(im, 'dataset', None)
                if ds is not None:
                    source_datasets.append(ds)
            if not source_datasets:
                raise ValueError("No original source DICOM datasets are available for DICOM SEG export.")
            if not resampled and self.mask is not None and len(source_datasets) != int(self.mask.shape[0]):
                raise ValueError(
                    f"Source slice count ({len(source_datasets)}) does not match mask slices ({int(self.mask.shape[0])}). "
                    "The segmentation volume and source DICOM series must match."
                )
            geometry_for_export = self.geometry
            label_map = {}
            export_mask = self.mask
            try:
                if self.seg_model is not None:
                    for seg in self.seg_model.segments.values():
                        label_map[int(seg.label)] = str(seg.name)
                    # Export the full multi-label segmentation (includes all segments), not just the active one.
                    if getattr(self.seg_model, 'labels', None) is not None and self.seg_model.labels.shape == self.mask.shape:
                        export_mask = self.seg_model.labels
            except Exception:
                export_mask = self.mask
            if export_mask is None:
                raise ValueError("No segmentation mask to export.")
            mask_source = np.asarray(export_mask)
            mask = None
            # Copy label_map for thread safety
            label_map = dict(label_map)
            # Per-segment provenance (algorithm type MANUAL/SEMIAUTOMATIC/AUTOMATIC)
            provenance = self._segment_provenance_map()
            segment_sidecar_metadata = self._segment_sidecar_metadata()
        except Exception as e:
            notifications.warning(self, "DICOM SEG export failed", str(e))
            return

        def work(progress=None):
            if progress: progress(5, 100, "Preparing DICOM SEG export...")
            from ..segmentation.io.dicom_seg import export_dicom_seg
            if progress: progress(20, 100, "Building DICOM SEG object...")
            out = export_dicom_seg(
                path,
                mask,
                source_datasets=source_datasets,
                label_map=label_map,
                provenance=provenance,
                geometry=geometry_for_export,
                resampled=resampled,
            )
            label_counts = _label_counts_for_summary(mask)
            if progress: progress(100, 100, "Done")
            return {"path": str(out), "label_counts": label_counts}

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'],
                kind='dicom_seg',
                extra={
                    'label_map': {str(k): v for k, v in (label_map or {}).items()},
                    'segment_provenance': {str(k): v for k, v in (provenance or {}).items()},
                },
                label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            msg = f"DICOM SEG saved:\n{r['path']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"DICOM SEG saved: {r['path']}")
            notifications.information(self, "Export complete", msg)

        def start_io(snapshots):
            nonlocal mask
            mask = snapshots["mask"]
            self._run_io_with_progress(
                "Export DICOM SEG", "Exporting DICOM SEG...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "DICOM SEG export failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"mask": mask_source}, start_io, operation="DICOM SEG export"
        )

    def _export_segmented_slice_pngs(self):
        """Render segmented axial PNGs on a worker from invocation-time snapshots."""
        if self.mask is None or self.volume is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select folder for segmented slice PNGs")
        if not folder:
            return

        labels_ref = None
        try:
            if (self.seg_model is not None
                    and getattr(self.seg_model, 'labels', None) is not None
                    and self.seg_model.labels.shape == self.mask.shape):
                labels_ref = self.seg_model.labels
        except Exception:
            labels_ref = None
        mask_ref = self.mask
        volume_ref = np.asarray(self.volume)
        has_model_labels = labels_ref is not None
        source_ref = labels_ref if has_model_labels else mask_ref
        source_snapshot = None
        mask_snapshot = None
        active_label = self._active_label_value()
        protect_other_labels = True
        try:
            protect_other_labels = bool(self.protect_other_labels_chk.isChecked())
        except Exception:
            pass
        wc = float(getattr(self, '_wc', 40.0))
        ww = float(getattr(self, '_ww', 400.0))
        alpha = 0.45
        try:
            if hasattr(self, 'opacity_slider'):
                alpha = max(0.05, min(0.95, float(self.opacity_slider.value()) / 100.0))
        except Exception:
            alpha = 0.45
        seg_styles = []
        try:
            if self.seg_model is not None and getattr(self.seg_model, 'segments', None):
                for label, seg in sorted(self.seg_model.segments.items()):
                    if not getattr(seg, 'visible', True):
                        continue
                    color_hex = str(getattr(seg, 'color', '#00ff66') or '#00ff66').lstrip('#')
                    if len(color_hex) != 6:
                        color_hex = '00ff66'
                    try:
                        rv = int(color_hex[0:2], 16)
                        gv = int(color_hex[2:4], 16)
                        bv = int(color_hex[4:6], 16)
                    except Exception:
                        rv, gv, bv = 0, 255, 102
                    seg_styles.append((int(label), rv, gv, bv))
        except Exception:
            seg_styles = []
        segment_sidecar_metadata = self._segment_sidecar_metadata()
        folder_str = str(folder)

        def work(progress=None):
            import os
            if progress:
                progress(0, 0, "Compositing segmented slices...")
            labels = source_snapshot
            if has_model_labels and mask_snapshot is not None and mask_snapshot.shape == labels.shape:
                active = mask_snapshot
                try:
                    binary = int(active.min()) >= 0 and int(active.max()) <= 1
                except Exception:
                    binary = False
                if binary:
                    active_mask = active > 0
                    has_other = bool(np.any((labels != 0) & (labels != active_label)))
                    if not protect_other_labels or not has_other:
                        labels[(labels == active_label) & (~active_mask)] = 0
                        labels[active_mask] = active_label
                    else:
                        blocked = active_mask & (labels != 0) & (labels != active_label)
                        safe = active_mask & (~blocked)
                        labels[(labels == active_label) & (~safe)] = 0
                        labels[safe & ((labels == 0) | (labels == active_label))] = active_label
                else:
                    labels[:] = np.clip(active, 0, 65535).astype(labels.dtype)
            if labels.ndim != 3:
                raise ValueError(f"Expected 3D mask, got {labels.shape}")
            if volume_ref.ndim != 3 or volume_ref.shape != labels.shape:
                raise ValueError(
                    f"Volume shape {volume_ref.shape} does not match mask shape {labels.shape}"
                )
            zs = np.flatnonzero(np.any(labels > 0, axis=(1, 2)))
            if len(zs) == 0:
                return {"empty": True, "folder": folder_str, "saved": 0}
            label_counts = _label_counts_for_summary(labels)
            folder_p = Path(folder_str)
            folder_p.mkdir(parents=True, exist_ok=True)
            total = len(zs)
            saved = 0
            for i, z in enumerate(zs.tolist()):
                if progress:
                    progress(i, total, f"Exporting slice {i+1}/{total} (z={int(z)})...")
                base = np.asarray(volume_ref[z, :, :], dtype=np.float32)
                ww_eff = ww if ww > 0 else 1.0
                lo = wc - ww_eff / 2.0
                hi = wc + ww_eff / 2.0
                gray = np.clip((base - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                gray_u8 = (gray * 255.0).astype(np.uint8)
                rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)

                slice_labels = labels[z, :, :]
                if seg_styles:
                    for label, rv, gv, bv in seg_styles:
                        mask_slice = (slice_labels == int(label))
                        if not np.any(mask_slice):
                            continue
                        for channel, value in enumerate((rv, gv, bv)):
                            rgb[..., channel][mask_slice] = (
                                (1.0 - alpha) * rgb[..., channel][mask_slice]
                                + alpha * float(value)
                            )
                else:
                    mask_slice = slice_labels > 0
                    if np.any(mask_slice):
                        for channel, value in enumerate((0, 255, 102)):
                            rgb[..., channel][mask_slice] = (
                                (1.0 - alpha) * rgb[..., channel][mask_slice]
                                + alpha * float(value)
                            )

                rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
                h, w = rgb_u8.shape[:2]
                qimg = QImage(rgb_u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                out_path = folder_p / f"seg_slice_z{int(z):04d}.png"
                temporary = out_path.with_name(out_path.name + ".tmp")
                try:
                    if not qimg.save(str(temporary), "PNG"):
                        raise RuntimeError(f"Failed to save {temporary}")
                    os.replace(temporary, out_path)
                except BaseException:
                    try:
                        temporary.unlink(missing_ok=True)
                    except Exception:
                        pass
                    raise
                saved += 1
            if progress:
                progress(total, total, "Done")
            return {
                "folder": folder_str,
                "saved": saved,
                "label_counts": label_counts,
                "slices": len(zs),
            }

        def _done(result):
            if result.get('empty'):
                notifications.information(self, "No segmented slices", "Mask is empty - nothing to export.")
                return
            sidecar = None
            try:
                sidecar = self._write_export_sidecar(
                    str(Path(result['folder']) / 'segmented_slices_export'),
                    kind='segmented_slice_pngs',
                    extra={
                        'slices_exported': int(result.get('saved', 0)),
                        'folder': str(result.get('folder', '')),
                    },
                    label_counts=result.get('label_counts'),
                    segment_metadata=segment_sidecar_metadata,
                )
            except Exception:
                sidecar = None
            msg = f"Exported {result['saved']} segmented slice PNG(s) to:\n{result['folder']}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Exported {result['saved']} segmented slice PNG(s) to: {result['folder']}")
            notifications.information(self, "Export complete", msg)

        def start_io(snapshots):
            nonlocal source_snapshot, mask_snapshot
            source_snapshot = snapshots["source"]
            mask_snapshot = snapshots["mask"]
            self._run_io_with_progress(
                "Export Segmented Slices",
                "Preparing segmented slice PNGs...",
                work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "Export failed", str(msg)),
                max_value=0,
            )

        self._snapshot_arrays_for_export(
            {"source": source_ref, "mask": mask_ref if has_model_labels else None},
            start_io,
            operation="Segmented slice export",
        )

    def _save_segmentation_session(self):
        if self.seg_model is None or self.mask is None:
            notifications.information(self, "No mask", "Create a mask first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Segmentation Session", "segmentation_session.seg.npz", "MedView Seg Session (*.seg.npz *.npz)")
        if not path:
            return
        self._sync_mask_to_model()
        self._invalidate_segment_report()
        labels_source = np.asarray(self.seg_model.labels)
        labels = None
        segments = []
        try:
            for _label, seg in sorted(self.seg_model.segments.items()):
                segments.append({
                    "label": int(seg.label),
                    "name": str(seg.name),
                    "color": str(seg.color),
                    "opacity": float(getattr(seg, 'opacity', 0.35)),
                    "visible": bool(getattr(seg, 'visible', True)),
                    "locked": bool(getattr(seg, 'locked', False)),
                    "category": str(getattr(seg, 'category', 'General')),
                    "note": str(getattr(seg, 'note', '')),
                    "algorithm_type": str(getattr(seg, 'algorithm_type', 'MANUAL') or 'MANUAL'),
                    "provenance": dict(getattr(seg, 'provenance', {}) or {}),
                })
        except Exception:
            segments = []
        segment_sidecar_metadata = self._segment_sidecar_metadata()
        payload = {
            "format": "medview_seg_session_v1",
            "active_label": int(getattr(self.seg_model, 'active_label', 1)),
            "segments": segments,
            "geometry": self._geometry_manifest_dict(),
        }

        def work(progress=None):
            if progress: progress(10, 100, "Saving segmentation session...")
            # Store metadata as plain unicode arrays (no pickle required).
            np.savez_compressed(
                path,
                labels=labels.astype(np.uint16),
                meta_json=np.array(json.dumps(payload, ensure_ascii=False)),
                format=np.array("medview_seg_session_v1"),
            )
            label_counts = _label_counts_for_summary(labels)
            if progress: progress(100, 100, "Done")
            return {
                "path": path,
                "label_counts": label_counts,
                "labels_present": [label for label, _count in label_counts],
            }

        def _done(r):
            sidecar = self._write_export_sidecar(
                r['path'], kind='segmentation_session',
                label_counts=r.get('label_counts'),
                segment_metadata=segment_sidecar_metadata,
            )
            labels_list = r.get('labels_present', [])
            msg = f"Segmentation session saved:\n{r['path']}\n\nLabels present: {labels_list}"
            if sidecar:
                msg += f"\n\nSummary JSON: {sidecar}"
            self.status.setText(f"Session saved: {r['path']}")
            notifications.information(self, "Session saved", msg)

        def start_io(snapshots):
            nonlocal labels
            labels = snapshots["labels"]
            self._run_io_with_progress(
                "Save Segmentation Session", "Saving segmentation session...", work,
                on_done=_done,
                on_error=lambda msg: notifications.warning(self, "Save failed", str(msg)),
                max_value=100,
            )

        self._snapshot_arrays_for_export(
            {"labels": labels_source},
            start_io,
            operation="Segmentation session save",
        )

    def _load_segmentation_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Segmentation Session", "",
            "MedView Seg Session (*.seg.npz *.npz);;All Files (*)",
        )
        if not path:
            return

        def work(progress=None):
            if progress:
                progress(10, 100, "Loading segmentation session...")
            try:
                data = np.load(str(path), allow_pickle=False)
            except ValueError as exc:
                raise ValueError(
                    "This segmentation session file uses legacy pickle/object arrays and cannot be loaded safely. "
                    "Open it with the previous MedView version and re-save it (new sessions are pickle-free)."
                ) from exc
            try:
                labels = None
                if "labels" in data:
                    labels = np.asarray(data["labels"])
                elif "mask" in data:
                    labels = np.asarray(data["mask"])
                meta = {}
                if "meta_json" in data:
                    raw = data["meta_json"]
                    try:
                        if getattr(raw, "shape", None) == ():
                            raw_value = raw.item()
                        elif hasattr(raw, "__len__") and len(raw) > 0:
                            raw_value = raw[0]
                        else:
                            raw_value = raw
                        if isinstance(raw_value, bytes):
                            raw_value = raw_value.decode("utf-8", errors="replace")
                        meta = json.loads(str(raw_value))
                    except Exception:
                        meta = {}
                return {"labels": labels, "meta": meta, "path": str(path)}
            finally:
                try:
                    data.close()
                except Exception:
                    pass

        def done(result):
            try:
                labels = result.get("labels")
                if labels is None:
                    raise ValueError("No 'labels' array found in session file.")
                labels = np.asarray(labels)
                if labels.ndim != 3:
                    raise ValueError(f"Expected 3D labels, got shape {labels.shape}")
                volume_ref = self.volume
                if volume_ref is not None and labels.shape != volume_ref.shape:
                    raise ValueError(
                        f"Session mask shape {labels.shape} does not match volume shape {volume_ref.shape}"
                    )
                mask_ref = self.mask
                model_ref = self.seg_model
                model_labels_ref = model_ref.labels if model_ref is not None else None
                revision = self._segmentation_revision
                existing = (
                    self._count_nonzero_background(mask_ref, operation="Count current mask")
                    if mask_ref is not None else 0
                )
                if existing is None:
                    return
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed while preparing session import; please retry.")
                    return
                message = "Load segmentation session and replace current mask?"
                if existing > 0:
                    message = f"Current mask has {existing} labeled voxels. Replace it with the session?"
                confirmed = notifications.question(
                    self, "Load session", message,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if confirmed != QMessageBox.StandardButton.Yes:
                    return
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed during confirmation; session was not loaded.")
                    return
                history_snapshot = self._capture_edit_history(full=True)
                if history_snapshot is None or history_snapshot.get("_revision") != revision:
                    self.status.setText("Segmentation changed while preparing undo; session was not loaded.")
                    return

                meta = result.get("meta") or {}
                if not isinstance(meta, dict):
                    meta = {}
                segment_defs = meta.get("segments")
                declared_labels = set()
                if isinstance(segment_defs, list):
                    for definition in segment_defs:
                        try:
                            label_id = int(definition.get("label", 0))
                        except Exception:
                            continue
                        if label_id > 0:
                            declared_labels.add(label_id)
                existing_segment_labels = set(model_ref.segments) if model_ref is not None else set()
                model_dtype = model_labels_ref.dtype if model_labels_ref is not None else np.dtype(np.uint16)
                target_shape = tuple(labels.shape)

                def prepare(progress=None):
                    source = np.asarray(labels)
                    converted = np.empty(target_shape, dtype=np.uint16)
                    elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
                    total = max(1, (int(source.size) + elements - 1) // elements)
                    present = set()
                    for index, start in enumerate(range(0, int(source.size), elements), start=1):
                        stop = min(int(source.size), start + elements)
                        source_block = source.flat[start:stop]
                        if source.dtype.kind in "biu":
                            block = np.clip(source_block, 0, 65535).astype(np.uint16)
                        else:
                            rounded = np.rint(source_block.astype(np.float64, copy=False))
                            rounded = np.nan_to_num(
                                rounded, nan=0.0, posinf=65535.0, neginf=0.0
                            )
                            block = np.clip(rounded, 0.0, 65535.0).astype(np.uint16)
                        converted.flat[start:stop] = block
                        present.update(int(value) for value in np.unique(block) if int(value) != 0)
                        if progress:
                            progress(index, total, f"Preparing session labels ({index}/{total})...")
                    if model_ref is not None:
                        model_labels = converted.astype(model_dtype, copy=False)
                        active_default = min(present) if present else 1
                        try:
                            active = int(meta.get("active_label", active_default))
                        except Exception:
                            active = active_default
                        segment_labels = (
                            declared_labels if segment_defs and declared_labels
                            else existing_segment_labels
                        )
                        segment_labels = set(segment_labels) | present
                        if active not in segment_labels and present:
                            active = min(present)
                        if active not in segment_labels and segment_labels:
                            active = min(segment_labels)
                        active_mask = _label_mask_background(
                            model_labels, active, progress, description="restored active segment"
                        )
                        return {
                            "labels": model_labels, "mask": active_mask,
                            "present": tuple(sorted(present)), "active": int(active),
                        }
                    return {
                        "labels": None,
                        "mask": (converted > 0).astype(np.uint8),
                        "present": tuple(sorted(present)), "active": 1,
                    }

                prepared = self._run_array_task_sync(
                    "Prepare Segmentation Session",
                    "Converting labels off the UI thread...",
                    prepare,
                    cancellable=True,
                )
                if prepared is None:
                    self.status.setText("Session import cancelled.")
                    return
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed during session import; no data was installed.")
                    return

                unique_nonzero = list(prepared["present"])
                if model_ref is not None:
                    model_ref.set_labels(prepared["labels"], copy_data=False)
                    if isinstance(segment_defs, list) and segment_defs:
                        try:
                            from ..segmentation_model import SegmentDef
                            restored_segments = {}
                            for definition in segment_defs:
                                try:
                                    label_id = int(definition.get("label", 0))
                                except Exception:
                                    continue
                                if label_id <= 0:
                                    continue
                                restored_segments[label_id] = SegmentDef(
                                    label=label_id,
                                    name=str(definition.get("name") or f"Segment {label_id}"),
                                    color=str(definition.get("color") or "#3DDC97"),
                                    opacity=float(definition.get("opacity", 0.35)),
                                    visible=bool(definition.get("visible", True)),
                                    locked=bool(definition.get("locked", False)),
                                    category=str(definition.get("category", "General")),
                                    note=str(definition.get("note", "")),
                                    algorithm_type=str(definition.get("algorithm_type") or "MANUAL"),
                                    provenance=dict(definition.get("provenance") or {}),
                                )
                            if restored_segments:
                                model_ref.segments = restored_segments
                        except Exception:
                            pass
                    from ..segmentation_model import SegmentDef
                    palette = [
                        "#00ff66", "#ff4444", "#44aaff", "#ffcc00", "#ff66ff", "#00ffff",
                        "#ffaa44", "#88ff00", "#ff8844", "#99ddff", "#cc88ff", "#66ffcc",
                    ]
                    for label_id in unique_nonzero:
                        if label_id not in model_ref.segments:
                            model_ref.segments[label_id] = SegmentDef(
                                label=label_id, name=f"Segment {label_id}",
                                color=palette[(label_id - 1) % len(palette)],
                            )
                    model_ref.active_label = int(prepared["active"])
                    if model_ref.segments and model_ref.active_label not in model_ref.segments:
                        model_ref.active_label = sorted(model_ref.segments)[0]
                    self.mask = prepared["mask"]
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                    except Exception:
                        pass
                else:
                    self.mask = prepared["mask"]

                self._refresh_all()
                self._update_stats()
                self.maskChanged.emit(self.mask)
                self._record_history_snapshot(history_snapshot)
                self.status.setText(f"Session loaded: {path} (labels={unique_nonzero})")

                warn_lines = []
                try:
                    saved_geom = meta.get("geometry") if isinstance(meta, dict) else None
                    current_geom = self._geometry_manifest_dict() or {}
                    if isinstance(saved_geom, dict) and current_geom:
                        def _vclose(a, b, tol=1e-2):
                            try:
                                return len(a) == len(b) and all(
                                    abs(float(x) - float(y)) <= tol
                                    for x, y in zip(a, b, strict=True)
                                )
                            except Exception:
                                return False
                        for key, tol, label in [
                            ("spacing_zyx_mm", 1e-2, "Spacing (zyx mm)"),
                            ("origin_xyz_mm", 1.0, "Origin (xyz mm)"),
                            ("direction_cosines", 1e-3, "Direction cosines"),
                        ]:
                            saved_value = saved_geom.get(key)
                            current_value = current_geom.get(key)
                            if saved_value and current_value and not _vclose(saved_value, current_value, tol):
                                warn_lines.append(
                                    f"{label} differs from current volume "
                                    f"(session {saved_value} vs volume {current_value})."
                                )
                        saved_uid = str(saved_geom.get("series_instance_uid") or "")
                        current_uid = str(current_geom.get("series_instance_uid") or "")
                        if saved_uid and current_uid and saved_uid != current_uid:
                            warn_lines.append(
                                "SeriesInstanceUID differs from current volume. Session may belong to a different series."
                            )
                    elif saved_geom is None:
                        warn_lines.append("Session has no geometry metadata; alignment could not be verified.")
                except Exception:
                    pass
                message = f"Segmentation session loaded:\n{path}\n\nLabels: {unique_nonzero}"
                if warn_lines:
                    message += "\n\nGeometry/orientation warnings:\n" + "\n".join(
                        f"- {line}" for line in warn_lines
                    )
                notifications.information(self, "Session loaded", message)
            except Exception as exc:
                notifications.warning(self, "Load failed", str(exc))

        self._run_io_with_progress(
            "Load Segmentation Session", "Loading segmentation session...", work,
            on_done=done,
            on_error=lambda message: notifications.warning(self, "Load failed", str(message)),
            max_value=100,
        )

    def _import_mask_file(self):
        logging.getLogger("medview.segmentation").info("Mask import requested")
        path, _ = QFileDialog.getOpenFileName(self, "Import Mask", "", "Mask files (*.nii.gz *.nii *.nrrd *.npz *.npy *.dcm *.seg.dcm);;NIfTI (*.nii.gz *.nii);;NRRD (*.nrrd);;NumPy (*.npy *.npz);;DICOM SEG (*.dcm);;All Files (*)")
        if not path:
            return
        p = Path(path)
        name = p.name.lower()

        def work(progress=None):
            if progress: progress(10, 100, f"Reading mask file: {p.name}...")
            mask = None
            meta = {}
            if name.endswith('.nii') or name.endswith('.nii.gz'):
                from ..segmentation.io.nifti_io import import_labelmap_nifti
                if progress: progress(30, 100, "Loading NIfTI mask...")
                mask, meta = import_labelmap_nifti(p)
            elif name.endswith('.nrrd'):
                from ..segmentation.io.nrrd_io import load_nrrd
                if progress: progress(30, 100, "Loading NRRD mask...")
                mask, meta = load_nrrd(p)
            elif name.endswith('.npy'):
                if progress: progress(30, 100, "Loading NumPy mask...")
                mask = np.load(str(p))
            elif name.endswith('.npz'):
                if progress: progress(30, 100, "Loading NPZ mask...")
                try:
                    data = np.load(str(p), allow_pickle=False)
                except ValueError as e:
                    # NPZ may contain object arrays (pickle). Do not unpickle untrusted files.
                    raise ValueError(
                        "This NPZ file requires pickle/object-array loading, which is blocked for safety. "
                        "Re-export as a numeric .npy/.nii/.nrrd mask, or use a trusted MedView session (.seg.npz) loader."
                    ) from e
                try:
                    for key in ('labels', 'mask', 'volume', 'segmentation'):
                        if key in data:
                            mask = data[key]
                            break
                    if mask is None and getattr(data, 'files', None):
                        mask = data[data.files[0]]
                finally:
                    try:
                        data.close()
                    except Exception:
                        pass
            elif name.endswith('.dcm'):
                if progress: progress(30, 100, "Loading DICOM SEG...")
                from ..segmentation.io.dicom_seg import (
                    import_dicom_seg,
                    map_dicom_seg_to_volume,
                )
                res = import_dicom_seg(p)
                arr = np.asarray(res.get('pixel_array'))
                meta = res.get('meta', {}) if isinstance(res, dict) else {}
                mapping_report = None
                # Try to map to current volume geometry when available.
                try:
                    vol_shape = tuple(int(x) for x in (self.volume.shape if self.volume is not None else ()))
                    resampled_volume = bool(getattr(self._prepared_volume, "resampled", False))
                    vol_images = list(
                        (getattr(self, "_source_images", None) if resampled_volume else
                         getattr(self, "_volume_images", None)) or []
                    )
                    if len(vol_shape) == 3 and vol_images:
                        if progress: progress(55, 100, "Mapping DICOM SEG frames to patient-space volume...")
                        mapped = map_dicom_seg_to_volume(
                            res,
                            vol_images,
                            vol_shape,
                            volume_geometry=self.geometry,
                            allow_source_index_mapping=not resampled_volume,
                        )  # type: ignore[arg-type]
                        mapping_report = mapped.get('report')
                        mapped_labels = mapped.get('labels')
                        # Only use mapped labels when mapping actually succeeded (prevents silent empty-mask import).
                        if mapped_labels is not None and isinstance(mapping_report, dict) and bool(mapping_report.get('mapped')):
                            arr = np.asarray(mapped_labels)
                        else:
                            # fall back to raw handling below; mapping_report (if any) is still shown to the user
                            pass
                    elif len(vol_shape) == 3 and (not vol_images):
                        # No source image list; try direct shape mapping
                        if progress: progress(55, 100, "Mapping DICOM SEG (no source image list; using shape heuristics)...")
                        mapped = map_dicom_seg_to_volume(
                            res, [], vol_shape, volume_geometry=self.geometry
                        )  # type: ignore[arg-type]
                        mapping_report = mapped.get('report')
                        mapped_labels = mapped.get('labels')
                        if mapped_labels is not None and isinstance(mapping_report, dict) and bool(mapping_report.get('mapped')):
                            arr = np.asarray(mapped_labels)
                except Exception as _map_e:
                    mapping_report = {"mapped": False, "mapping_mode": "error", "warnings": [f"Mapping error: {_map_e}"], "frames_total": 0, "frames_mapped": 0, "frames_unmapped": 0, "segments": []}

                # Fallback raw-shape handling if mapping didn't produce a 3D volume.
                if arr.ndim == 4:
                    # (frames, rows, cols, segments) -> collapse to labelmap
                    if arr.shape[-1] <= 32:
                        # assume last axis is segments
                        lbl = np.zeros(arr.shape[:3], dtype=np.uint16)
                        for si in range(arr.shape[-1]):
                            lbl[arr[..., si] > 0] = si + 1
                        arr = lbl
                    elif arr.shape[0] <= 32:
                        lbl = np.zeros(arr.shape[1:], dtype=np.uint16)
                        for si in range(arr.shape[0]):
                            lbl[arr[si] > 0] = si + 1
                        arr = lbl
                if arr.ndim == 2:
                    arr = arr[np.newaxis, ...]
                mask = arr
                # attach mapping report to meta for the done() handler
                if mapping_report is not None:
                    meta = dict(meta)
                    meta['mapping_report'] = mapping_report
            else:
                raise ValueError("Unsupported mask format")
            if mask is None:
                raise ValueError("No mask data found in file.")
            mask = np.asarray(mask)
            if progress: progress(80, 100, "Validating mask...")
            if mask.ndim != 3:
                raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
            # Return as compact uint16/uint8-compatible array copy
            return {"mask": np.asarray(mask), "meta": meta, "path": str(p)}

        def done(result):
            try:
                mask = np.asarray(result.get("mask"))
                if mask.ndim != 3:
                    raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
                volume_ref = self.volume
                if volume_ref is not None and mask.shape != volume_ref.shape:
                    raise ValueError(
                        f"Mask shape {mask.shape} does not match volume shape {volume_ref.shape}"
                    )
                mask_ref = self.mask
                model_ref = self.seg_model
                model_labels_ref = model_ref.labels if model_ref is not None else None
                revision = self._segmentation_revision
                existing = (
                    self._count_nonzero_background(mask_ref, operation="Count current mask")
                    if mask_ref is not None else 0
                )
                if existing is None:
                    return
                meta = result.get("meta", {}) if isinstance(result, dict) else {}
                geometry_warnings = []
                try:
                    geometry_warnings = self._mask_import_geometry_warnings(
                        meta, mask_shape=tuple(mask.shape),
                        source_name=str(result.get("path") or ""),
                    )
                except Exception:
                    geometry_warnings = []
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed while preparing mask import; please retry.")
                    return

                message = "Import mask and replace current mask?"
                if existing > 0:
                    message = f"Current mask has {existing} labeled voxels. Replace it with imported mask?"
                if geometry_warnings:
                    warning_preview = "\n".join(f"- {line}" for line in geometry_warnings[:8])
                    if len(geometry_warnings) > 8:
                        warning_preview += f"\n- ... ({len(geometry_warnings) - 8} more)"
                    message += "\n\nGeometry/orientation warnings:\n" + warning_preview
                confirmed = notifications.question(
                    self, "Import mask", message,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if confirmed != QMessageBox.StandardButton.Yes:
                    return
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed during confirmation; mask was not imported.")
                    return
                history_snapshot = self._capture_edit_history(full=True)
                if history_snapshot is None or history_snapshot.get("_revision") != revision:
                    self.status.setText("Segmentation changed while preparing undo; mask was not imported.")
                    return
                target_shape = tuple(mask.shape)
                target_dtype = model_labels_ref.dtype if model_labels_ref is not None else np.dtype(np.uint16)
                active_before = int(getattr(model_ref, "active_label", 1)) if model_ref is not None else 1

                def prepare_import(progress=None):
                    source = np.asarray(mask)
                    labels_full = np.empty(target_shape, dtype=np.uint16)
                    elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
                    total = max(1, (int(source.size) + elements - 1) // elements)
                    present = set()
                    for index, offset in enumerate(range(0, int(source.size), elements), start=1):
                        stop = min(int(source.size), offset + elements)
                        source_block = source.flat[offset:stop]
                        if source.dtype == np.bool_:
                            values = source_block.astype(np.uint16)
                        elif source.dtype.kind in "iu":
                            values = np.clip(source_block, 0, 65535).astype(np.uint16)
                        else:
                            rounded = np.rint(source_block.astype(np.float64, copy=False))
                            rounded = np.nan_to_num(
                                rounded, nan=0.0, posinf=65535.0, neginf=0.0
                            )
                            values = np.clip(rounded, 0.0, 65535.0).astype(np.uint16)
                        labels_full.flat[offset:stop] = values
                        present.update(int(value) for value in np.unique(values) if int(value) != 0)
                        if progress:
                            progress(index, total, f"Preparing imported labels ({index}/{total})...")
                    present = tuple(sorted(present))
                    if model_ref is not None:
                        model_labels = labels_full.astype(target_dtype, copy=False)
                        if len(present) > 1:
                            active = int(present[0])
                        elif len(present) == 1 and int(present[0]) != 1:
                            active = int(present[0])
                        else:
                            active = active_before
                        display_mask = _label_mask_background(
                            model_labels, active, progress, description="imported active segment"
                        )
                        report_labels = model_labels
                    else:
                        model_labels = None
                        active = 1
                        display_mask = (labels_full > 0).astype(np.uint8)
                        report_labels = display_mask
                    summary = _summarize_label_volume_background(report_labels, progress)
                    return {
                        "model_labels": model_labels,
                        "display_mask": display_mask,
                        "active": active,
                        "present": present,
                        "summary": summary,
                    }

                prepared = self._run_array_task_sync(
                    "Prepare Mask Import", "Converting imported mask off the UI thread...",
                    prepare_import, cancellable=True,
                )
                if prepared is None:
                    self.status.setText("Mask import cancelled.")
                    return
                if (revision != self._segmentation_revision or self.mask is not mask_ref
                        or self.seg_model is not model_ref
                        or (model_ref is not None and model_ref.labels is not model_labels_ref)
                        or self.volume is not volume_ref):
                    self.status.setText("Segmentation changed during mask import; no data was installed.")
                    return

                unique_nonzero = list(prepared["present"])
                if model_ref is not None:
                    model_ref.set_labels(prepared["model_labels"], copy_data=False)
                    from ..segmentation_model import SegmentDef
                    palette = [
                        "#00ff66", "#ff4444", "#44aaff", "#ffcc00", "#ff66ff", "#00ffff",
                        "#ffaa44", "#88ff00", "#ff8844", "#99ddff", "#cc88ff", "#66ffcc",
                    ]
                    for value in unique_nonzero:
                        if value not in model_ref.segments:
                            model_ref.segments[value] = SegmentDef(
                                label=value, name=f"Segment {value}",
                                color=palette[(value - 1) % len(palette)],
                            )
                    model_ref.active_label = int(prepared["active"])
                    self.mask = prepared["display_mask"]
                    try:
                        self._sync_segment_combo()
                        self._sync_segment_style_fields()
                    except Exception:
                        pass
                else:
                    self.mask = prepared["display_mask"]

                self._refresh_all()
                self._update_stats()
                self.maskChanged.emit(self.mask)
                self._apply_imported_seg_metadata(meta)
                self._record_history_snapshot(history_snapshot)
                summary = prepared["summary"]
                nvox = int(summary["count"])
                labels_report = list(summary["labels"])
                self.status.setText(f"Imported mask: {path} ({nvox} voxels, labels={labels_report})")

                report_lines = [
                    f"Imported mask: {path}",
                    f"Voxels: {nvox}",
                    f"Labels: {labels_report}",
                    f"Shape: {tuple(mask.shape)}",
                ]
                mapping_report = meta.get("mapping_report") if isinstance(meta, dict) else None
                if isinstance(mapping_report, dict):
                    report_lines += [
                        "", "DICOM SEG mapping report:",
                        f"  mapped: {mapping_report.get('mapped')}",
                        f"  mapping_mode: {mapping_report.get('mapping_mode')}",
                        f"  frames_total: {mapping_report.get('frames_total')}",
                        f"  frames_mapped: {mapping_report.get('frames_mapped')}",
                        f"  frames_unmapped: {mapping_report.get('frames_unmapped')}",
                        f"  sop_matches: {mapping_report.get('sop_matches')}",
                        f"  position_matches: {mapping_report.get('position_matches')}",
                    ]
                    segment_items = mapping_report.get("segments") or []
                    if segment_items:
                        report_lines.append("  segments:")
                        for item in segment_items[:30]:
                            if isinstance(item, dict):
                                report_lines.append(
                                    f"    - [{item.get('segment_number')}] {item.get('segment_label')}"
                                )
                    unmapped = mapping_report.get("unmapped_frame_indices") or []
                    if unmapped:
                        report_lines.append(f"  unmapped_frame_indices(sample): {list(unmapped)[:20]}")
                    for warning in (mapping_report.get("warnings") or []):
                        report_lines.append(f"  warning: {warning}")
                if geometry_warnings:
                    report_lines += ["", "Geometry/orientation warnings:"]
                    report_lines.extend(f"  - {warning}" for warning in geometry_warnings)

                box = QMessageBox(self)
                box.setWindowTitle("Import complete")
                box.setIcon(QMessageBox.Icon.Information)
                box.setText(
                    f"Imported mask:\n{path}\n\nVoxels: {nvox}\nLabels: {labels_report}"
                )
                if geometry_warnings or isinstance(mapping_report, dict):
                    box.setInformativeText(
                        "Geometry/orientation warnings were detected. See details."
                        if geometry_warnings else "DICOM SEG mapping report available in details."
                    )
                    box.setDetailedText("\n".join(report_lines))
                notifications.attach_copy_button(box)
                box.exec()
            except Exception as exc:
                notifications.warning(self, "Import failed", str(exc))

        self._run_io_with_progress(
            "Import Mask", f"Importing mask: {p.name}...", work,
            on_done=done,
            on_error=lambda msg: notifications.warning(self, "Import failed", str(msg)),
            max_value=100,
        )

    def _geometry_manifest_dict(self) -> dict:
        # Reuse AI export manifest shape for consistency.
        try:
            from ..ai.volume_export import build_geometry_manifest
            vol = self.volume if self.volume is not None else np.zeros((1,1,1), dtype=np.uint8)
            source_images = list(getattr(self, "_source_images", None) or self.images or [])
            return build_geometry_manifest(source_images, vol, getattr(self, 'geometry', None))
        except Exception:
            return {}

    def _segment_sidecar_metadata(self) -> dict[int, dict]:
        """Return small immutable segment descriptors for async export callbacks."""
        result = {}
        try:
            for label, segment in (getattr(self.seg_model, "segments", {}) or {}).items():
                result[int(label)] = {
                    "name": str(getattr(segment, "name", f"Segment {label}")),
                    "color": getattr(segment, "color", None),
                    "visible": bool(getattr(segment, "visible", True)),
                    "locked": bool(getattr(segment, "locked", False)),
                }
        except Exception:
            return {}
        return result

    def _write_export_sidecar(
        self,
        export_path: str,
        *,
        kind: str,
        extra: dict | None = None,
        label_counts: list[tuple[int, int]] | None = None,
        segment_metadata: dict[int, dict] | None = None,
    ) -> str | None:
        try:
            from datetime import datetime
            p = Path(export_path)
            if label_counts is None:
                # The sidecar is written from a GUI-thread completion callback;
                # never fall back to scanning a full-volume label array here.
                logging.getLogger("medview.segmentation").warning(
                    "Skipping export sidecar for %s because worker label counts were not supplied",
                    p,
                )
                return None
            per_label = []
            total = 0
            for vi, ci in label_counts:
                vi, ci = int(vi), int(ci)
                if vi == 0:
                    continue
                total += ci
                if segment_metadata is not None:
                    segment = segment_metadata.get(vi)
                    segment = segment if isinstance(segment, dict) else {}
                    name = segment.get("name", f"Segment {vi}")
                    color = segment.get("color")
                    visible = bool(segment.get("visible", True))
                    locked = bool(segment.get("locked", False))
                else:
                    segment = (
                        self.seg_model.segments.get(vi)
                        if self.seg_model is not None and hasattr(self.seg_model, "segments")
                        else None
                    )
                    name = getattr(segment, "name", f"Segment {vi}") if segment is not None else f"Segment {vi}"
                    color = getattr(segment, "color", None) if segment is not None else None
                    visible = bool(getattr(segment, "visible", True)) if segment is not None else True
                    locked = bool(getattr(segment, "locked", False)) if segment is not None else False
                entry = {
                    "label": vi,
                    "name": name,
                    "color": color,
                    "visible": visible,
                    "locked": locked,
                    "voxel_count": ci,
                }
                per_label.append(entry)
            geom = {}
            try:
                geom = self._geometry_manifest_dict() or {}
            except Exception:
                geom = {}
            summary = {
                "medview_export_summary": {"version": 1, "kind": str(kind), "exported_at": datetime.now().isoformat(timespec='seconds')},
                "export_path": str(p),
                "source": {
                    "study_uid": str(getattr(self.images[0], 'study_instance_uid', '') if self.images else ''),
                    "series_uid": str(getattr(self.images[0], 'series_instance_uid', '') if self.images else ''),
                    "modality": str(getattr(self.images[0], 'modality', '') if self.images else ''),
                    "num_source_images": len(self.images or []),
                },
                "volume_shape_zyx": [int(x) for x in np.asarray(self.volume).shape] if self.volume is not None else None,
                "geometry": geom,
                "labels_total_voxels": int(total),
                "labels": per_label,
            }
            if extra:
                summary.update(extra)
            sidecar = Path(str(p) + '.summary.json')
            sidecar.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
            return str(sidecar)
        except Exception:
            return None

    def _mask_import_geometry_warnings(self, meta: dict | None, mask_shape=None, source_name: str = "") -> list[str]:
        warnings: list[str] = []
        meta = dict(meta or {})
        # Shape is checked separately as a hard error; we warn about orientation/spacing.
        if self.volume is None:
            warnings.append("No reference volume is loaded; cannot verify imported mask geometry/orientation.")
            return warnings

        # DICOM SEG mapping report warnings are surfaced separately, but include summary here too.
        mapping_report = meta.get('mapping_report') if isinstance(meta.get('mapping_report'), dict) else None
        if mapping_report is not None:
            if not mapping_report.get('mapped', False):
                warnings.append("DICOM SEG frame mapping did not confidently map frames to the current volume. Verify alignment before use.")
            for w in (mapping_report.get('warnings') or []):
                sw = str(w).strip()
                if sw:
                    warnings.append(f"DICOM SEG: {sw}")
            mode = str(mapping_report.get('mapping_mode') or 'none')
            if mode and mode != 'none':
                warnings.append(f"DICOM SEG mapping mode: {mode} (mapped {mapping_report.get('frames_mapped', 0)}/{mapping_report.get('frames_total', 0)} frames).")
            return warnings

        fmt = str(meta.get('format') or '').lower()
        # For NIfTI/NRRD, compare spacing/direction/origin when present.
        ref_geom = {}
        try:
            ref_geom = self._geometry_manifest_dict() or {}
        except Exception:
            ref_geom = {}

        def _vec_close(a, b, tol=1e-3):
            try:
                if a is None or b is None or len(a) != len(b):
                    return False
                return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True))
            except Exception:
                return False

        # Spacing
        imp_sp_zyx = meta.get('spacing_zyx_mm') or meta.get('spacing_zyx')
        ref_sp_zyx = ref_geom.get('spacing_zyx_mm') or ref_geom.get('spacing_zyx')
        if imp_sp_zyx and ref_sp_zyx:
            try:
                if not _vec_close(imp_sp_zyx, ref_sp_zyx, tol=1e-2):
                    warnings.append(f"Spacing differs (mask zyx mm {imp_sp_zyx} vs volume {ref_sp_zyx}). Mask was not resampled.")
            except Exception:
                pass
        elif fmt in ('nifti', 'nrrd'):
            warnings.append("Imported mask spacing metadata was unavailable; spacing/orientation could not be fully verified.")

        # Direction/orientation
        imp_dir = meta.get('direction')
        ref_dir = ref_geom.get('direction_cosines')
        if imp_dir and ref_dir:
            try:
                # imp_dir (SimpleITK GetDirection) is an ITK row-major matrix
                # whose columns are the image-axis directions; the manifest's
                # direction_cosines lists the three axis directions as rows
                # ([row_dir, col_dir, slice_dir]). Convert the ITK matrix to
                # the manifest layout (transpose) before comparing, otherwise
                # oblique/coronal/sagittal volumes always "differ".
                if len(imp_dir) == 9 and len(ref_dir) == 9:
                    itk = [float(x) for x in imp_dir]
                    imp_rows = [itk[0], itk[3], itk[6], itk[1], itk[4], itk[7], itk[2], itk[5], itk[8]]
                else:
                    imp_rows = imp_dir
                if not _vec_close(imp_rows, ref_dir, tol=1e-3):
                    warnings.append("Orientation/direction cosines differ from the loaded volume. Mask was not resampled/reoriented.")
            except Exception:
                pass
        elif fmt in ('nifti', 'nrrd'):
            # If NIfTI loaded via nibabel only, direction may be missing but affine exists.
            if meta.get('affine') is not None:
                warnings.append("NIfTI affine was found but not validated against the loaded DICOM orientation. Verify alignment before use.")
            else:
                warnings.append("Orientation metadata was unavailable; mask is assumed to match the loaded volume voxel order.")

        # Origin
        imp_org = meta.get('origin_xyz_mm') or meta.get('origin_xyz')
        ref_org = ref_geom.get('origin_xyz_mm')
        if imp_org and ref_org:
            try:
                if not _vec_close(imp_org, ref_org, tol=1.0):
                    warnings.append(f"Origin differs (mask {imp_org} vs volume {ref_org}). This may indicate a different volume/space.")
            except Exception:
                pass

        # Generic note for formats without strong geometry
        if fmt in ('numpy', '') and not imp_sp_zyx and not imp_dir:
            warnings.append("Imported mask has no geometry metadata (NumPy/raw). It is assumed to match the loaded volume voxel order (z,y,x).")

        # If nothing specific but still an external mask, give a soft note.
        if not warnings and fmt in ('nifti', 'nrrd'):
            warnings.append("Geometry metadata appears consistent, but mask was imported by voxel order (no resampling). Verify alignment.")
        return warnings

    def _smooth_mask(self):
        if self.mask is None or not _SKIMAGE_OK:
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        try:
            from scipy import ndimage as _ndi
        except Exception as exc:
            self.status.setText(f"Smooth failed: {exc}")
            return

        def transform(arrays, progress=None):
            if progress:
                progress(0, 0, "Smoothing segmentation mask...")
            smoothed = _ndi.gaussian_filter(arrays["mask"].astype(np.float32), sigma=1.0)
            result = (smoothed > 0.5).astype(np.uint8)
            if progress:
                progress(1, 1, "Smoothed mask ready.")
            return result

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool("Smooth mask", family="AdaptiveFiltering")
            self.status.setText("Mask smoothed.")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            {"mask": self.mask}, transform, apply_result,
            operation="Smooth mask", history_snapshot=history_snapshot,
        )

    def _propagate_slices_n(self):
        """Preview and propagate the active slice using worker-side array work."""
        if self.volume is None:
            notifications.information(self, "No volume", "Load a volume first.")
            return
        if self.mask is None:
            notifications.information(self, "No mask", "No mask to propagate.")
            return
        n = int(self.propagate_n_spin.value()) if hasattr(self, "propagate_n_spin") else 1
        z = int(self.axial.slider.value()) if hasattr(self, "axial") else 0
        model_ref = self.seg_model
        volume_ref = self.volume
        mask_ref = self.mask
        zdim = int(volume_ref.shape[0])
        if z < 0 or z >= zdim:
            return
        active_label = 1
        if model_ref is not None:
            try:
                active_label = int(getattr(model_ref, "active_label", 1) or 1)
            except Exception:
                active_label = 1
        source_labels = None
        try:
            if (model_ref is not None and model_ref.labels is not None
                    and model_ref.labels.shape == volume_ref.shape):
                source_labels = np.asarray(model_ref.labels)
        except Exception:
            source_labels = None
        labels_ref = source_labels
        source_mask = mask_ref
        revision = self._segmentation_revision
        targets = [i for i in range(max(0, z - n), min(zdim, z + n + 1)) if i != z]
        if not targets:
            notifications.information(self, "No target slices", "No slices in range to propagate to.")
            return
        protect = bool(
            getattr(self, "protect_other_labels_chk", None) is not None
            and self.protect_other_labels_chk.isChecked()
        )

        def source_slice(index):
            if source_labels is not None:
                return source_labels[index]
            return source_mask[index]

        def preview_work(progress=None):
            if source_labels is not None:
                src2d = np.asarray(source_slice(z) == active_label, dtype=bool).copy()
            else:
                src2d = np.asarray(source_slice(z) > 0, dtype=bool).copy()
            src_count = int(np.count_nonzero(src2d))
            if src_count <= 0:
                return {"src2d": src2d, "src_count": 0, "will_fill": 0,
                        "will_overwrite_other": 0, "will_keep": 0,
                        "already_same": 0, "per_slice": []}
            will_fill = will_overwrite_other = will_keep = already_same = 0
            per_slice = []
            for index, zi in enumerate(targets, start=1):
                tgt_raw = source_slice(zi)
                if source_labels is None:
                    tgt_active = np.asarray(tgt_raw) > 0
                    can_fill = src2d & (~tgt_active)
                    same = src2d & tgt_active
                    other = np.zeros_like(src2d, dtype=bool)
                else:
                    tgt = np.asarray(tgt_raw)
                    can_fill = src2d & (tgt == 0)
                    same = src2d & (tgt == active_label)
                    other = src2d & (tgt != 0) & (tgt != active_label)
                if protect:
                    write = can_fill
                    blocked = other
                else:
                    write = src2d & (~same)
                    blocked = np.zeros_like(src2d, dtype=bool)
                write_count = int(np.count_nonzero(write))
                blocked_count = int(np.count_nonzero(blocked))
                will_fill += write_count
                will_overwrite_other += int(np.count_nonzero(other & (~blocked)))
                will_keep += blocked_count
                already_same += int(np.count_nonzero(same))
                per_slice.append((zi, write_count, blocked_count))
                if progress:
                    progress(index, len(targets), f"Previewing propagation to slice {index}/{len(targets)}...")
            return {
                "src2d": src2d, "src_count": src_count,
                "will_fill": will_fill, "will_overwrite_other": will_overwrite_other,
                "will_keep": will_keep, "already_same": already_same,
                "per_slice": per_slice,
            }

        try:
            preview = self._run_array_task_sync(
                "Preview Slice Propagation",
                "Calculating propagation preview off the UI thread...",
                preview_work,
                cancellable=True,
            )
        except Exception as exc:
            self.status.setText(f"Propagation preview failed: {exc}")
            return
        if preview is None:
            self.status.setText("Propagation preview cancelled.")
            return

        def preview_is_current():
            return (
                self._segmentation_revision == revision
                and self.seg_model is model_ref
                and self.volume is volume_ref
                and self.mask is mask_ref
                and (model_ref is None or model_ref.labels is labels_ref)
            )

        if not preview_is_current():
            self.status.setText("Segmentation changed during propagation preview; please retry.")
            return
        if preview["src_count"] <= 0:
            notifications.information(
                self, "Nothing to propagate",
                f"Current axial slice (z={z}) has no voxels for active label {active_label}.",
            )
            return
        will_fill = preview["will_fill"]
        will_overwrite_other = preview["will_overwrite_other"]
        will_keep = preview["will_keep"]
        already_same = preview["already_same"]
        per_slice = preview["per_slice"]
        src2d = preview["src2d"]
        changed_slices = [(zi, written, blocked) for zi, written, blocked in per_slice
                          if written > 0 or blocked > 0]
        lines = [
            f"Source: axial slice z={z} (label {active_label}, {preview['src_count']} voxels)",
            f"Range: z={max(0, z-n)}..{min(zdim-1, z+n)} (N={n}, {len(targets)} target slices)",
            f"Protect other labels: {'ON' if protect else 'OFF'}",
            "",
            f"Voxels to write: {will_fill}",
            f"Voxels already same label: {already_same}",
            f"Voxels blocked (other labels protected): {will_keep}",
            f"Voxels overwriting other labels: {will_overwrite_other}",
            "",
            "Per-slice (changed only):",
        ]
        for shown, (zi, written, blocked) in enumerate(changed_slices[:20]):
            note = f"z={zi}: write {written}"
            if blocked:
                note += f", blocked {blocked}"
            lines.append("  " + note)
        if len(changed_slices) > 20:
            lines.append(f"  ... ({len(changed_slices) - 20} more slices)")
        if not changed_slices:
            lines.append("  (no changes needed)")
        lines.extend(("", "Apply propagation?"))

        msg = QMessageBox(self)
        msg.setWindowTitle("Propagate preview")
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setText(f"Propagate label {active_label} from z={z} to {len(targets)} slices?")
        msg.setDetailedText("\n".join(lines))
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        msg.setInformativeText(
            f"Will write {will_fill} voxels across {len([item for item in changed_slices if item[1] > 0])} slices. "
            f"Blocked by protection: {will_keep}. Overwrites other labels: {will_overwrite_other}."
        )
        notifications.attach_copy_button(msg)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            self.status.setText("Propagation cancelled.")
            return
        if not preview_is_current():
            self.status.setText("Segmentation changed during confirmation; propagation was not started.")
            return
        if will_fill <= 0:
            self.status.setText("Propagation: nothing to write (all target voxels already set or protected).")
            return

        history_snapshot = self._capture_edit_history(full=source_labels is not None)
        if history_snapshot is None or history_snapshot.get("_revision") != revision:
            self.status.setText("Segmentation changed while preparing undo; propagation was not started.")
            return
        use_model_labels = source_labels is not None
        source_arrays = {"labels": source_labels} if use_model_labels else {"mask": source_mask}

        def transform(arrays, progress=None):
            if use_model_labels:
                labels = arrays["labels"]
            else:
                labels = _labels_from_mask_background(
                    arrays["mask"], active_label, progress, description="propagation label volume"
                )
            written = 0
            for index, zi in enumerate(targets, start=1):
                target = labels[zi]
                if protect:
                    write_mask = src2d & (target == 0)
                else:
                    write_mask = src2d & (target != active_label)
                if np.any(write_mask):
                    target[write_mask] = active_label
                    written += int(np.count_nonzero(write_mask))
                if progress:
                    progress(index, len(targets), f"Propagating slice {index}/{len(targets)}...")
            active_mask = _label_mask_background(labels, active_label, progress)
            return labels, active_mask, written

        def apply_result(result):
            labels_result, active_mask, written = result
            if use_model_labels and self.seg_model is model_ref:
                model_ref.set_labels(labels_result, copy_data=False)
                model_ref.active_label = active_label
            self.mask = active_mask
            self._update_stats(); self._refresh_all(); self._sync_segment_table()
            self.maskChanged.emit(self.mask)
            self._mark_segment_tool(
                "Slice propagation", family="MorphologicalOperations",
                parameters={"from_z": int(z), "n_slices": int(n), "label": int(active_label)},
            )
            self.status.setText(
                f"Propagated label {active_label} from z={z} to ±{n} slices ({written} voxels written)."
            )
            return True

        self._run_segmentation_array_transform(
            source_arrays, transform, apply_result,
            operation="Propagate slices", history_snapshot=history_snapshot,
            expected_revision=revision, current_check=preview_is_current,
        )

    def _interpolate_slices(self):
        """Preview and interpolate active-label slices using worker computations."""
        if self.mask is None or not _SKIMAGE_OK or self.volume is None:
            return
        nmax = int(self.propagate_n_spin.value()) if hasattr(self, "propagate_n_spin") else 9999
        model_ref = self.seg_model
        volume_ref = self.volume
        mask_ref = self.mask
        active_label = 1
        if model_ref is not None:
            try:
                active_label = int(getattr(model_ref, "active_label", 1) or 1)
            except Exception:
                active_label = 1
        source_labels = None
        try:
            if (model_ref is not None and model_ref.labels is not None
                    and model_ref.labels.shape == volume_ref.shape):
                source_labels = np.asarray(model_ref.labels)
        except Exception:
            source_labels = None
        labels_ref = source_labels
        source_mask = mask_ref
        revision = self._segmentation_revision
        protect = bool(
            getattr(self, "protect_other_labels_chk", None) is not None
            and self.protect_other_labels_chk.isChecked()
        )

        def preview_work(progress=None):
            def active_slice(index):
                if source_labels is not None:
                    return np.asarray(source_labels[index] == active_label)
                return np.asarray(source_mask[index]) > 0

            z_indices = []
            zdim = int(volume_ref.shape[0])
            for index in range(zdim):
                if np.any(active_slice(index)):
                    z_indices.append(index)
                if progress and (index % 4 == 0 or index + 1 == zdim):
                    progress(index + 1, max(1, zdim), f"Finding segmented slices ({index + 1}/{zdim})...")
            if len(z_indices) < 2:
                return {"z_indices": z_indices, "gaps": [], "total_fill": 0}

            gaps = []
            total_fill = 0
            eligible_gaps = list(zip(z_indices[:-1], z_indices[1:], strict=True))
            work_slices = sum(max(0, b - a - 1) for a, b in eligible_gaps if b - a - 1 <= nmax)
            completed = 0
            for a, b in eligible_gaps:
                gap = b - a - 1
                if gap <= 0:
                    continue
                if gap > nmax:
                    gaps.append((a, b, gap, 0, 0, True))
                    continue
                da = np.asarray(active_slice(a), dtype=np.float32)
                db = np.asarray(active_slice(b), dtype=np.float32)
                fill_count = 0
                blocked_count = 0
                for z_index in range(a + 1, b):
                    t = (z_index - a) / float(b - a)
                    interp = ((1.0 - t) * da + t * db) > 0.5
                    if source_labels is not None:
                        target = np.asarray(source_labels[z_index])
                        if protect:
                            write = interp & (target == 0)
                            blocked = interp & (target != 0) & (target != active_label)
                        else:
                            write = interp & (target != active_label)
                            blocked = np.zeros_like(interp, dtype=bool)
                    else:
                        target_active = np.asarray(source_mask[z_index]) > 0
                        write = interp & (~target_active)
                        blocked = np.zeros_like(interp, dtype=bool)
                    fill_count += int(np.count_nonzero(write))
                    blocked_count += int(np.count_nonzero(blocked))
                    completed += 1
                    if progress:
                        progress(completed, max(1, work_slices),
                                 f"Previewing interpolation slice {completed}/{work_slices}...")
                gaps.append((a, b, gap, fill_count, blocked_count, False))
                total_fill += fill_count
            return {"z_indices": z_indices, "gaps": gaps, "total_fill": total_fill}

        try:
            preview = self._run_array_task_sync(
                "Preview Slice Interpolation",
                "Calculating interpolation preview off the UI thread...",
                preview_work,
                cancellable=True,
            )
        except Exception as exc:
            self.status.setText(f"Interpolation preview failed: {exc}")
            return
        if preview is None:
            self.status.setText("Interpolation preview cancelled.")
            return

        def preview_is_current():
            return (
                self._segmentation_revision == revision
                and self.seg_model is model_ref
                and self.volume is volume_ref
                and self.mask is mask_ref
                and (model_ref is None or model_ref.labels is labels_ref)
            )

        if not preview_is_current():
            self.status.setText("Segmentation changed during interpolation preview; please retry.")
            return
        z_indices = preview["z_indices"]
        if len(z_indices) < 2:
            self.status.setText("Interpolation needs at least 2 segmented slices for the active label.")
            return
        gaps = preview["gaps"]
        total_fill_vox = int(preview["total_fill"])
        eligible = [gap for gap in gaps if not gap[5] and (gap[3] > 0 or gap[4] > 0)]
        skipped = [gap for gap in gaps if gap[5]]
        lines = [
            f"Active label: {active_label}",
            f"Segmented slices (label): {len(z_indices)}  (range z={z_indices[0]}..{z_indices[-1]})",
            f"Max gap (N): {nmax} slices",
            f"Protect other labels: {'ON' if protect else 'OFF'}",
            "",
            f"Eligible gaps: {len(eligible)}",
            f"Skipped gaps (>N): {len(skipped)}",
            f"Voxels to write: {total_fill_vox}",
            "",
            "Gap preview (a -> b : gap slices, voxels to write, blocked):",
        ]
        for shown, (a, b, gap, fill_count, blocked, too_big) in enumerate(gaps[:25]):
            tag = "SKIP>N" if too_big else "ok"
            lines.append(f"  z={a} -> z={b}  gap={gap}  write={fill_count}  blocked={blocked}  [{tag}]")
        if len(gaps) > 25:
            lines.append(f"  ... ({len(gaps) - 25} more gaps)")
        lines.extend(("", "Apply interpolation?"))

        msg = QMessageBox(self)
        msg.setWindowTitle("Interpolate preview")
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setText(f"Interpolate label {active_label} across {len(eligible)} gap(s)?")
        msg.setDetailedText("\n".join(lines))
        msg.setInformativeText(
            f"Will write {total_fill_vox} voxels across {len(eligible)} gap(s). "
            f"Skipped {len(skipped)} gap(s) larger than N={nmax}."
        )
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        notifications.attach_copy_button(msg)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            self.status.setText("Interpolation cancelled.")
            return
        if not preview_is_current():
            self.status.setText("Segmentation changed during confirmation; interpolation was not started.")
            return
        if not eligible:
            self.status.setText("Interpolation: no eligible gaps to fill.")
            return

        history_snapshot = self._capture_edit_history(full=source_labels is not None)
        if history_snapshot is None or history_snapshot.get("_revision") != revision:
            self.status.setText("Segmentation changed while preparing undo; interpolation was not started.")
            return
        use_model_labels = source_labels is not None
        source_arrays = {"labels": source_labels} if use_model_labels else {"mask": source_mask}

        def transform(arrays, progress=None):
            if use_model_labels:
                labels = arrays["labels"]
            else:
                labels = _labels_from_mask_background(
                    arrays["mask"], active_label, progress, description="interpolation label volume"
                )
            written = 0
            total_slices = sum(
                max(0, b - a - 1)
                for a, b, gap, _fill, _blocked, too_big in gaps
                if not too_big and gap > 0
            )
            completed = 0
            for a, b, gap, _fill_count, _blocked, too_big in gaps:
                if too_big or gap <= 0:
                    continue
                da = (labels[a] == active_label).astype(np.float32)
                db = (labels[b] == active_label).astype(np.float32)
                for z_index in range(a + 1, b):
                    t = (z_index - a) / float(b - a)
                    interp = ((1.0 - t) * da + t * db) > 0.5
                    target = labels[z_index]
                    if protect:
                        write_mask = interp & (target == 0)
                    else:
                        write_mask = interp & (target != active_label)
                    if np.any(write_mask):
                        target[write_mask] = active_label
                        written += int(np.count_nonzero(write_mask))
                    completed += 1
                    if progress:
                        progress(completed, max(1, total_slices),
                                 f"Interpolating slice {completed}/{total_slices}...")
            active_mask = _label_mask_background(labels, active_label, progress)
            return labels, active_mask, written

        def apply_result(result):
            labels_result, active_mask, written = result
            if use_model_labels and self.seg_model is model_ref:
                model_ref.set_labels(labels_result, copy_data=False)
                model_ref.active_label = active_label
            self.mask = active_mask
            self._update_stats(); self._refresh_all(); self._sync_segment_table()
            self.maskChanged.emit(self.mask)
            self._mark_segment_tool(
                "Slice interpolation", family="MorphologicalOperations",
                parameters={"label": int(active_label), "gaps_filled": int(len(eligible))},
            )
            self.status.setText(
                f"Interpolation applied for label {active_label}: {written} voxels written "
                f"across {len(eligible)} gap(s) (Nmax={nmax})."
            )
            return True

        self._run_segmentation_array_transform(
            source_arrays, transform, apply_result,
            operation="Interpolate slices", history_snapshot=history_snapshot,
            expected_revision=revision, current_check=preview_is_current,
        )

    def _apply_watershed(self):
        if self.volume is None or self._seed is None:
            notifications.information(self, "Seed required", "Click a seed point inside the target region first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image/scipy is required for watershed.")
            return
        try:
            from skimage.filters import sobel
            from skimage.segmentation import watershed
        except Exception as exc:
            notifications.warning(self, "Missing dependency", str(exc))
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        z, y, x = tuple(int(value) for value in self._seed)
        volume_ref = self.volume
        mask_ref = self.mask
        radius = 60
        z0, z1 = max(0, z - radius), min(volume_ref.shape[0], z + radius + 1)
        y0, y1 = max(0, y - radius), min(volume_ref.shape[1], y + radius + 1)
        x0, x1 = max(0, x - radius), min(volume_ref.shape[2], x + radius + 1)
        roi_ref = volume_ref[z0:z1, y0:y1, x0:x1]
        inputs = {"volume_roi": roi_ref}
        if mask_ref is not None:
            inputs["mask"] = mask_ref
        shape = tuple(volume_ref.shape)

        def transform(arrays, progress=None):
            sub = arrays["volume_roi"].astype(np.float32, copy=False)
            if progress:
                progress(0, 0, "Calculating watershed gradients...")
            gradient = sobel(sub)
            markers = np.zeros(sub.shape, dtype=np.int32)
            sz, sy, sx = z - z0, y - y0, x - x0
            markers[max(0, sz - 2):sz + 3, max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = 1
            markers[0, :, :] = 2; markers[-1, :, :] = 2
            markers[:, 0, :] = 2; markers[:, -1, :] = 2
            markers[:, :, 0] = 2; markers[:, :, -1] = 2
            if progress:
                progress(0, 0, "Running watershed segmentation...")
            watershed_labels = watershed(gradient, markers=markers)
            region = watershed_labels == 1
            if "mask" in arrays:
                result = arrays["mask"]
            else:
                result = np.zeros(shape, dtype=np.uint8)
            result[z0:z1, y0:y1, x0:x1][region] = 1
            if progress:
                progress(1, 1, "Watershed mask ready.")
            return result

        def apply_result(mask):
            self.mask = mask
            self._mark_segment_tool(
                "Watershed", family="ClusterAnalysis",
                parameters={"seed_zyx": [z, y, x], "roi_radius": radius},
            )
            self.status.setText("Watershed segmentation applied (local ROI).")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            inputs, transform, apply_result,
            operation="Watershed", history_snapshot=history_snapshot,
        )

    def _apply_connected_components(self):
        if self.volume is None:
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scipy is required for connected components.")
            return
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        mask_ref = self.mask
        volume_ref = self.volume
        inputs = {"mask": mask_ref} if mask_ref is not None else {"volume": volume_ref}
        lo = int(self.thr_min.value())
        hi = int(self.thr_max.value())
        seed = tuple(int(value) for value in self._seed) if self._seed is not None else None

        def transform(arrays, progress=None):
            if "mask" in arrays:
                source_mask = arrays["mask"]
            else:
                source = arrays["volume"]
                source_mask = np.empty(source.shape, dtype=np.uint8)
                elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
                total = max(1, (int(source.size) + elements - 1) // elements)
                for index, start in enumerate(range(0, int(source.size), elements), start=1):
                    stop = min(int(source.size), start + elements)
                    block = source.flat[start:stop]
                    source_mask.flat[start:stop] = (block >= lo) & (block <= hi)
                    if progress:
                        progress(index, total, f"Preparing threshold components ({index}/{total})...")
            if progress:
                progress(0, 0, "Finding connected components...")
            labeled, count = ndi.label(source_mask)
            if count == 0:
                return None
            if seed is not None:
                seed_label = int(labeled[seed])
                if seed_label > 0:
                    return (labeled == seed_label).astype(np.uint8), seed_label, count, True
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            return (labeled == largest).astype(np.uint8), largest, count, False

        def apply_result(result):
            if result is None:
                self.status.setText("No components found.")
                return False
            mask, selected_label, count, used_seed = result
            self.mask = mask
            if used_seed:
                self._mark_segment_tool("Connected component (seed)", family="ClusterAnalysis")
                self.status.setText(f"Kept connected component {selected_label}/{count} at seed.")
            else:
                self._mark_segment_tool("Connected component (largest)", family="ClusterAnalysis")
                self.status.setText(f"Kept largest connected component ({selected_label}/{count}).")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            inputs, transform, apply_result,
            operation="Connected components", history_snapshot=history_snapshot,
        )

    def _apply_active_contour(self):
        """Run the slice-wise active contour off the GUI thread."""
        if self.volume is None:
            notifications.information(self, "No volume", "Load a volume first.")
            return
        if not _SKIMAGE_OK:
            notifications.warning(self, "Missing dependency", "scikit-image is required for active contour.")
            return
        try:
            from skimage.segmentation import morphological_chan_vese
        except Exception as exc:
            notifications.warning(self, "Missing dependency", str(exc))
            return
        volume_ref = self.volume
        mask_ref = self.mask
        z = int(self.axial.slider.value())
        image_ref = volume_ref[z]
        history_snapshot = self._capture_edit_history()
        if history_snapshot is None:
            return
        seed = tuple(int(value) for value in self._seed) if self._seed is not None else None
        brush_radius = max(10, int(self.brush_size_spin.value()) * 3)
        inputs = {"image": image_ref}
        if mask_ref is not None:
            inputs["mask"] = mask_ref
        shape = tuple(volume_ref.shape)

        def transform(arrays, progress=None):
            image = arrays["image"].astype(np.float32, copy=False)
            vmin, vmax = float(np.min(image)), float(np.max(image))
            if vmax - vmin < 1e-6:
                return None
            image_norm = (image - vmin) / (vmax - vmin)
            init_level = np.zeros(image.shape, dtype=np.uint8)
            if seed is not None and seed[0] == z:
                _, seed_y, seed_x = seed
                yy, xx = np.ogrid[0:image.shape[0], 0:image.shape[1]]
                init_level[((yy - seed_y) ** 2 + (xx - seed_x) ** 2) <= brush_radius ** 2] = 1
            elif "mask" in arrays and np.any(arrays["mask"][z]):
                init_level = (arrays["mask"][z] > 0).astype(np.uint8)
            else:
                cy, cx = image.shape[0] // 2, image.shape[1] // 2
                yy, xx = np.ogrid[0:image.shape[0], 0:image.shape[1]]
                radius = min(image.shape) // 6
                init_level[((yy - cy) ** 2 + (xx - cx) ** 2) <= radius * radius] = 1
            if progress:
                progress(0, 0, "Optimizing active contour...")
            level_set = morphological_chan_vese(
                image_norm, num_iter=40, init_level_set=init_level, smoothing=2
            )
            result = arrays.get("mask")
            if result is None:
                result = np.zeros(shape, dtype=np.uint8)
            result[z] = level_set > 0
            if progress:
                progress(1, 1, "Active contour mask ready.")
            return result

        def apply_result(mask):
            if mask is None:
                self.status.setText("Active contour skipped: selected slice has no intensity range.")
                return False
            self.mask = mask
            self._mark_segment_tool(
                "Active contour", family="DeformableModels",
                parameters={"slice_z": z, "iterations": 40},
            )
            self.status.setText(f"Active contour applied on axial slice {z + 1}.")
            self._update_stats(); self._refresh_all(); self.maskChanged.emit(self.mask)
            return True

        self._run_segmentation_array_transform(
            inputs, transform, apply_result,
            operation="Active contour", history_snapshot=history_snapshot,
        )

    def _preview_segment_styles(self) -> list[dict]:
        """Return display metadata for every segment in the current label map."""
        model = getattr(self, "seg_model", None)
        if model is None:
            return []
        styles = []
        for label, segment in sorted(getattr(model, "segments", {}).items()):
            styles.append({
                "label": int(label),
                "name": str(getattr(segment, "name", f"Segment {label}")),
                "color": getattr(segment, "color", "#3296ff"),
                "opacity": float(getattr(segment, "opacity", 0.35)),
                "visible": bool(getattr(segment, "visible", True)),
            })
        return styles

    def _create_skull_bone_mask(self):
        """Create a skull-bone segmentation mask; no 3D renderer is opened."""
        if self.volume is None:
            return
        self.preset_combo.setCurrentText("Skull / Head Bone (CT)")
        self._apply_preset("Skull / Head Bone (CT)")
        self._apply_threshold()
        try:
            self._keep_largest()
        except Exception:
            pass
        try:
            self._fill_holes()
        except Exception:
            pass
        self.status.setText("Skull bone mask created. Inspect and edit it in the 2D slice views.")

    def _create_trunk_bone_mask(self):
        """Create a trunk-bone segmentation mask; no 3D renderer is opened."""
        if self.volume is None:
            return
        self.preset_combo.setCurrentText("Trunk Bone (Thorax/Abd/Pelvis)")
        self._apply_preset("Trunk Bone (Thorax/Abd/Pelvis)")
        self._apply_threshold()
        try:
            self._remove_small_islands(min_size=1000)
        except Exception:
            pass
        self.status.setText("Trunk bone mask created. Inspect and edit it in the 2D slice views.")

    def _refresh_all(self, *, only_axes=None):
        """Refresh slice views.

        Performance notes (important for painting/scrolling):
        - Do NOT duplicate slice compositing here. Refresh is coalesced at stroke end / explicit actions.
        - During 2D brush drag we can refresh only affected axes.
        """
        if self.volume is None:
            return
        z, y, x = self.volume.shape
        zi = min(max(0, self.axial.slider.value()), z - 1)
        yi = min(max(0, self.coronal.slider.value()), y - 1)
        xi = min(max(0, self.sagittal.slider.value()), x - 1)
        try:
            self._update_coord_label(zi, yi, xi)
        except Exception:
            pass

        axes = set(only_axes) if only_axes else {'axial', 'coronal', 'sagittal'}
        # Skip hidden views (e.g. maximized mode) to avoid wasted composition work.
        for _name, _view in (('axial', getattr(self, 'axial', None)), ('coronal', getattr(self, 'coronal', None)), ('sagittal', getattr(self, 'sagittal', None))):
            if _name in axes and _view is not None:
                try:
                    if not _view.isVisible():
                        axes.discard(_name)
                except Exception:
                    pass
        alpha = self.opacity_slider.value() / 100.0

        if 'axial' in axes:
            axial = self.volume[zi, :, :]
            axial_img = self._compose_multi(axial, zi, 'axial', alpha)
            axial_img = self._scale_image(axial_img, self._spacing_col, self._spacing_row)
            axial_cx = int(round(xi * (axial_img.width() / max(1, axial.shape[1]))))
            axial_cy = int(round(yi * (axial_img.height() / max(1, axial.shape[0]))))
            self.axial.set_image(axial_img, axial_cx, axial_cy, f"Axial slice {zi+1}/{z}")
        else:
            # Still update crosshair/info cheaply when only other axes changed.
            try:
                self.axial.info_label.setText(f"Axial slice {zi+1}/{z}")
            except Exception:
                pass

        zi_display = (z - 1 - zi)
        if 'coronal' in axes:
            coronal = self.volume[::-1, yi, :]
            coronal_img = self._compose_multi(coronal, yi, 'coronal', alpha)
            coronal_img = self._scale_image(coronal_img, self._spacing_col, self._slice_spacing)
            cor_cx = int(round(xi * (coronal_img.width() / max(1, coronal.shape[1]))))
            cor_cy = int(round(zi_display * (coronal_img.height() / max(1, coronal.shape[0]))))
            self.coronal.set_image(coronal_img, cor_cx, cor_cy, f"Coronal row {yi+1}/{y}")
        if 'sagittal' in axes:
            sagittal = self.volume[::-1, :, xi]
            sagittal_img = self._compose_multi(sagittal, xi, 'sagittal', alpha)
            sagittal_img = self._scale_image(sagittal_img, self._spacing_row, self._slice_spacing)
            sag_cx = int(round(yi * (sagittal_img.width() / max(1, sagittal.shape[1]))))
            sag_cy = int(round(zi_display * (sagittal_img.height() / max(1, sagittal.shape[0]))))
            self.sagittal.set_image(sagittal_img, sag_cx, sag_cy, f"Sagittal col {xi+1}/{x}")

    def _overlay_mode(self) -> str:
        try:
            if hasattr(self, 'overlay_mode_combo') and self.overlay_mode_combo is not None:
                return str(self.overlay_mode_combo.currentText() or 'Fill + Contour')
        except Exception:
            pass
        return 'Fill + Contour'

    def _mask_contour(self, mask2d: np.ndarray) -> np.ndarray:
        # Return a boolean contour mask for a 2D binary mask.
        m = np.asarray(mask2d) > 0
        if not np.any(m):
            return m
        # Fast 4-neighborhood edge: pixel is on edge if in mask and any neighbor is outside.
        p = np.pad(m, 1, mode='constant', constant_values=False)
        center = p[1:-1, 1:-1]
        eroded = center & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        edge = center & (~eroded)
        return edge

    def _display_render_options(self, axis: str | None = None, index: int | None = None) -> dict:
        images = list(getattr(self, "_volume_images", None) or self.images or [])
        if not images:
            return {"invert": bool(getattr(self, "_invert", False))}
        if axis == "axial" and index is not None and 0 <= int(index) < len(images):
            image = images[int(index)]
        else:
            image = images[len(images) // 2]
        dataset = getattr(image, "dataset", None)
        default_wc = float(getattr(image, "window_center", self._wc))
        default_ww = float(getattr(image, "window_width", self._ww))
        use_voi_lut = bool(
            getattr(dataset, "VOILUTSequence", None)
            and abs(float(self._wc) - default_wc) <= 0.5
            and abs(float(self._ww) - default_ww) <= 0.5
        )
        return {
            "photometric": str(getattr(image, "photometric", "MONOCHROME2")),
            "invert": bool(getattr(self, "_invert", False)),
            "voi_lut_function": str(getattr(image, "voi_lut_function", "LINEAR")),
            "dataset": dataset,
            "use_voi_lut": use_voi_lut,
        }

    def _compose_multi(self, base_slice: np.ndarray, index: int, axis: str, alpha: float) -> QImage:
        # Compose base image and all visible segment masks for the given slice.
        try:
            display_options = self._display_render_options(axis, index)
        except AttributeError:
            # Lightweight render harnesses used by plugins/tests may bind this
            # method without the dialog's metadata helper; preserve their
            # legacy MONOCHROME2 + explicit-invert behavior.
            display_options = {"invert": bool(getattr(self, "_invert", False))}
        gray = _normalize_to_u8(base_slice, self._wc, self._ww, **display_options)
        h, w = gray.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = gray; rgba[..., 1] = gray; rgba[..., 2] = gray; rgba[..., 3] = 255
        if alpha <= 0:
            qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
            return qimg.copy()

        mode = self._overlay_mode()
        show_fill = mode in ("Fill + Contour", "Fill only")
        show_contour = mode in ("Fill + Contour", "Contour only")

        def _slice_for_label(label_mask: np.ndarray):
            if axis == 'axial':
                return label_mask[index, :, :]
            if axis == 'coronal':
                return label_mask[::-1, index, :]
            return label_mask[::-1, :, index]

        def _blend(mask2d: np.ndarray, color_rgb: tuple[int, int, int], a: float):
            m = mask2d
            if not m.any():
                return
            a = max(0.0, min(1.0, float(a)))
            or_, og, ob = [int(x) for x in color_rgb]
            # In-place blend only on masked pixels (avoids full-slice temporaries).
            rgba[..., 0][m] = (rgba[..., 0][m] * (1.0 - a) + or_ * a).astype(np.uint8)
            rgba[..., 1][m] = (rgba[..., 1][m] * (1.0 - a) + og * a).astype(np.uint8)
            rgba[..., 2][m] = (rgba[..., 2][m] * (1.0 - a) + ob * a).astype(np.uint8)

        # Prefer model (multi-label). Fallback to active mask.
        if self.seg_model is not None:
            labels = self.seg_model.labels
            active_label = int(getattr(self.seg_model, 'active_label', 1) or 1)
            # Use live active mask for the active label during painting/scrolling to avoid
            # expensive full-volume model sync on every refresh.
            active_sl = None
            if self.mask is not None:
                try:
                    active_sl = _slice_for_label(self.mask)
                except Exception:
                    active_sl = None

            # A TotalSegmentator result can define many labels, most absent
            # from a given plane. Scan the plane once, rather than comparing it
            # once for every absent label on every scroll/brush refresh.
            label_slice = _slice_for_label(labels)
            present_labels = None
            if len(self.seg_model.segments) > 12:
                present_labels = set(int(v) for v in np.unique(label_slice))
            for label, seg in sorted(self.seg_model.segments.items()):
                if not getattr(seg, 'visible', True):
                    continue
                try:
                    if int(label) == active_label and active_sl is not None:
                        sl = active_sl
                        m = sl > 0
                    else:
                        if present_labels is not None and int(label) not in present_labels:
                            continue
                        sl = label_slice
                        m = (sl == int(label))
                except Exception:
                    continue
                if not m.any():
                    continue
                c = getattr(seg, 'color', '#3DDC97') or '#3DDC97'
                c = c.lstrip('#')
                if len(c) != 6:
                    c = '3DDC97'
                try:
                    color = (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
                except Exception:
                    color = (61, 220, 151)
                seg_alpha = float(getattr(seg, 'opacity', 0.35))
                seg_alpha = max(0.0, min(1.0, seg_alpha * alpha))
                if show_fill:
                    _blend(m, color, seg_alpha)
                if show_contour:
                    edge = self._mask_contour(m)
                    _blend(edge, color, max(seg_alpha, min(1.0, alpha + 0.25)))
        elif self.mask is not None:
            sl = _slice_for_label(self.mask)
            m = sl > 0
            if m.any():
                color = self._active_overlay_rgb()
                if show_fill:
                    _blend(m, color, alpha)
                if show_contour:
                    edge = self._mask_contour(m)
                    _blend(edge, color, max(alpha, min(1.0, alpha + 0.25)))

        qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
        return qimg.copy()

    # ------------------------------------------------------------------ AI service integration
    def _ai_log_msg(self, msg: str) -> None:
        """Report AI service activity in the status bar.

        The AI tab's log widget was removed from the UI, so the status bar is
        now the only place these messages surface. Status-bar text is clipped
        rather than wrapped.
        """
        text = str(msg)
        short = text.strip().replace("\n", " ")
        if len(short) > 220:
            short = short[:217] + "..."
        try:
            self.status.setText(short)
        except Exception:
            pass

    def _ai_ensure_client(self):
        from ..ai.client import AIClientConfig, AIServiceClient
        from ..ai.service_manager import AIServiceConfig, AIServiceManager
        if self._ai_service_manager is None:
            cfg = AIServiceConfig()
            self._ai_service_manager = AIServiceManager(cfg, parent=self)
            self._ai_service_manager.statusChanged.connect(self._ai_log_msg)
            self._ai_service_manager.outputReceived.connect(self._ai_log_msg)
            self._ai_service_manager.errorReceived.connect(lambda s: self._ai_log_msg(f"ERROR: {s}"))
            self._ai_service_manager.stopped.connect(self._ai_on_service_stopped)
        if self._ai_client is None:
            base = self._ai_service_manager.config.base_url
            self._ai_client = AIServiceClient(AIClientConfig(base_url=base))
        else:
            self._ai_client.config.base_url = self._ai_service_manager.config.base_url
        return self._ai_client

    def _ai_on_service_stopped(self, code: int):
        # Invalidate any queued health response from this service generation.
        self._ai_ready_generation = getattr(self, '_ai_ready_generation', 0) + 1
        # If the process exits while we're waiting for readiness, stop polling and show the error.
        if hasattr(self, '_ai_ready_timer') and self._ai_ready_timer.isActive():
            self._ai_ready_timer.stop()
            self.ai_status_label.setText(f"Service: exited (code {code}). See log.")
            self._ai_log_msg(f"AI service process exited before becoming ready (code {code}).")
            self._ai_log_msg("Common causes: port 8765 already in use, missing dependencies in the AI env, or import error.")
            self._ai_log_msg("Try starting manually: .venv-ai\\Scripts\\activate  then  python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765")

    def _run_io_with_progress(self, title: str, label: str, fn, on_done=None, on_error=None, max_value: int = 0):
        """Run import/export I/O in a progress dialog without blocking the UI.

        A task's optional ``progress(value, maximum, text)`` callback is
        inspected before invocation. This avoids accidentally retrying an
        export if its own body raises TypeError.
        """
        from ..qt_tasks import run_background_task

        if not hasattr(self, '_io_jobs'):
            self._io_jobs = []
        job_ref = {}

        def forget_job():
            job = job_ref.get('job')
            if job is not None:
                try:
                    self._io_jobs.remove(job)
                except (ValueError, RuntimeError):
                    pass

        def handle_done(result):
            forget_job()
            if not isinstance(result, dict):
                result = {'result': result}
            if on_done:
                on_done(result)

        def handle_failed(message):
            forget_job()
            if on_error:
                on_error(message)
            else:
                notifications.warning(self, "Operation failed", str(message))

        def handle_cancelled():
            forget_job()
            try:
                self.status.setText(f"Cancelled: {title}")
            except Exception:
                pass

        handle = run_background_task(
            self,
            title=title,
            label=label,
            fn=fn,
            on_done=handle_done,
            on_error=handle_failed,
            on_cancel=handle_cancelled,
            maximum=max_value,
            cancellable=True,
            modal=True,
        )
        job = {'thread': handle.thread, 'worker': handle.worker, 'handle': handle}
        job_ref['job'] = job
        self._io_jobs.append(job)
        return handle

    def _run_ai_call(self, fn, on_done=None, on_error=None):
        # Run blocking HTTP/service calls in a background thread.
        # IMPORTANT: GUI updates must happen on the GUI thread, so we bridge worker
        # signals through a GUI-owned QObject.
        class _Bridge(QObject):
            done = Signal(object)
            fail = Signal(str)

        thread = QThread(self)
        worker = _AIWorker(fn)
        worker.moveToThread(thread)
        bridge = _Bridge(self)
        self._ai_thread = thread
        self._ai_worker = worker
        self._ai_bridge = bridge  # keep alive

        thread.started.connect(worker.run)

        def cleanup():
            try:
                thread.quit()
            except Exception:
                pass

        def handle_done(result):
            cleanup()
            try:
                if on_done:
                    on_done(result)
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        def handle_failed(msg):
            cleanup()
            try:
                if on_error:
                    on_error(msg)
                else:
                    self._ai_log_msg(f"AI error: {msg}")
            finally:
                try:
                    worker.deleteLater()
                except Exception:
                    pass

        # worker (worker thread) -> bridge (GUI thread) via queued signal connection
        worker.finished.connect(bridge.done)
        worker.failed.connect(bridge.fail)
        # Quit the thread even if the dialog (and bridge) is destroyed first.
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        bridge.done.connect(handle_done)
        bridge.fail.connect(handle_failed)
        thread._medview_bridge = bridge  # concurrent requests must not discard an earlier bridge
        thread._medview_keepalive = worker  # worker must outlive the dialog
        from ..background import retain_thread
        retain_thread(thread)  # keep the QThread referenced if the dialog closes first
        thread.start()

    def _cleanup_ai_temp_dir(self, job_id: str | None = None) -> None:
        """Delete the AI export temp dir for ``job_id`` (or all when None)."""
        try:
            dirs = getattr(self, '_ai_temp_dirs', None)
            if not dirs:
                return
            if job_id is None:
                ids = list(dirs.keys())
            else:
                ids = [str(job_id)] if str(job_id) in dirs else []
            for jid in ids:
                _remove_temp_dir(dirs.pop(jid, None))
        except Exception:
            pass

    def shutdown_background(self, timeout_ms: int = 3000) -> None:
        """Stop or detach background threads before the dialog is destroyed."""
        if self._closing:
            return
        self._closing = True
        self._volume_prepare_generation += 1
        self._quick_stats_generation += 1
        self._segment_report_generation += 1
        try:
            self._quick_stats_timer.stop()
        except Exception:
            pass
        self._pending_quick_stats = None
        from ..background import stop_thread
        for handle_name in ("_quick_stats_task", "_segment_report_task"):
            handle = getattr(self, handle_name, None)
            if handle is not None:
                try:
                    handle.cancel()
                    stop_thread(handle.thread, timeout_ms=0)
                except Exception:
                    pass
                setattr(self, handle_name, None)
        volume_task = getattr(self, '_volume_prepare_task', None)
        if volume_task is not None:
            try:
                volume_task.cancel()
                from ..background import stop_thread
                stop_thread(volume_task.thread, timeout_ms=0)
            except Exception:
                pass
            self._volume_prepare_task = None
        try:
            self.stop_all_cine()
        except Exception:
            pass
        t = getattr(self, '_ai_thread', None)
        if t is not None:
            # Detach immediately on close; a bounded wait here freezes the GUI
            # while a network request or file operation finishes.
            stop_thread(t, timeout_ms=0)
            self._ai_thread = None
        for job in list(getattr(self, '_io_jobs', []) or []):
            try:
                handle = job.get('handle')
                if handle is not None:
                    handle.cancel()
                stop_thread(job.get('thread'), timeout_ms=0)
            except Exception:
                pass
        try:
            self._io_jobs = []
        except Exception:
            pass
        # Catch helper-managed operations not represented by the explicit
        # volume/statistics/I/O fields above before this QWidget is destroyed.
        for handle in tuple(getattr(self, '_background_tasks', ()) or ()):
            try:
                handle.cancel()
                stop_thread(handle.thread, timeout_ms=0)
            except Exception:
                pass
        try:
            self._ai_ready_generation = getattr(self, '_ai_ready_generation', 0) + 1
            if hasattr(self, '_ai_ready_timer') and self._ai_ready_timer.isActive():
                self._ai_ready_timer.stop()
        except Exception:
            pass
        # Remove any AI export temp copies (patient data) still on disk.
        try:
            self._cleanup_ai_temp_dir(None)
        except Exception:
            pass

    def closeEvent(self, event):
        self.stop_all_cine()
        try:
            self.shutdown_background()
        except Exception:
            pass
        try:
            self._cleanup_ai_temp_dir(None)
        except Exception:
            pass
        super().closeEvent(event)

    def _ai_start_service(self):
        try:
            self._ai_ensure_client()
            ok = self._ai_service_manager.start_service()
            if ok:
                # Use the same asynchronous readiness path for a newly launched
                # service and one that was already running; avoid a second
                # blocking health probe on the GUI thread.
                self._ai_log_msg("AI service start requested. Waiting for service to become ready...")
                self.ai_status_label.setText("Service: starting...")
                self._ai_start_readiness_poll()
        except Exception as e:
            self._ai_log_msg(f"Failed to start AI service: {e}")

    def _ai_start_readiness_poll(self):
        # Poll health endpoint until ready (service may take a few seconds to start).
        self._ai_ready_attempts = 0
        self._ai_ready_generation = getattr(self, '_ai_ready_generation', 0) + 1
        if not hasattr(self, '_ai_ready_timer'):
            self._ai_ready_timer = QTimer(self)
            self._ai_ready_timer.setInterval(1000)
            self._ai_ready_timer.timeout.connect(self._ai_poll_readiness)
        self._ai_ready_timer.start()

    def _ai_poll_readiness(self):
        # A health request has a 3-second timeout while this timer fires once a
        # second. Do not launch another request until the prior one resolves.
        if getattr(self, '_ai_ready_inflight', False):
            return
        self._ai_ready_attempts = getattr(self, '_ai_ready_attempts', 0) + 1
        if self._ai_ready_attempts > 30:
            if hasattr(self, '_ai_ready_timer'):
                self._ai_ready_timer.stop()
            self._ai_ready_generation = getattr(self, '_ai_ready_generation', 0) + 1
            self._ai_log_msg("AI service did not become ready within 30 seconds. Check the service console for errors.")
            self.ai_status_label.setText("Service: not ready (timeout). Check logs / start manually.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception:
            return

        generation = getattr(self, '_ai_ready_generation', 0)
        self._ai_ready_inflight = True

        def finish_request() -> bool:
            self._ai_ready_inflight = False
            return (
                generation == getattr(self, '_ai_ready_generation', 0)
                and hasattr(self, '_ai_ready_timer')
                and self._ai_ready_timer.isActive()
            )

        def work():
            return client.health()

        def done(_result):
            if not finish_request():
                return
            self._ai_ready_timer.stop()
            self._ai_log_msg("AI service is ready.")
            self._ai_refresh()

        def failed(_msg):
            if not finish_request():
                return
            # keep polling
            if self._ai_ready_attempts % 5 == 0:
                self._ai_log_msg(f"Waiting for AI service... ({self._ai_ready_attempts}s)")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_stop_service(self):
        try:
            self._ai_ready_generation = getattr(self, '_ai_ready_generation', 0) + 1
            if hasattr(self, '_ai_ready_timer'):
                self._ai_ready_timer.stop()
            if self._ai_service_manager is None:
                self._ai_log_msg("AI service not running.")
                return
            self._ai_service_manager.stop_service()
        except Exception as e:
            self._ai_log_msg(f"Failed to stop AI service: {e}")

    def _on_ai_model_changed(self, _index: int = -1):
        # Clear stale result when switching models so old mask is not imported by mistake.
        try:
            new_model = self.ai_model_combo.currentData()
        except Exception:
            new_model = None
        old_model = getattr(self, '_ai_job_model_id', None)
        if new_model != old_model:
            self._ai_last_result = None
            try:
                self.btn_ai_import.setEnabled(False)
            except Exception:
                pass
            # Keep job id/progress if a job is currently running; just note the selection change.
            if not getattr(self, '_ai_poll_timer', None) or not self._ai_poll_timer.isActive():
                try:
                    self.ai_job_label.setText(f"Model selected: {new_model or '-'} (no active job)")
                except Exception:
                    pass
        self._ai_update_model_controls(new_model)

    def _ai_update_model_controls(self, model_id: str | None = None):
        """Keep backend-specific AI controls in sync with the selected registry entry."""
        try:
            info = self.ai_model_combo.currentData(Qt.ItemDataRole.UserRole + 1)
        except Exception:
            info = None
        if not isinstance(info, dict):
            info = {}
        selected_id = str(model_id or info.get("id") or "")
        is_totalsegmentator = info.get("backend") == "totalsegmentator" or selected_id.startswith("totalsegmentator_")
        try:
            self.ai_fast_checkbox.setEnabled(is_totalsegmentator)
            if not is_totalsegmentator:
                self.ai_fast_checkbox.setChecked(False)
        except Exception:
            pass
        try:
            bundle_id = info.get("bundle_id")
            backend = info.get("backend")
            is_nnunet = backend == "nnunet_v2"
            is_vesselfm = backend == "vesselfm"
            is_kipa22 = backend == "kipa22"
            is_rsuper = backend == "rsuper"
            is_swinunetr_v4 = backend == "swinunetr_v4"
            license_accepted = bool(info.get("license_accepted", False))
            installable = (
                bool(bundle_id)
                or is_nnunet
                or is_vesselfm
                or is_kipa22
                or is_rsuper
                or is_swinunetr_v4
            )
            installed = bool(info.get("installed", False))
            requirements = info.get("input_requirements", {})
            ready = requirements.get("medview_inference_ready", True) is not False
            needs_license_acceptance = (
                is_vesselfm or is_kipa22 or is_rsuper or is_swinunetr_v4
            ) and not license_accepted
            self.btn_ai_install.setEnabled(
                bool(installable and (not installed or needs_license_acceptance) and not self._ai_install_active)
            )
            self.btn_ai_load_selected.setEnabled(
                installed
                and ready
                and (
                    not (is_vesselfm or is_kipa22 or is_rsuper or is_swinunetr_v4)
                    or license_accepted
                )
            )
            if not ready:
                self.btn_ai_load_selected.setToolTip("Download only: this model's inference adapter is not yet available.")
            elif is_vesselfm and not license_accepted:
                self.btn_ai_load_selected.setToolTip("Accept the VesselFM research-only license before loading this model.")
            elif is_kipa22 and not license_accepted:
                self.btn_ai_load_selected.setToolTip("Confirm KiPA22 research-use terms and model artifact rights before loading.")
            elif is_rsuper and not license_accepted:
                self.btn_ai_load_selected.setToolTip("Accept the R-Super non-commercial license before loading this model.")
            elif is_swinunetr_v4 and not license_accepted:
                self.btn_ai_load_selected.setToolTip(
                    "Accept the SwinUNETR V4 research-only medical disclaimer before loading this model."
                )
            else:
                self.btn_ai_load_selected.setToolTip("Mark the installed model ready for use.")
            if is_totalsegmentator:
                self.btn_ai_install.setToolTip(
                    "TotalSegmentator is an optional AI-environment package, not a MONAI bundle. "
                    "Use the AI Service Guide to install it; weights download on first inference."
                )
            elif is_nnunet:
                self.btn_ai_install.setToolTip(
                    "Download this published nnU-Net checkpoint (only the files one fold needs, "
                    "hundreds of MB) into the AI service models directory."
                )
            elif is_vesselfm:
                self.btn_ai_install.setToolTip(
                    "Download the pinned original VesselFM checkpoint (about 126 MB). "
                    "Research-only and non-commercial; explicit license acceptance is required."
                )
            elif is_kipa22:
                self.btn_ai_install.setToolTip(
                    "Download the pinned KiPA22 DenseBiasNet code and weights (about 26 MB). "
                    "Non-commercial research only; confirm rights to these artifacts before installing."
                )
            elif is_rsuper:
                self.btn_ai_install.setToolTip(
                    "Download the pinned R-Super checkpoint (about 303 MB) and official inference source. "
                    "CC BY-NC-ND 4.0; non-commercial use and explicit license acceptance required."
                )
            elif is_swinunetr_v4:
                self.btn_ai_install.setToolTip(
                    "Download the pinned SwinUNETR V4 liver/tumor checkpoint (about 256 MB). "
                    "Research/education/development only; explicit medical-disclaimer acceptance required."
                )
            else:
                self.btn_ai_install.setToolTip(
                    "Download the selected registered MONAI bundle into the AI service models directory."
                )
            self.btn_ai_install.setText(
                "Accept License & Install VesselFM" if is_vesselfm and not license_accepted
                else "Install VesselFM Model" if is_vesselfm
                else "Confirm Terms & Install KiPA22" if is_kipa22 and not license_accepted
                else "Install KiPA22 Model" if is_kipa22
                else "Accept License & Install R-Super" if is_rsuper and not license_accepted
                else "Install R-Super Model" if is_rsuper
                else "Accept Terms & Install SwinUNETR V4" if is_swinunetr_v4 and not license_accepted
                else "Install SwinUNETR V4 Model" if is_swinunetr_v4
                else "Install nnU-Net Checkpoint" if is_nnunet
                else "Install Selected MONAI Bundle"
            )
        except Exception:
            pass

    def _warn_stale_service(self, running: str, expected: str) -> None:
        """Explain that the running service is older than this build.

        The AI tab lists whatever GET /models returns, so an old service process
        hides newly added models with no other symptom. Warn once per dialog
        rather than on every Refresh.
        """
        if getattr(self, "_ai_stale_engine_warned", False):
            return
        self._ai_stale_engine_warned = True
        self._ai_log_msg(
            f"AI service engine {running} is older than this build ({expected}). "
            "Restart the service to pick up newly added models."
        )
        try:
            notifications.warning(
                self,
                "AI service is out of date",
                "The running AI service is an older build than this MedView.\n\n"
                f"Service engine: {running}\n"
                f"This build expects: {expected}\n\n"
                "Newly added models (such as Renal Masses, VesselFM and KiPA22) will not appear in the Model list "
                "until the service restarts.\n\n"
                "1. Click Stop Service, then Start Service.\n"
                "2. If the engine line does not change, another MedView window or a "
                "previously started service is still holding port 8765 "
                "(Windows: netstat -ano | findstr :8765, then taskkill /PID <pid> /F).\n"
                "3. Close any other MedView windows and start this one from the updated folder.",
            )
        except Exception:
            pass

    def _ai_refresh(self):
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(f"AI client error: {e}")
            return

        def work():
            health = client.health()
            system = client.system()
            models = client.list_models()
            return {"health": health, "system": system, "models": models}

        def done(result):
            health = result.get("health", {})
            system = result.get("system", {})
            models = result.get("models", {}).get("models", [])
            gpu = system.get("gpu", {})
            py = system.get("python_executable", "")
            torch_v = system.get("torch_version", "")
            monai_v = system.get("monai_version", "")
            total_segmentator_v = system.get("totalsegmentator_version", "")
            engine_v = system.get("engine_version", "")
            # engine_version is shown in the always-visible status line: it is the
            # only reliable way to tell whether the running service is the code
            # on disk, which is the usual reason a newly added model is missing
            # from the dropdown.
            expected_engine = _expected_engine_version()
            stale_engine = bool(engine_v) and bool(expected_engine) and engine_v != expected_engine
            status = (
                f"Service: {health.get('status', 'ok')} | engine={engine_v or 'unknown'} | "
                f"device={gpu.get('selected_device')} | cuda={gpu.get('cuda_available')} | "
                f"torch={torch_v or 'no'} | monai={monai_v or 'no'} | "
                f"TotalSegmentator={total_segmentator_v or 'no'} | models={len(models)}"
            )
            self.ai_status_label.setText(("STALE SERVICE - restart it | " if stale_engine else "") + status)
            try:
                self.ai_status_label.setStyleSheet(
                    "color: #f1c27d; font-size: 11px;" if stale_engine else "color: #9fb3c8; font-size: 11px;"
                )
            except Exception:
                pass
            if stale_engine:
                self._warn_stale_service(engine_v, expected_engine)
            previous_model = self.ai_model_combo.currentData()
            self.ai_model_combo.blockSignals(True)
            self.ai_model_combo.clear()
            for m in models:
                label = f"{m.get('name')} [{m.get('id')}]"
                if m.get("backend") == "vesselfm":
                    label += " (research-only / non-commercial)"
                elif m.get("backend") == "kipa22":
                    label += " (non-commercial research / rights confirmation required)"
                if not m.get('installed', False):
                    label += " (not installed)"
                requirements = m.get('input_requirements', {})
                if requirements.get('medview_inference_ready', True) is False:
                    label += " (download only)"
                elif requirements.get("medview_inference_status") == "adapter_available_unvalidated":
                    label += " (research / review required)"
                if m.get('loaded', False):
                    label += " (loaded)"
                self.ai_model_combo.addItem(label, m.get('id'))
                self.ai_model_combo.setItemData(
                    self.ai_model_combo.count() - 1,
                    m,
                    Qt.ItemDataRole.UserRole + 1,
                )
            selected = self.ai_model_combo.findData(previous_model)
            if selected >= 0:
                self.ai_model_combo.setCurrentIndex(selected)
            self.ai_model_combo.blockSignals(False)
            self._ai_update_model_controls(self.ai_model_combo.currentData())
            self._ai_log_msg(status)
            if py:
                self._ai_log_msg(f"AI service Python: {py}")
            models_dir = system.get('models_dir','')
            if models_dir:
                self._ai_log_msg(f"Models dir: {models_dir}")
            if engine_v:
                self._ai_log_msg(f"AI engine: {engine_v}")
            else:
                self._ai_log_msg("AI engine: (old service code detected - restart service with updated code)")
            if not gpu.get('cuda_available', False):
                self._ai_log_msg("CUDA is not available in the AI service environment. If you have an NVIDIA GPU, install the CUDA PyTorch wheel in .venv-ai and restart the service.")

        def failed(msg):
            self.ai_status_label.setText("Service: not connected")
            self._ai_log_msg(f"AI service not reachable: {msg}")
            self._ai_log_msg("Tip: click 'Start Service' (uses .venv-ai if present), or run manually: python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_load_selected_model(self):
        model_id = self.ai_model_combo.currentData()
        if not model_id:
            self._ai_log_msg("No model selected.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        self._ai_log_msg(f"Loading model {model_id}...")
        def work():
            return client.load_model(model_id)
        def done(result):
            self._ai_log_msg(f"Model load: {result}")
            self._ai_refresh()
        def failed(msg):
            self._ai_log_msg(f"Model load failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_install_selected_model(self):
        model_id = self.ai_model_combo.currentData()
        if not model_id:
            self._ai_log_msg("No model selected.")
            return
        model_info = self.ai_model_combo.currentData(Qt.ItemDataRole.UserRole + 1)
        if isinstance(model_info, dict) and model_info.get("backend") == "totalsegmentator":
            self._ai_log_msg(
                "TotalSegmentator is installed separately in the AI-service environment; "
                "see docs/AI_SERVICE.md. Its task weights download on first inference."
            )
            return
        backend = model_info.get("backend") if isinstance(model_info, dict) else None
        if not isinstance(model_info, dict) or not (
            model_info.get("bundle_id")
            or backend in {"nnunet_v2", "vesselfm", "kipa22", "rsuper", "swinunetr_v4"}
        ):
            self._ai_log_msg("The selected model does not have a downloadable checkpoint.")
            return
        license_accepted = False
        if backend == "vesselfm" and not model_info.get("license_accepted", False):
            answer = notifications.question(
                self,
                "VesselFM research license",
                "VesselFM is restricted to non-commercial research use. It must not be used for a "
                "commercial purpose or any purpose other than research, and all users must comply "
                "with the model license.\n\n"
                "The checkpoint is not clinically validated. Do not rely on its output for patient care. "
                "Dataset rights are separate from this model license.\n\n"
                "By continuing, you confirm that the intended use is non-commercial research and that "
                "you accept the VesselFM Research and Noncommercial Model License.\n\n"
                "License: https://huggingface.co/bwittmann/vesselFM/blob/60fe0454ab8718e766e96390e13f1a199b5f6148/LICENSE\n\n"
                "Download this checkpoint?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._ai_log_msg("VesselFM installation cancelled; research license was not accepted.")
                return
            license_accepted = True
        elif backend == "kipa22" and not model_info.get("license_accepted", False):
            answer = notifications.question(
                self,
                "KiPA22 research-use and rights confirmation",
                "The official KiPA22 challenge rules require agreement to the dataset's CC BY-NC-ND 3.0 "
                "terms and restrict use to non-commercial purposes. The public KiPA22 repository does "
                "not publish a separate license for its baseline code or checkpoint.\n\n"
                "Continue only if this is non-commercial research and you have independently confirmed "
                "that you have rights to use the official baseline code and weights. MedView's acknowledgment "
                "does not grant those rights. The checkpoint is unvalidated in MedView and not for clinical use.\n\n"
                "Challenge rules: https://kipa22.grand-challenge.org/rules-2/\n"
                "Dataset license: https://creativecommons.org/licenses/by-nc-nd/3.0/",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._ai_log_msg("KiPA22 installation cancelled; use-rights confirmation was not given.")
                return
            license_accepted = True
        elif backend == "rsuper" and not model_info.get("license_accepted", False):
            answer = notifications.question(
                self,
                "R-Super model license",
                "The Merlin-Cancer-Super checkpoint is licensed under CC BY-NC-ND 4.0. Use is limited "
                "to non-commercial purposes, and sharing adapted material is not permitted. This "
                "acknowledgment does not grant rights to the Merlin Plus training data or other datasets.\n\n"
                "The checkpoint and MedView inference adapter have not been clinically validated. "
                "R-Super requires CUDA and may require substantial GPU memory.\n\n"
                "By continuing, you confirm non-commercial use and accept the model license.\n\n"
                "Model and license: https://huggingface.co/AbdomenAtlas/Merlin-Cancer-Super\n"
                "Upstream terms: https://github.com/MrGiovanni/R-Super/blob/main/LICENSE\n\n"
                "Download this checkpoint and its official inference source?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._ai_log_msg("R-Super installation cancelled; license was not accepted.")
                return
            license_accepted = True
        elif backend == "swinunetr_v4" and not model_info.get("license_accepted", False):
            answer = notifications.question(
                self,
                "SwinUNETR V4 research-only medical disclaimer",
                "SwinUNETR V4 is a research prototype licensed under MIT with an upstream medical "
                "disclaimer. Use is limited to research, education, and development. It is not clinically "
                "validated and must not be used for diagnosis, treatment planning, surgical decisions, "
                "or any medical purpose on real patients.\n\n"
                "By continuing, you confirm this use restriction and accept the upstream terms.\n\n"
                "Model card: https://huggingface.co/Wafaamidouni/swinunetr-liver-tumor\n"
                "License and disclaimer: "
                "https://github.com/wafamidouni1/liver-tumor-segmentation/blob/"
                "660001559d071229a760c13c97d6766c1b7a0b8d/LICENSE\n\n"
                "Download the SwinUNETR V4 checkpoint?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._ai_log_msg("SwinUNETR V4 installation cancelled; research-only terms were not accepted.")
                return
            license_accepted = True
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        if self._ai_install_active:
            self._ai_log_msg("A model download is already in progress.")
            return
        self._ai_install_active = True
        self.btn_ai_install.setEnabled(False)
        self.ai_install_progress.setRange(0, 0)
        self.ai_install_progress.setFormat(f"Downloading {model_id}…")
        self._ai_log_msg(
            f"Downloading {model_id}; progress is indeterminate and may take several minutes."
            + (
                " The nnU-Net checkpoint is several hundred MB."
                if backend == "nnunet_v2"
                else " The VesselFM checkpoint is about 126 MB."
                if backend == "vesselfm"
                else " The KiPA22 code and checkpoint total about 26 MB."
                if backend == "kipa22"
                else " The R-Super checkpoint is about 303 MB, plus its official inference source."
                if backend == "rsuper"
                else " The SwinUNETR V4 checkpoint is about 256 MB."
                if backend == "swinunetr_v4"
                else ""
            )
        )
        def work():
            if backend in {"vesselfm", "kipa22", "rsuper", "swinunetr_v4"}:
                return client.install_model(model_id, license_accepted=license_accepted)
            return client.install_model(model_id)
        def done(result):
            self._ai_install_active = False
            self.ai_install_progress.setRange(0, 100)
            self.ai_install_progress.setValue(100)
            self.ai_install_progress.setFormat("Download complete")
            requirements = result.get("input_requirements", {})
            if requirements.get("medview_inference_ready", True) is False:
                self._ai_log_msg(f"Downloaded {model_id}. Inference integration is not yet available.")
            else:
                self._ai_log_msg(f"Downloaded {model_id}. Select Run AI Segmentation to use it.")
            self._ai_refresh()
        def failed(msg):
            self._ai_install_active = False
            self.ai_install_progress.setRange(0, 100)
            self.ai_install_progress.setValue(0)
            self.ai_install_progress.setFormat("Download failed")
            self._ai_update_model_controls(self.ai_model_combo.currentData())
            self._ai_log_msg(f"Model install failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_run_segmentation(self):
        if self.volume is None:
            notifications.information(self, "No volume", "Load a multi-slice series before running AI segmentation.")
            return
        volume_snapshot = np.asarray(self.volume)
        if volume_snapshot.ndim != 3 or volume_snapshot.shape[0] < 2:
            notifications.information(self, "3D volume required", "AI segmentation requires a volume with at least two slices.")
            return
        model_id = self.ai_model_combo.currentData()
        model_info = self.ai_model_combo.currentData(Qt.ItemDataRole.UserRole + 1)
        if not model_id:
            # allow pipeline test fallback
            model_id = "pipeline_test_threshold"
        elif isinstance(model_info, dict) and model_info.get("backend") in {"monai_bundle", "totalsegmentator", "nnunet_v2", "vesselfm", "kipa22", "rsuper", "swinunetr_v4"} and not model_info.get("installed", False):
            if model_info.get("backend") == "totalsegmentator":
                detail = "Install TotalSegmentator in the AI-service environment, then restart the service."
            elif model_info.get("backend") == "nnunet_v2":
                detail = (
                    "Select this model and use Install to download its published nnU-Net checkpoint "
                    "into the AI service models directory."
                )
            elif model_info.get("backend") == "vesselfm":
                detail = "Select VesselFM and use Install to accept its research-only license and download the checkpoint."
            elif model_info.get("backend") == "kipa22":
                detail = "Select KiPA22 and use Install to confirm research-use terms and artifact rights, then download its baseline."
            elif model_info.get("backend") == "rsuper":
                detail = "Select R-Super and use Install to accept its non-commercial license and download the checkpoint and inference source."
            elif model_info.get("backend") == "swinunetr_v4":
                detail = "Select SwinUNETR V4 and use Install to accept its research-only medical disclaimer and download the checkpoint."
            else:
                detail = f"Install the MONAI bundle '{model_info.get('bundle_id')}' first."
            notifications.information(self, "Model not installed", detail)
            return
        if isinstance(model_info, dict):
            if model_info.get("backend") == "vesselfm" and not model_info.get("license_accepted", False):
                notifications.information(
                    self,
                    "VesselFM license not accepted",
                    "Use Install and accept the research-only, non-commercial model license before running inference.",
                )
                return
            if model_info.get("backend") == "kipa22" and not model_info.get("license_accepted", False):
                notifications.information(
                    self,
                    "KiPA22 rights not confirmed",
                    "Use Install to confirm non-commercial research use and that you have rights to the official KiPA22 baseline artifacts.",
                )
                return
            if model_info.get("backend") == "rsuper" and not model_info.get("license_accepted", False):
                notifications.information(
                    self,
                    "R-Super license not accepted",
                    "Use Install and accept the CC BY-NC-ND 4.0 non-commercial model license before running inference.",
                )
                return
            if model_info.get("backend") == "swinunetr_v4" and not model_info.get("license_accepted", False):
                notifications.information(
                    self,
                    "SwinUNETR V4 terms not accepted",
                    "Use Install and accept the upstream research-only medical disclaimer before running inference.",
                )
                return
            requirements = model_info.get("input_requirements", {})
            if requirements.get("medview_inference_ready") is False:
                if model_id == "vista3d":
                    title = "VISTA-3D prompt integration unavailable"
                    detail = (
                        "The VISTA-3D bundle may be downloaded, but MedView does not yet provide its required "
                        "interactive point/region and target-anatomy inputs. CUDA availability cannot enable it. "
                        "Choose one of the five experimental single-volume CT bundles for testing, or use a supported model."
                    )
                elif model_id == "brats_mri_segmentation":
                    title = "BraTS multi-sequence integration unavailable"
                    detail = "This bundle requires four co-registered MRI sequences; the current MedView run form accepts one volume."
                else:
                    title = "Model not yet supported"
                    detail = "This model can be downloaded, but inference is not enabled."
                notifications.information(self, title, detail)
                return
            if requirements.get("medview_inference_status") == "adapter_available_unvalidated":
                self._ai_log_msg(
                    "WARNING: This model's MedView adapter has not been independently validated; "
                    "review the labels and spatial alignment carefully."
                )
        device = self.ai_device_combo.currentText() if hasattr(self, 'ai_device_combo') else "auto"
        parameters = {}
        if str(model_id).startswith("totalsegmentator_"):
            parameters["fast"] = bool(self.ai_fast_checkbox.isChecked())

        try:
            client = self._ai_ensure_client()
        except Exception as e:
            notifications.warning(self, "AI service", str(e))
            return

        # Snapshot data on the GUI thread; use the exact filtered/sorted image
        # sequence that produced the volume so its manifest provenance is aligned.
        volume = volume_snapshot
        volume_images = getattr(self, '_source_images', None) or self.images
        images = list(volume_images) if volume_images is not None else []
        geometry = getattr(self, 'geometry', None)

        self._ai_log_msg(f"Preparing volume for AI (model={model_id})...")
        self.ai_progress.setRange(0, 0)  # indeterminate while exporting/submitting
        self.btn_ai_run.setEnabled(False)
        self.btn_ai_import.setEnabled(False)
        self._ai_last_result = None
        self._ai_last_result_model_id = None
        self._ai_last_result_job_id = None
        _requirements = model_info.get("input_requirements", {}) if isinstance(model_info, dict) else {}
        self._ai_last_result_pipeline = str((_requirements or {}).get("medview_pipeline") or "")

        def work():
            import tempfile

            from ..ai.volume_export import export_volume_for_ai
            out_dir = Path(tempfile.mkdtemp(prefix="medview_ai_"))
            try:
                export = export_volume_for_ai(volume, images, geometry, out_dir)
                payload = {
                    "model_id": model_id,
                    "input_path": export["input_path"],
                    "geometry": export["geometry"],
                    "device": device,
                    "parameters": parameters,
                }
                result = client.submit_job(payload)
            except Exception:
                # Export/submit failed: the temp copy of the volume must not linger.
                _remove_temp_dir(out_dir)
                raise
            return {"submit": result, "temp_dir": str(out_dir)}

        def done(result):
            self.ai_progress.setRange(0, 100)
            self.ai_progress.setValue(0)
            submitted = result.get("submit", result) if isinstance(result, dict) else result
            temp_dir = result.get("temp_dir") if isinstance(result, dict) else None
            job_id = submitted.get("job_id")
            if temp_dir and job_id:
                # Remember the export dir for cleanup when the job finishes.
                self._ai_temp_dirs[str(job_id)] = str(temp_dir)
            elif temp_dir:
                _remove_temp_dir(temp_dir)
            self._ai_job_id = job_id
            self._ai_job_model_id = model_id
            self._ai_last_result = None
            try:
                self.btn_ai_import.setEnabled(False)
            except Exception:
                pass
            self.ai_job_label.setText(f"Job: {job_id} (queued) | model={model_id}")
            self._ai_log_msg(f"Job submitted: {job_id} (model={model_id})")
            # Keep Run disabled until job completes/fails/cancels.
            self._ai_poll_timer.start()

        def failed(msg):
            self.ai_progress.setRange(0, 100)
            self.ai_progress.setValue(0)
            self.btn_ai_run.setEnabled(True)
            self._ai_log_msg(f"Job submission failed: {msg}")
            notifications.warning(self, "AI job failed", msg)

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _poll_ai_job(self):
        job_id = getattr(self, '_ai_job_id', None)
        if not job_id:
            self._ai_poll_timer.stop()
            return
        if getattr(self, '_ai_poll_inflight', False):
            return
        try:
            client = self._ai_ensure_client()
        except Exception:
            return
        self._ai_poll_inflight = True

        def work():
            return client.get_job(job_id)

        def done(job):
            self._ai_poll_inflight = False
            # Ignore stale poll responses from an old job.
            if getattr(self, '_ai_job_id', None) != job_id:
                return
            status = job.get("status")
            progress = float(job.get("progress", 0.0) or 0.0)
            msg = job.get("message", "")
            self.ai_progress.setValue(int(progress * 100))
            model_id = getattr(self, '_ai_job_model_id', None)
            self.ai_job_label.setText(f"Job: {job_id} | {status} | {int(progress*100)}% | model={model_id or '-'} | {msg}")
            if status in {"completed", "failed", "cancelled"}:
                self._ai_poll_timer.stop()
                self.btn_ai_run.setEnabled(True)
                # Job is terminal: the service no longer needs the exported input
                # volume, so the temp copy (patient data) is deleted now.
                self._cleanup_ai_temp_dir(job_id)
                if status == "completed":
                    self.ai_progress.setValue(100)
                    self._ai_log_msg(f"Job completed: {job_id} (model={model_id or '-'})")
                    self._ai_fetch_result(job_id)
                else:
                    self._ai_log_msg(f"Job {status}: {job.get('error') or msg}")
                    if status == "failed":
                        notifications.warning(self, "AI job failed", str(job.get("error") or msg))

        def failed(msg):
            self._ai_poll_inflight = False
            self._ai_log_msg(f"Job poll error: {msg}")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_fetch_result(self, job_id: str):
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return

        def work():
            return client.get_result(job_id)

        def done(result):
            # Ignore stale results from an older job.
            if getattr(self, '_ai_job_id', None) != job_id:
                self._ai_log_msg(f"Ignoring stale result for old job {job_id}")
                return
            self._ai_last_result = result
            self._ai_last_result_job_id = job_id
            self._ai_last_result_model_id = getattr(self, '_ai_job_model_id', None)
            mask_path = result.get("mask_path")
            if mask_path:
                self.btn_ai_import.setEnabled(True)
                self._ai_log_msg(f"Result ready: {mask_path} (model={self._ai_last_result_model_id or '-'})")
                self.ai_job_label.setText(f"Job: {job_id} | completed | result ready | model={self._ai_last_result_model_id or '-'}")
            else:
                self._ai_log_msg("Job completed but no mask path returned.")

        def failed(msg):
            self._ai_log_msg(f"Result fetch failed: {msg}")

        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_cancel_job(self):
        job_id = getattr(self, '_ai_job_id', None)
        if not job_id:
            self._ai_log_msg("No active AI job.")
            return
        try:
            client = self._ai_ensure_client()
        except Exception as e:
            self._ai_log_msg(str(e))
            return
        def work():
            return client.cancel_job(job_id)
        def done(result):
            self._ai_log_msg(f"Cancel requested: {result}")
        def failed(msg):
            self._ai_log_msg(f"Cancel failed: {msg}")
        self._run_ai_call(work, on_done=done, on_error=failed)

    def _ai_import_result(self):
        result = getattr(self, "_ai_last_result", None)
        if not result:
            notifications.information(self, "No AI result", "No AI result to import yet.")
            return
        mask_path = result.get("mask_path")
        if not mask_path or not Path(mask_path).exists():
            notifications.warning(self, "Missing mask", f"Mask file not found:\n{mask_path}")
            return

        path = Path(mask_path)
        model_ref = self.seg_model
        volume_ref = self.volume
        mask_ref = self.mask
        labels_ref = model_ref.labels if model_ref is not None else None
        revision = self._segmentation_revision
        expected_shape = tuple(volume_ref.shape) if volume_ref is not None else None

        def load_and_validate(progress=None):
            if progress:
                progress(0, 0, "Loading AI mask and validating labels...")
            if path.suffix.lower() == ".npz":
                try:
                    with np.load(str(path), allow_pickle=False) as data:
                        if not data.files:
                            raise ValueError("NPZ archive contains no arrays")
                        key = "volume" if "volume" in data.files else data.files[0]
                        source = np.asarray(data[key])
                except ValueError as exc:
                    raise ValueError(
                        f"Mask file {path.name} contains invalid or pickled/object data "
                        f"and was refused for safety: {exc}"
                    ) from exc
            else:
                source = None
                try:
                    import SimpleITK as sitk
                    source = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
                except Exception:
                    pass
                if source is None:
                    try:
                        import nibabel as nib
                        array = np.asarray(nib.load(str(path)).get_fdata())
                        source = np.transpose(array, (2, 1, 0)) if array.ndim == 3 else array
                    except Exception as exc:
                        raise RuntimeError(f"Cannot load mask file: {exc}") from exc
            source = np.asarray(source)
            if source.ndim != 3:
                raise ValueError(f"Expected 3D mask, got shape {source.shape}")
            if expected_shape is not None and source.shape != expected_shape:
                raise ValueError(
                    f"Mask shape {source.shape} does not match volume shape {expected_shape}."
                )
            if source.size == 0 or source.dtype.kind not in "biuf":
                raise ValueError(
                    f"AI result must be a non-empty real numeric label mask, got dtype={source.dtype}"
                )

            canonical = np.empty(source.shape, dtype=np.uint8)
            elements = max(1, (8 * 1024 * 1024) // max(1, int(source.dtype.itemsize)))
            total = max(1, (int(source.size) + elements - 1) // elements)
            present = set()
            for index, start in enumerate(range(0, int(source.size), elements), start=1):
                stop = min(int(source.size), start + elements)
                values = source.flat[start:stop]
                if source.dtype.kind == "f":
                    if not np.isfinite(values).all():
                        raise ValueError("AI result contains non-finite mask values")
                    rounded = np.rint(values)
                    if not np.allclose(values, rounded, rtol=0.0, atol=1e-4):
                        raise ValueError(
                            "AI result contains non-integer labels; refusing to round a continuous mask"
                        )
                    values = rounded
                if values.size:
                    min_label, max_label = int(np.min(values)), int(np.max(values))
                    if min_label < 0 or max_label > 255:
                        raise ValueError(
                            f"AI label IDs must be within the supported range 0–255 "
                            f"(got {min_label}–{max_label})"
                        )
                block = np.asarray(values, dtype=np.uint8)
                canonical.flat[start:stop] = block
                present.update(int(value) for value in np.unique(block) if int(value) != 0)
                if progress:
                    progress(index, total, f"Validating AI label slice data ({index}/{total})...")
            existing = 0
            existing_ref = labels_ref if labels_ref is not None else mask_ref
            if existing_ref is not None:
                elements_current = max(
                    1, (8 * 1024 * 1024) // max(1, int(existing_ref.dtype.itemsize))
                )
                for start in range(0, int(existing_ref.size), elements_current):
                    stop = min(int(existing_ref.size), start + elements_current)
                    existing += int(np.count_nonzero(existing_ref.flat[start:stop]))
            return {
                "mask": canonical,
                "source_label_ids": tuple(sorted(present)),
                "existing": existing,
            }

        try:
            loaded = self._run_array_task_sync(
                "Load AI Mask", "Reading and validating AI segmentation off the UI thread...",
                load_and_validate, cancellable=True,
            )
        except Exception as exc:
            notifications.warning(self, "Import failed", str(exc))
            self._ai_log_msg(f"Import failed: {exc}")
            return
        if loaded is None:
            self.status.setText("AI mask loading cancelled.")
            return

        def state_is_current():
            return (
                self._segmentation_revision == revision
                and self.seg_model is model_ref
                and self.volume is volume_ref
                and self.mask is mask_ref
                and (model_ref is None or model_ref.labels is labels_ref)
            )

        if not state_is_current():
            self.status.setText("Segmentation changed while loading the AI mask; please retry.")
            return
        source_label_ids = list(loaded["source_label_ids"])
        if not source_label_ids:
            notifications.warning(
                self, "Empty mask",
                "The AI result contains no labeled voxels. The current segmentation was left unchanged.",
            )
            return
        existing = int(loaded["existing"])
        result_model = getattr(self, "_ai_last_result_model_id", None) or result.get("model_id") or ""
        result_job = getattr(self, "_ai_last_result_job_id", None) or ""
        message = "Add this AI result as new segment(s), preserving existing labels?"
        if result_model:
            message = (
                f"Add the AI result from '{result_model}' as new segment(s), "
                "preserving existing labels?"
            )
        if existing > 0:
            message += (
                f"\n\nThe current segmentation has {existing} labeled voxels."
                "\nYes: add new segments. No: clear and replace the current segmentation. "
                "Cancel: do nothing."
            )
        if result_job:
            message += f"\n\nJob: {result_job}"
        confirmed = notifications.question(
            self, "Import AI mask", message,
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if confirmed not in {
            QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.No,
        }:
            return
        add_to_existing = confirmed == QMessageBox.StandardButton.Yes
        if not state_is_current():
            self.status.setText("Segmentation changed during AI import confirmation; please retry.")
            return
        history_snapshot = self._capture_edit_history(full=True)
        if history_snapshot is None or history_snapshot.get("_revision") != revision:
            self.status.setText("Segmentation changed while preparing undo; AI import was not started.")
            return

        model_dtype = labels_ref.dtype if labels_ref is not None else np.dtype(np.uint8)
        source_mask = loaded["mask"]
        label_names = {}
        for key, value in (result.get("labels") or {}).items():
            try:
                label_id = int(key)
                if label_id > 0 and str(value).strip():
                    label_names[label_id] = str(value).strip()
            except (TypeError, ValueError):
                continue

        def prepare_result(progress=None):
            label_ids = tuple(source_label_ids)
            model_labels = None
            label_mapping = {label: label for label in label_ids}
            overlap_count = 0
            added_voxel_count = 0
            if model_ref is not None:
                model_labels = np.array(labels_ref, copy=True)
                if add_to_existing:
                    occupied = set()
                    existing_flat = labels_ref.flat
                    elements = max(1, (8 * 1024 * 1024) // max(1, int(labels_ref.dtype.itemsize)))
                    for start in range(0, int(labels_ref.size), elements):
                        stop = min(int(labels_ref.size), start + elements)
                        occupied.update(
                            int(value) for value in np.unique(existing_flat[start:stop]) if int(value) != 0
                        )
                    available = []
                    for label in range(1, 256):
                        if label in occupied:
                            continue
                        segment = model_ref.segments.get(label)
                        if segment is None:
                            available.append(label)
                            continue
                        if (
                            str(getattr(segment, "name", "")).strip() in {"", f"Segment {label}"}
                            and not getattr(segment, "provenance", {})
                            and str(getattr(segment, "algorithm_type", "MANUAL")) == "MANUAL"
                            and not bool(getattr(segment, "locked", False))
                        ):
                            available.append(label)
                    if len(available) < len(label_ids):
                        raise ValueError(
                            "Cannot add this AI result: the segmentation already uses all "
                            "255 available label IDs. Replace or remove a segment first."
                        )
                    label_mapping = {
                        source_label: available[index]
                        for index, source_label in enumerate(label_ids)
                    }
                    label_lookup = np.zeros(256, dtype=model_dtype)
                    for source_label, target_label in label_mapping.items():
                        label_lookup[source_label] = target_label
                    added_by_label = {label: 0 for label in label_ids}
                    labels_flat = model_labels.flat
                    source_flat = source_mask.flat
                    for start in range(0, int(model_labels.size), elements):
                        stop = min(int(model_labels.size), start + elements)
                        labels_block = labels_flat[start:stop]
                        source_block = source_flat[start:stop]
                        incoming = source_block > 0
                        occupied_block = labels_block != 0
                        overlap_count += int(np.count_nonzero(incoming & occupied_block))
                        writable = incoming & ~occupied_block
                        new_values = source_block[writable]
                        counts = np.bincount(new_values, minlength=256)
                        for source_label in label_ids:
                            added_by_label[source_label] += int(counts[source_label])
                        labels_block[writable] = label_lookup[new_values]
                        labels_flat[start:stop] = labels_block
                    label_mapping = {
                        source_label: target_label
                        for source_label, target_label in label_mapping.items()
                        if added_by_label[source_label] > 0
                    }
                    added_voxel_count = sum(added_by_label.values())
                    if label_mapping:
                        active = int(next(iter(label_mapping.values())))
                    else:
                        active = int(getattr(model_ref, "active_label", 1))
                else:
                    model_labels = source_mask.astype(model_dtype, copy=True)
                    active = int(label_ids[0])
                    added_voxel_count = int(np.count_nonzero(source_mask))
                display_mask = _label_mask_background(
                    model_labels, active, progress, description="AI active segment"
                )
            else:
                active = 1
                display_mask = (source_mask > 0).astype(np.uint8)
            if progress:
                progress(1, 1, "AI mask ready to install.")
            return {
                "display_mask": display_mask,
                "model_labels": model_labels,
                "active": active,
                "label_mapping": label_mapping,
                "overlap_count": overlap_count,
                "added_voxel_count": added_voxel_count,
            }

        try:
            prepared = self._run_array_task_sync(
                "Prepare AI Import", "Preparing AI segmentation off the UI thread...",
                prepare_result, cancellable=True,
            )
        except Exception as exc:
            notifications.warning(self, "Import failed", str(exc))
            return
        if prepared is None:
            self.status.setText("AI mask import cancelled.")
            return
        if not state_is_current():
            self.status.setText("Segmentation changed during AI import; no data was installed.")
            return
        if add_to_existing and model_ref is not None and not prepared["label_mapping"]:
            self.status.setText(
                "The AI result fully overlaps existing segments; no new segment was added."
            )
            return

        try:
            self.mask = prepared["display_mask"]
            if model_ref is not None:
                model_ref.set_labels(prepared["model_labels"], copy_data=False)
                model_ref.active_label = int(prepared["active"])
                from ..segmentation_model import SegmentDef
                palette = [
                    "#00ff66", "#ff4444", "#44aaff", "#ffcc00", "#ff66ff", "#00ffff",
                    "#ffaa44", "#88ff00", "#ff8844", "#99ddff", "#cc88ff", "#66ffcc",
                ]
                ai_segment_ids = list(prepared["label_mapping"].values())
                for source_label, label_id in prepared["label_mapping"].items():
                    segment = model_ref.segments.get(label_id)
                    if segment is None:
                        segment = SegmentDef(
                            label=label_id,
                            name=f"Segment {label_id}",
                            color=palette[(label_id - 1) % len(palette)],
                        )
                        model_ref.segments[label_id] = segment
                    name = label_names.get(source_label)
                    if name:
                        segment.name = name
                self._sync_segment_combo()
                self._sync_segment_style_fields()
                self._sync_segment_table()
            else:
                ai_segment_ids = []
            try:
                if hasattr(self, "opacity_slider") and self.opacity_slider.value() < 15:
                    self.opacity_slider.setValue(35)
            except Exception:
                pass

            self._refresh_all()
            self._update_stats()
            self.maskChanged.emit(self.mask)
            self._record_history_snapshot(history_snapshot)
            summary = self._run_array_task_sync(
                "Summarize AI Mask", "Summarizing imported segmentation off the UI thread...",
                lambda progress=None: _summarize_label_volume_background(self.mask, progress),
            )
            if summary is None:
                summary = {"count": 0, "labels": (), "centroid_zyx": None}
            nvox = int(summary["count"])
            lbls = list(summary["labels"])
            centroid = summary["centroid_zyx"]
            if model_ref is not None:
                self._mark_segments_ai(
                    ai_segment_ids,
                    job_id=str(result_job or result.get("job_id") or ""),
                    model_id=str(result_model or ""),
                    model_hash=str(result.get("model_hash") or ""),
                    present_labels=ai_segment_ids,
                )
            if nvox > 0 and centroid is not None:
                zc, yc, xc = centroid
                self.axial.slider.setValue(zc)
                self.coronal.slider.setValue(yc)
                self.sagittal.slider.setValue(xc)
            if nvox == 0:
                self._ai_log_msg("AI mask imported but it is EMPTY (0 voxels). Check model/output/logs.")
                notifications.warning(
                    self, "Empty mask",
                    "The AI result was imported but contains 0 labeled voxels. No overlay will be visible.\n\n"
                    "Possible causes: wrong model for this image, model not installed/loaded, or the inference failed to produce a segmentation.",
                )
            else:
                self._ai_log_msg(
                    f"AI mask imported ({nvox} voxels, labels={lbls}). "
                    "View jumped to mask centroid. You can edit/refine it manually."
                )
                overlap_count = int(prepared["overlap_count"])
                overlap_note = (
                    f"; preserved {overlap_count} overlapping voxels from existing segments"
                    if overlap_count else ""
                )
                if add_to_existing:
                    self.status.setText(
                        f"AI segmentation added: {prepared['added_voxel_count']} voxels in "
                        f"{len(ai_segment_ids)} segment(s); active segment has {nvox} voxels"
                        f" (labels {lbls}){overlap_note}"
                    )
                else:
                    self.status.setText(
                        f"AI segmentation replaced: {nvox} active-segment voxels "
                        f"(labels {lbls}){overlap_note}"
                    )
            self._refresh_hover_tooltips()
            if nvox > 0:
                self._offer_tumor_3d(ai_segment_ids)
        except Exception as exc:
            notifications.warning(self, "Import failed", str(exc))
            self._ai_log_msg(f"Import failed: {exc}")

    def _offer_tumor_3d(self, segment_ids) -> None:
        """Offer the tumour 3D render after a registered tumor-model import.

        Only runs for models whose registry entry declares a tumour pipeline, so
        ordinary organ segmentations keep their existing flow. The render itself
        reuses the existing 3D surface preview; nothing here is a separate mesh
        pipeline.
        """
        if str(getattr(self, "_ai_last_result_pipeline", "") or "") not in {
            "renal_mass_tumor",
            "lits_liver_tumor",
            "r_super_multiorgan_tumor",
            "swinunetr_v4_liver_tumor",
        }:
            return
        if self.seg_model is None or self.geometry is None:
            return
        import re as _re

        tumor_pattern = _re.compile(r"tumou?r|mass|lesion", _re.IGNORECASE)
        named = []
        for label in list(segment_ids or []):
            segment = self.seg_model.segments.get(int(label))
            if segment is not None and tumor_pattern.search(str(getattr(segment, "name", "") or "")):
                named.append(int(label))
        if not named:
            # No tumour-looking name: render everything the model produced.
            named = [int(label) for label in (segment_ids or [])]
        if not named:
            return
        try:
            answer = notifications.question(
                self,
                "Tumor 3D view",
                "Segmentation imported. Render the tumor label volume as a 3D surface now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
        except Exception:
            return
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            if len(named) == 1:
                self._open_threejs_preview(segment_label=named[0])
            else:
                self._open_threejs_preview(include_all=True)
        except Exception as exc:
            self._ai_log_msg(f"3D tumor view failed: {exc}")

    def _active_overlay_rgb(self) -> tuple[int, int, int]:
        # Default cyan
        r, g, b = 40, 140, 255
        try:
            if self.seg_model is not None:
                seg = self.seg_model.segments.get(self.seg_model.active_label)
                if seg and seg.color:
                    c = seg.color.lstrip('#')
                    if len(c) == 6:
                        r = int(c[0:2], 16)
                        g = int(c[2:4], 16)
                        b = int(c[4:6], 16)
        except Exception:
            pass
        return r, g, b

    def _compose(self, base_slice: np.ndarray, mask_slice: Optional[np.ndarray], alpha: float) -> QImage:
        try:
            display_options = self._display_render_options()
        except AttributeError:
            display_options = {"invert": bool(getattr(self, "_invert", False))}
        gray = _normalize_to_u8(base_slice, self._wc, self._ww, **display_options)
        h, w = gray.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = gray
        rgba[..., 1] = gray
        rgba[..., 2] = gray
        rgba[..., 3] = 255
        if mask_slice is not None and alpha > 0:
            m = mask_slice > 0
            if m.any():
                or_, og, ob = self._active_overlay_rgb()
                rgba[..., 0][m] = (rgba[..., 0][m] * (1 - alpha) + or_ * alpha).astype(np.uint8)
                rgba[..., 1][m] = (rgba[..., 1][m] * (1 - alpha) + og * alpha).astype(np.uint8)
                rgba[..., 2][m] = (rgba[..., 2][m] * (1 - alpha) + ob * alpha).astype(np.uint8)
        qimg = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888)
        return qimg.copy()

    def _scale_image(self, img: QImage, scale_x: float, scale_y: float) -> QImage:
        if scale_x <= 0 or scale_y <= 0:
            return img
        base = min(scale_x, scale_y)
        sx = max(0.2, min(10.0, scale_x / base))
        sy = max(0.2, min(10.0, scale_y / base))
        new_w = max(1, int(round(img.width() * sx)))
        new_h = max(1, int(round(img.height() * sy)))
        if new_w == img.width() and new_h == img.height():
            return img
        return img.scaled(new_w, new_h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
