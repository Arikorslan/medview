"""Human body localizer widget.

Shows a stylized human figure (front + side) with the scanned body region
highlighted and an indicator for the current slice position within the series.
Designed as a practical CT/MRI scout/localizer reference.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QLinearGradient, QFont, QPainterPath
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy, QComboBox, QCheckBox,
)


# Region bounds as fractions of body height (0 = top of head, 1 = feet)
REGION_BOUNDS = {
    "Auto": None,
    "Whole Body": (0.02, 0.97),
    "Head / Brain": (0.02, 0.16),
    "Head + Neck": (0.02, 0.22),
    "Neck": (0.14, 0.22),
    "C-Spine": (0.14, 0.28),
    "Chest / Thorax": (0.20, 0.40),
    "Heart / Cardiac": (0.24, 0.38),
    "Abdomen": (0.38, 0.52),
    "Abdomen + Pelvis": (0.38, 0.62),
    "Chest + Abdomen + Pelvis": (0.20, 0.62),
    "Pelvis": (0.50, 0.64),
    "Spine": (0.14, 0.62),
    "Lower Extremity": (0.60, 0.97),
    "Upper Extremity": (0.20, 0.55),
}

# Detection keywords -> region name
_DETECT = [
    (["whole body", "wholebody"], "Whole Body"),
    (["brain", "head", "skull", "cranial"], "Head / Brain"),
    (["c-spine", "cspine", "cervical spine"], "C-Spine"),
    (["neck"], "Head + Neck"),
    (["cardiac", "heart", "coronary", "cta heart"], "Heart / Cardiac"),
    (["chest", "thorax", "thoracic", "lung", "pulmonary"], "Chest / Thorax"),
    (["abdomen pelvis", "abd/pel", "abd pel", "abdominopelvic"], "Abdomen + Pelvis"),
    (["abdomen", "abdominal", "liver", "kidney", "renal", "pancrea"], "Abdomen"),
    (["pelvis", "pelvic", "hip", "prostate", "bladder"], "Pelvis"),
    (["spine", "lumbar", "thoracolumbar"], "Spine"),
    (["cap ", " chest abd", "chest/abd"], "Chest + Abdomen + Pelvis"),
]


def _detect_region_name(text: str) -> Optional[str]:
    if not text:
        return None
    t = " " + text.lower() + " "
    # explicit CAP patterns
    if ("chest" in t and "abd" in t and "pelv" in t) or ("cap" in t and ("abd" in t or "pelv" in t or "chest" in t)):
        return "Chest + Abdomen + Pelvis"
    if "abd" in t and "pelv" in t:
        return "Abdomen + Pelvis"
    for keys, name in _DETECT:
        for k in keys:
            if k in t:
                return name
    # fallback abbreviations
    if "abd" in t:
        return "Abdomen"
    if "pelv" in t:
        return "Pelvis"
    if "thor" in t:
        return "Chest / Thorax"
    return None


class BodyLocalizerWidget(QWidget):
    """Stylized human figure with scan region + slice level indicator."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._region_name: str = "Auto"
        self._detected_region_name: Optional[str] = None
        self._region: Optional[tuple[float, float]] = None
        self._slice_fraction: Optional[float] = None  # 0..1 (0=top of region, 1=bottom)
        self._label: str = "No scan loaded"
        self._modality: str = ""
        self._slice_index: int = 0
        self._slice_count: int = 1
        self.setMinimumHeight(320)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("Body Localizer")
        self.title.setStyleSheet("font-weight: 700; font-size: 12px;")
        title_row.addWidget(self.title)
        title_row.addStretch(1)
        layout.addLayout(title_row)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        controls.addWidget(QLabel("Region:"))
        self.region_combo = QComboBox()
        self.region_combo.addItems(list(REGION_BOUNDS.keys()))
        self.region_combo.currentTextChanged.connect(self._on_region_changed)
        controls.addWidget(self.region_combo, 1)
        layout.addLayout(controls)

        self.chk_invert = QCheckBox("Invert slice direction (H↔F)")
        self.chk_invert.setToolTip("Flip the slice marker direction if it moves the wrong way for this series.")
        self.chk_invert.toggled.connect(lambda _v: self.update())
        layout.addWidget(self.chk_invert)

        layout.addStretch(1)

        self.info = QLabel("Load a series to see scan level")
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info.setStyleSheet("color: #9fb3c8; font-size: 11px;")
        layout.addWidget(self.info)
        self._theme = "dark"

    def apply_theme(self, theme: str) -> None:
        self._theme = "light" if str(theme).lower() == "light" else "dark"
        muted = "#9fb3c8" if self._theme == "dark" else "#5f6f82"
        try:
            self.info.setStyleSheet(f"color: {muted}; font-size: 11px; background: transparent;")
        except Exception:
            pass

    def _on_region_changed(self, name: str) -> None:
        self._region_name = name
        self._resolve_region()
        self.update()

    def _resolve_region(self) -> None:
        name = self._region_name
        if name == "Auto":
            det = self._detected_region_name
            if det and det in REGION_BOUNDS:
                self._region = REGION_BOUNDS[det]
            else:
                self._region = (0.10, 0.90)  # generic fallback
        else:
            self._region = REGION_BOUNDS.get(name)

    def set_scan(self, *, body_part: str = "", description: str = "", modality: str = "",
                 slice_index: int = 0, slice_count: int = 1,
                 z_positions: Optional[list[float]] = None) -> None:
        text = " ".join([body_part or "", description or ""]).strip()
        detected = _detect_region_name(text)
        self._detected_region_name = detected
        self._modality = modality or ""
        self._slice_index = slice_index
        self._slice_count = max(1, slice_count)

        # Compute fraction (0 = superior/top of region, 1 = inferior/bottom)
        if slice_count > 1:
            frac = slice_index / max(1, slice_count - 1)
        else:
            frac = 0.5

        # Use actual Z positions when available to determine superior->inferior direction.
        # DICOM convention: patient Z increases toward head (superior) in most cases.
        if z_positions and len(z_positions) >= 2:
            z0 = z_positions[0]
            z1 = z_positions[-1]
            if abs(z1 - z0) > 1e-6:
                # If z decreases along the series, index 0 is more superior -> fraction is already top->bottom
                # If z increases along the series, index 0 is more inferior -> invert
                if z1 > z0:
                    frac = 1.0 - frac
        # Manual override
        # (applied in paint via checkbox state)

        self._slice_fraction = max(0.0, min(1.0, frac))
        self._resolve_region()

        region_label = self._detected_region_name or (body_part.strip() if body_part.strip() else "Auto")
        if self._region_name != "Auto":
            region_label = self._region_name
        self._label = f"{modality}  {region_label}" if modality else region_label
        if slice_count > 1:
            self.info.setText(f"{self._label}\nSlice {slice_index + 1} / {slice_count}")
        else:
            self.info.setText(f"{self._label}\nSingle image")
        self.update()

    def clear_scan(self) -> None:
        self._region = None
        self._slice_fraction = None
        self._detected_region_name = None
        self._label = "No scan loaded"
        self.info.setText("Load a series to see scan level")
        self.update()

    def _effective_fraction(self) -> Optional[float]:
        if self._slice_fraction is None:
            return None
        frac = self._slice_fraction
        if self.chk_invert.isChecked():
            frac = 1.0 - frac
        return max(0.0, min(1.0, frac))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # drawing area (leave room for controls at top and info at bottom)
        top_reserved = 78
        bottom_reserved = 52
        full = self.rect().adjusted(8, top_reserved, -8, -bottom_reserved)
        if full.width() < 120 or full.height() < 180:
            p.end()
            return

        # Two figures: front and side
        gap = 10
        fig_w = (full.width() - gap) / 2
        fig_h = full.height()
        body_aspect = 0.42
        def fit_rect(x, y, w, h):
            bw = min(w * 0.78, h * body_aspect)
            bh = bw / body_aspect
            if bh > h * 0.96:
                bh = h * 0.96
                bw = bh * body_aspect
            bx = x + (w - bw) / 2
            by = y + (h - bh) / 2
            return QRectF(bx, by, bw, bh)

        front = fit_rect(full.left(), full.top(), fig_w, fig_h)
        side = fit_rect(full.left() + fig_w + gap, full.top(), fig_w, fig_h)

        self._draw_figure(p, front, side_view=False)
        self._draw_figure(p, side, side_view=True)

        # Labels under figures
        p.setPen(QPen(QColor(150, 170, 190)))
        font = QFont()
        font.setPointSize(8)
        p.setFont(font)
        p.drawText(QRectF(front.left(), front.bottom() + 2, front.width(), 14), Qt.AlignmentFlag.AlignCenter, "Front")
        p.drawText(QRectF(side.left(), side.bottom() + 2, side.width(), 14), Qt.AlignmentFlag.AlignCenter, "Side")

        p.end()

    def _draw_figure(self, p: QPainter, body: QRectF, side_view: bool) -> None:
        skin = QColor(90, 110, 135)
        skin_light = QColor(145, 170, 195)
        skin_dark = QColor(50, 65, 85)
        outline = QColor(175, 200, 225, 170)

        def draw_part(path: QPainterPath):
            grad = QLinearGradient(path.boundingRect().topLeft(), path.boundingRect().topRight())
            grad.setColorAt(0.0, skin_dark)
            grad.setColorAt(0.35, skin_light)
            grad.setColorAt(0.5, QColor(175, 200, 225))
            grad.setColorAt(0.7, skin_light)
            grad.setColorAt(1.0, skin_dark)
            p.setBrush(QBrush(grad))
            p.setPen(QPen(outline, 1.0))
            p.drawPath(path)

        # Proportions
        if not side_view:
            head_r = QRectF(body.left() + body.width()*0.35, body.top() + body.height()*0.00, body.width()*0.30, body.height()*0.13)
            neck_r = QRectF(body.left() + body.width()*0.43, body.top() + body.height()*0.12, body.width()*0.14, body.height()*0.05)
            torso_r = QRectF(body.left() + body.width()*0.28, body.top() + body.height()*0.16, body.width()*0.44, body.height()*0.36)
            pelvis_r = QRectF(body.left() + body.width()*0.26, body.top() + body.height()*0.48, body.width()*0.48, body.height()*0.14)
            arm_l = QRectF(body.left() + body.width()*0.10, body.top() + body.height()*0.18, body.width()*0.15, body.height()*0.38)
            arm_r = QRectF(body.left() + body.width()*0.75, body.top() + body.height()*0.18, body.width()*0.15, body.height()*0.38)
            leg_l = QRectF(body.center().x() - body.width()*0.23, body.top() + body.height()*0.61, body.width()*0.20, body.height()*0.37)
            leg_r = QRectF(body.center().x() + body.width()*0.03, body.top() + body.height()*0.61, body.width()*0.20, body.height()*0.37)
        else:
            # side view: narrower
            head_r = QRectF(body.left() + body.width()*0.34, body.top() + body.height()*0.00, body.width()*0.30, body.height()*0.13)
            neck_r = QRectF(body.left() + body.width()*0.42, body.top() + body.height()*0.12, body.width()*0.16, body.height()*0.05)
            torso_r = QRectF(body.left() + body.width()*0.30, body.top() + body.height()*0.16, body.width()*0.40, body.height()*0.36)
            pelvis_r = QRectF(body.left() + body.width()*0.28, body.top() + body.height()*0.48, body.width()*0.44, body.height()*0.14)
            arm_l = QRectF(body.left() + body.width()*0.42, body.top() + body.height()*0.18, body.width()*0.14, body.height()*0.38)
            arm_r = None
            leg_l = QRectF(body.left() + body.width()*0.34, body.top() + body.height()*0.61, body.width()*0.18, body.height()*0.37)
            leg_r = QRectF(body.left() + body.width()*0.50, body.top() + body.height()*0.61, body.width()*0.16, body.height()*0.37)

        # Draw parts
        for r, rad in [(head_r, 999), (neck_r, 4), (torso_r, 16), (pelvis_r, 14), (arm_l, 10), (leg_l, 10), (leg_r, 10)]:
            if r is None:
                continue
            path = QPainterPath()
            if r is head_r:
                path.addEllipse(r)
            else:
                path.addRoundedRect(r, rad, rad)
            draw_part(path)
        if arm_r is not None:
            path = QPainterPath(); path.addRoundedRect(arm_r, 10, 10); draw_part(path)

        # Anatomical zone guides (subtle)
        p.setPen(QPen(QColor(120, 150, 180, 70), 1, Qt.PenStyle.DashLine))
        for yf in (0.16, 0.22, 0.40, 0.52, 0.62):
            y = body.top() + body.height() * yf
            p.drawLine(QPointF(body.left() + 4, y), QPointF(body.right() - 4, y))

        # Region highlight
        region = self._region
        if region is not None:
            y1 = body.top() + body.height() * region[0]
            y2 = body.top() + body.height() * region[1]
            rr = QRectF(body.left() - 4, y1, body.width() + 8, max(8, y2 - y1))
            p.setPen(QPen(QColor(78, 161, 255, 220), 2))
            p.setBrush(QBrush(QColor(78, 161, 255, 50)))
            p.drawRoundedRect(rr, 6, 6)

        # Slice line
        frac = self._effective_fraction()
        if frac is not None:
            if region is not None:
                y_top = body.top() + body.height() * region[0]
                y_bot = body.top() + body.height() * region[1]
            else:
                y_top = body.top() + body.height() * 0.10
                y_bot = body.top() + body.height() * 0.90
            y = y_top + (y_bot - y_top) * frac
            p.setPen(QPen(QColor(255, 210, 80, 235), 2))
            p.drawLine(QPointF(body.left() - 10, y), QPointF(body.right() + 10, y))
            # arrow
            tri = QPainterPath()
            tri.moveTo(body.left() - 12, y)
            tri.lineTo(body.left() - 5, y - 4)
            tri.lineTo(body.left() - 5, y + 4)
            tri.closeSubpath()
            p.setBrush(QBrush(QColor(255, 210, 80, 235)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPath(tri)

        # H/F markers
        p.setPen(QPen(QColor(160, 180, 200)))
        font = QFont()
        font.setPointSize(7)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(body.center().x()-10, body.top()-16, 20, 14), Qt.AlignmentFlag.AlignCenter, "H")
        p.drawText(QRectF(body.center().x()-10, body.bottom()+2, 20, 14), Qt.AlignmentFlag.AlignCenter, "F")

        # Region labels (small)
        p.setPen(QPen(QColor(140, 160, 180, 170)))
        font2 = QFont()
        font2.setPointSize(6)
        p.setFont(font2)
        labels = [("Head", 0.08), ("Chest", 0.30), ("Abd", 0.45), ("Pelvis", 0.56)]
        for name, yf in labels:
            y = body.top() + body.height() * yf
            x = body.right() + 2 if not side_view else body.left() - 26
            align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter if not side_view else Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            p.drawText(QRectF(x, y-7, 28, 14), align, name)
