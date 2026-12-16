"""DICOM metadata panel."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from ..dicom_loader import DicomImage, format_dicom_date


def _safe_str(value: Any) -> str:
    try:
        if value is None:
            return ""
        s = str(value).strip()
        return s
    except Exception:
        return ""


class MetadataPanel(QWidget):
    """Displays key DICOM tags for the selected image."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.filter_box = QLineEdit()
        self.filter_box.setPlaceholderText("Filter tags...")
        self.filter_box.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter_box)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Tag", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setWordWrap(True)
        layout.addWidget(self.table, 1)

        self._rows: list[tuple[str, str]] = []

    def set_image(self, image: DicomImage | None) -> None:
        self._rows = []
        if image is None:
            self._populate([])
            return

        ds = image.dataset
        rows: list[tuple[str, str]] = [
            ("Patient Name", _safe_str(getattr(ds, "PatientName", ""))),
            ("Patient ID", _safe_str(getattr(ds, "PatientID", ""))),
            ("Patient Sex", _safe_str(getattr(ds, "PatientSex", ""))),
            ("Patient Birth Date", format_dicom_date(_safe_str(getattr(ds, "PatientBirthDate", "")))),
            ("Study Date", format_dicom_date(_safe_str(getattr(ds, "StudyDate", "")))),
            ("Study Description", _safe_str(getattr(ds, "StudyDescription", ""))),
            ("Series Description", _safe_str(getattr(ds, "SeriesDescription", ""))),
            ("Modality", _safe_str(getattr(ds, "Modality", ""))),
            ("Institution", _safe_str(getattr(ds, "InstitutionName", ""))),
            ("Referring Physician", _safe_str(getattr(ds, "ReferringPhysicianName", ""))),
            ("Study Instance UID", _safe_str(getattr(ds, "StudyInstanceUID", ""))),
            ("Series Instance UID", _safe_str(getattr(ds, "SeriesInstanceUID", ""))),
            ("SOP Instance UID", _safe_str(getattr(ds, "SOPInstanceUID", ""))),
            ("SOP Class UID", _safe_str(getattr(ds, "SOPClassUID", ""))),
            ("Transfer Syntax", image.transfer_syntax),
            ("Rows", str(image.rows)),
            ("Columns", str(image.cols)),
            ("Pixel Spacing (mm)", ", ".join(f"{v:.4f}" for v in image.pixel_spacing) if image.pixel_spacing else ""),
            ("Slice Thickness (mm)", _safe_str(getattr(ds, "SliceThickness", ""))),
            ("Image Position (Patient)", _safe_str(getattr(ds, "ImagePositionPatient", ""))),
            ("Image Orientation (Patient)", _safe_str(getattr(ds, "ImageOrientationPatient", ""))),
            ("Bits Allocated", str(image.bits_allocated)),
            ("Bits Stored", str(image.bits_stored)),
            ("Pixel Representation", "Signed (1)" if image.pixel_representation == 1 else "Unsigned (0)"),
            ("Photometric Interpretation", image.photometric),
            ("Rescale Slope", str(image.slope)),
            ("Rescale Intercept", str(image.intercept)),
            ("Window Center", _safe_str(getattr(ds, "WindowCenter", image.window_center))),
            ("Window Width", _safe_str(getattr(ds, "WindowWidth", image.window_width))),
            ("Number of Frames", str(image.number_of_frames)),
        ]
        if int(getattr(image, "number_of_frames", 1) or 1) > 1:
            rows.insert(-1, ("Frame", f"{int(getattr(image, 'frame_index', 0) or 0) + 1} / {image.number_of_frames}"))

        self._rows = [(k, v) for k, v in rows if v != ""]
        self._populate(self._rows)

    def _populate(self, rows: list[tuple[str, str]]) -> None:
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            k_item = QTableWidgetItem(k)
            v_item = QTableWidgetItem(v)
            k_item.setFlags(k_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            v_item.setFlags(v_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 0, k_item)
            self.table.setItem(i, 1, v_item)
        self._apply_filter(self.filter_box.text())

    def _apply_filter(self, text: str) -> None:
        t = (text or "").strip().lower()
        for row in range(self.table.rowCount()):
            k = self.table.item(row, 0).text().lower() if self.table.item(row, 0) else ""
            v = self.table.item(row, 1).text().lower() if self.table.item(row, 1) else ""
            match = (t == "") or (t in k) or (t in v)
            self.table.setRowHidden(row, not match)
