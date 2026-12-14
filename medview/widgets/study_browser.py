"""Study/Series browser panel."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QLabel,
)

from ..series_model import SeriesManager, SeriesNode


class StudyBrowser(QWidget):
    """Tree browser for loaded DICOM studies/series."""

    seriesSelected = Signal(object)  # SeriesNode
    imageSelected = Signal(object)   # DicomImage

    def __init__(self, parent=None):
        super().__init__(parent)
        self._manager: SeriesManager | None = None
        self._series_by_item_id: dict[int, SeriesNode] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Filter patient / study / series...")
        self.search_box.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_box)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Studies / Series", "Info"])
        self.tree.setColumnWidth(0, 220)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.tree, 1)

        self.summary_label = QLabel("No studies loaded.")
        self.summary_label.setStyleSheet("color: #9aa3af; font-size: 11px;")
        layout.addWidget(self.summary_label)

    def set_manager(self, manager: SeriesManager) -> None:
        self._manager = manager
        self.refresh()

    def refresh(self) -> None:
        self.tree.clear()
        self._series_by_item_id.clear()
        if not self._manager or not self._manager.patients:
            self.summary_label.setText("No studies loaded.")
            return

        total_series = 0
        total_images = 0
        for patient in self._manager.patients.values():
            p_item = QTreeWidgetItem([patient.label, "Patient"])
            p_item.setFlags(p_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            # Make top-level bold-ish via font
            font = p_item.font(0)
            font.setBold(True)
            p_item.setFont(0, font)
            self.tree.addTopLevelItem(p_item)

            for study in patient.studies.values():
                s_item = QTreeWidgetItem([study.label, study.date or "Study"])
                s_item.setFlags(s_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                p_item.addChild(s_item)

                for series in study.series.values():
                    total_series += 1
                    total_images += len(series.images)
                    label = series.description or series.modality or "Series"
                    info = f"{series.modality} · {len(series.images)} img"
                    ser_item = QTreeWidgetItem([label, info])
                    ser_item.setData(0, Qt.ItemDataRole.UserRole, id(series))
                    self._series_by_item_id[id(series)] = series
                    s_item.addChild(ser_item)

            p_item.setExpanded(True)
            for i in range(p_item.childCount()):
                p_item.child(i).setExpanded(True)

        self.summary_label.setText(f"{len(self._manager.patients)} patient(s) · {total_series} series · {total_images} image(s)")
        self._apply_filter(self.search_box.text())

    def select_first_series(self) -> None:
        """Select the first series in the tree (useful after load)."""
        root = self.tree.invisibleRootItem()
        if root.childCount() == 0:
            return
        patient_item = root.child(0)
        if patient_item.childCount() == 0:
            return
        study_item = patient_item.child(0)
        if study_item.childCount() == 0:
            return
        series_item = study_item.child(0)
        self.tree.setCurrentItem(series_item)
        self._emit_series_for_item(series_item)

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        self._emit_series_for_item(item)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        self._emit_series_for_item(item)

    def _emit_series_for_item(self, item: QTreeWidgetItem) -> None:
        series_id = item.data(0, Qt.ItemDataRole.UserRole)
        if series_id is None:
            return
        series = self._series_by_item_id.get(int(series_id))
        if series is None:
            return
        self.seriesSelected.emit(series)
        if series.images:
            self.imageSelected.emit(series.images[0])

    def _apply_filter(self, text: str) -> None:
        text = (text or "").strip().lower()
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            patient_item = root.child(i)
            patient_visible = False
            for j in range(patient_item.childCount()):
                study_item = patient_item.child(j)
                study_visible = False
                for k in range(study_item.childCount()):
                    series_item = study_item.child(k)
                    hay = " ".join([
                        series_item.text(0),
                        series_item.text(1),
                        study_item.text(0),
                        patient_item.text(0),
                    ]).lower()
                    match = (text == "") or (text in hay)
                    series_item.setHidden(not match)
                    if match:
                        study_visible = True
                study_item.setHidden(not study_visible)
                if study_visible:
                    patient_visible = True
            patient_item.setHidden(not patient_visible)
