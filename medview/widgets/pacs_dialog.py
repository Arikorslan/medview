"""PACS Query/Retrieve dialog (C-ECHO / C-FIND / C-GET) using pynetdicom."""
from __future__ import annotations

from .. import notifications


from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal, QObject, QThread
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog, QGroupBox, QSplitter,
)

from ..pacs import PacsConfig, echo, find_studies, find_series, get_series, move_series, PacsResult


class _PacsWorker(QObject):
    finished = Signal(object)  # PacsResult
    progress = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit(PacsResult(False, str(e)))


class PacsDialog(QDialog):
    """Simple PACS dialog for C-ECHO / C-FIND / C-GET."""

    seriesDownloaded = Signal(str)  # path to folder containing downloaded series

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PACS Query / Retrieve")
        self.resize(1100, 720)
        self.setModal(False)

        self.config = PacsConfig(download_dir=str(Path.home() / "medview_pacs_downloads"))
        self._thread: Optional[QThread] = None
        self._worker: Optional[_PacsWorker] = None
        self._studies: list[dict[str, str]] = []
        self._series: list[dict[str, str]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # ---- Config ----
        cfg_group = QGroupBox("PACS Server (DICOM)")
        cfg = QGridLayout(cfg_group)
        self.calling_aet_edit = QLineEdit(self.config.calling_aet)
        self.called_aet_edit = QLineEdit(self.config.called_aet)
        self.host_edit = QLineEdit(self.config.host)
        self.port_edit = QLineEdit(str(self.config.port))
        self.download_dir_edit = QLineEdit(self.config.download_dir)

        cfg.addWidget(QLabel("Calling AE Title"), 0, 0)
        cfg.addWidget(self.calling_aet_edit, 0, 1)
        cfg.addWidget(QLabel("Called AE Title"), 0, 2)
        cfg.addWidget(self.called_aet_edit, 0, 3)
        cfg.addWidget(QLabel("Host"), 1, 0)
        cfg.addWidget(self.host_edit, 1, 1)
        cfg.addWidget(QLabel("Port"), 1, 2)
        cfg.addWidget(self.port_edit, 1, 3)
        cfg.addWidget(QLabel("Download folder"), 2, 0)
        cfg.addWidget(self.download_dir_edit, 2, 1, 1, 2)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_download_dir)
        cfg.addWidget(browse_btn, 2, 3)
        root.addWidget(cfg_group)

        # ---- Query ----
        query_group = QGroupBox("Study Query (C-FIND)")
        ql = QGridLayout(query_group)
        self.q_patient_name = QLineEdit()
        self.q_patient_name.setPlaceholderText("e.g. DOE*")
        self.q_patient_id = QLineEdit()
        self.q_patient_id.setPlaceholderText("Patient ID")
        self.q_study_date = QLineEdit()
        self.q_study_date.setPlaceholderText("YYYYMMDD or range")
        self.q_modality = QLineEdit()
        self.q_modality.setPlaceholderText("CT, MR, ...")

        ql.addWidget(QLabel("Patient Name"), 0, 0)
        ql.addWidget(self.q_patient_name, 0, 1)
        ql.addWidget(QLabel("Patient ID"), 0, 2)
        ql.addWidget(self.q_patient_id, 0, 3)
        ql.addWidget(QLabel("Study Date"), 1, 0)
        ql.addWidget(self.q_study_date, 1, 1)
        ql.addWidget(QLabel("Modality"), 1, 2)
        ql.addWidget(self.q_modality, 1, 3)

        btn_row = QHBoxLayout()
        self.echo_btn = QPushButton("C-ECHO (Verify)")
        self.echo_btn.clicked.connect(self._do_echo)
        self.find_btn = QPushButton("Search Studies (C-FIND)")
        self.find_btn.clicked.connect(self._do_find_studies)
        self.find_series_btn = QPushButton("Find Series for Selected Study")
        self.find_series_btn.clicked.connect(self._do_find_series)
        self.get_btn = QPushButton("Retrieve Selected Series (C-GET)")
        self.get_btn.clicked.connect(self._do_get_series)
        self.move_btn = QPushButton("C-MOVE Selected Series...")
        self.move_btn.clicked.connect(self._do_move_series)
        for b in (self.echo_btn, self.find_btn, self.find_series_btn, self.get_btn, self.move_btn):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        ql.addLayout(btn_row, 2, 0, 1, 4)
        root.addWidget(query_group)

        # ---- Results ----
        splitter = QSplitter(Qt.Orientation.Vertical)

        studies_box = QGroupBox("Studies")
        studies_layout = QVBoxLayout(studies_box)
        self.studies_table = QTableWidget(0, 7)
        self.studies_table.setHorizontalHeaderLabels([
            "Patient Name", "Patient ID", "Study Date", "Modality", "Description", "Series", "StudyInstanceUID"
        ])
        self.studies_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.studies_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.studies_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.studies_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        studies_layout.addWidget(self.studies_table)
        splitter.addWidget(studies_box)

        series_box = QGroupBox("Series (selected study)")
        series_layout = QVBoxLayout(series_box)
        self.series_table = QTableWidget(0, 5)
        self.series_table.setHorizontalHeaderLabels([
            "Modality", "Series #", "Description", "Instances", "SeriesInstanceUID"
        ])
        self.series_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.series_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.series_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.series_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        series_layout.addWidget(self.series_table)
        splitter.addWidget(series_box)

        root.addWidget(splitter, 1)

        self.status_label = QLabel("Ready. Configure PACS server and click C-ECHO to verify connection.")
        self.status_label.setStyleSheet("color: #9aa3af; padding: 4px;")
        root.addWidget(self.status_label)

        note = QLabel(
            "Note: C-GET is used for retrieval (simpler than C-MOVE). "
            "Your PACS must support C-GET and the requested storage SOP classes. "
            "For C-MOVE workflows, a local SCP configuration is required (not included in this MVP dialog)."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #7f8a97; font-size: 11px;")
        root.addWidget(note)

    # ---- Helpers ----
    def _read_config(self) -> PacsConfig:
        cfg = PacsConfig()
        cfg.calling_aet = self.calling_aet_edit.text().strip() or "MEDVIEW"
        cfg.called_aet = self.called_aet_edit.text().strip() or "ANY-SCP"
        cfg.host = self.host_edit.text().strip() or "127.0.0.1"
        try:
            cfg.port = int(self.port_edit.text().strip())
        except Exception:
            cfg.port = 104
        cfg.download_dir = self.download_dir_edit.text().strip() or str(Path.home() / "medview_pacs_downloads")
        self.config = cfg
        return cfg

    def _set_busy(self, busy: bool, message: str = "") -> None:
        for b in (self.echo_btn, self.find_btn, self.find_series_btn, self.get_btn, self.move_btn):
            b.setEnabled(not busy)
        if message:
            self.status_label.setText(message)

    def _run_worker(self, fn, *args, on_done=None, **kwargs) -> None:
        if self._thread is not None and self._thread.isRunning():
            notifications.information(self, "Busy", "A PACS operation is already running.")
            return
        # Signals connected to plain Python callables run in the emitting
        # (worker) thread; route the result through a GUI-thread bridge so
        # on_done can safely update widgets and show notifications.
        class _Bridge(QObject):
            done = Signal(object)

        bridge = _Bridge(self)
        self._bridge = bridge
        thread = QThread(self)
        worker = _PacsWorker(fn, *args, **kwargs)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        if on_done is not None:
            bridge.done.connect(on_done)
            worker.finished.connect(bridge.done)
        # Quit the thread even if the dialog (and bridge) is destroyed first.
        worker.finished.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread._medview_keepalive = worker  # worker must outlive dialog close
        self._thread = thread
        self._worker = worker
        from ..background import retain_thread
        retain_thread(thread)  # never destroy a QThread while it is running
        thread.start()

    def shutdown_background(self, timeout_ms: int = 3000) -> None:
        from ..background import stop_thread
        stop_thread(getattr(self, '_thread', None), timeout_ms=timeout_ms)
        self._thread = None

    def closeEvent(self, event):
        try:
            self.shutdown_background()
        except Exception:
            pass
        super().closeEvent(event)

    def _browse_download_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Download Folder", self.download_dir_edit.text().strip() or str(Path.home()))
        if d:
            self.download_dir_edit.setText(d)

    # ---- Actions ----
    def _do_echo(self) -> None:
        cfg = self._read_config()
        self._set_busy(True, f"Sending C-ECHO to {cfg.host}:{cfg.port}...")

        def done(result: PacsResult):
            self._set_busy(False)
            self.status_label.setText(result.message)
            if result.success:
                notifications.information(self, "C-ECHO", result.message)
            else:
                notifications.warning(self, "C-ECHO failed", result.message)

        self._run_worker(echo, cfg, on_done=done)

    def _do_find_studies(self) -> None:
        cfg = self._read_config()
        self._set_busy(True, "Searching studies (C-FIND)...")

        def done(result: PacsResult):
            self._set_busy(False)
            self.status_label.setText(result.message)
            if not result.success:
                notifications.warning(self, "C-FIND failed", result.message)
                return
            self._studies = result.datasets
            self._populate_studies()

        self._run_worker(
            find_studies,
            cfg,
            self.q_patient_name.text().strip(),
            self.q_patient_id.text().strip(),
            self.q_study_date.text().strip(),
            self.q_modality.text().strip(),
            on_done=done,
        )

    def _populate_studies(self) -> None:
        self.studies_table.setRowCount(0)
        for row in self._studies:
            r = self.studies_table.rowCount()
            self.studies_table.insertRow(r)
            vals = [
                row.get("PatientName", ""),
                row.get("PatientID", ""),
                row.get("StudyDate", ""),
                row.get("ModalitiesInStudy", ""),
                row.get("StudyDescription", ""),
                row.get("NumberOfStudyRelatedSeries", ""),
                row.get("StudyInstanceUID", ""),
            ]
            for c, v in enumerate(vals):
                self.studies_table.setItem(r, c, QTableWidgetItem(v))
        self.studies_table.resizeRowsToContents()

    def _selected_study_uid(self) -> Optional[str]:
        row = self.studies_table.currentRow()
        if row < 0 or row >= len(self._studies):
            return None
        uid = self._studies[row].get("StudyInstanceUID", "").strip()
        return uid or None

    def _selected_series_uid(self) -> Optional[str]:
        row = self.series_table.currentRow()
        if row < 0 or row >= len(self._series):
            return None
        uid = self._series[row].get("SeriesInstanceUID", "").strip()
        return uid or None

    def _do_find_series(self) -> None:
        study_uid = self._selected_study_uid()
        if not study_uid:
            notifications.information(self, "Select a study", "Select a study in the table first.")
            return
        cfg = self._read_config()
        self._set_busy(True, "Searching series (C-FIND)...")

        def done(result: PacsResult):
            self._set_busy(False)
            self.status_label.setText(result.message)
            if not result.success:
                notifications.warning(self, "C-FIND series failed", result.message)
                return
            self._series = result.datasets
            self._populate_series()

        self._run_worker(find_series, cfg, study_uid, on_done=done)

    def _populate_series(self) -> None:
        self.series_table.setRowCount(0)
        for row in self._series:
            r = self.series_table.rowCount()
            self.series_table.insertRow(r)
            vals = [
                row.get("Modality", ""),
                row.get("SeriesNumber", ""),
                row.get("SeriesDescription", ""),
                row.get("NumberOfSeriesRelatedInstances", ""),
                row.get("SeriesInstanceUID", ""),
            ]
            for c, v in enumerate(vals):
                self.series_table.setItem(r, c, QTableWidgetItem(v))
        self.series_table.resizeRowsToContents()

    def _do_get_series(self) -> None:
        study_uid = self._selected_study_uid()
        series_uid = self._selected_series_uid()
        if not study_uid or not series_uid:
            notifications.information(self, "Select series", "Select a study and a series first.")
            return
        cfg = self._read_config()
        out_dir = Path(cfg.download_dir) / study_uid / series_uid
        out_dir.mkdir(parents=True, exist_ok=True)
        self._set_busy(True, f"Retrieving series via C-GET to {out_dir}...")

        def done(result: PacsResult):
            self._set_busy(False)
            self.status_label.setText(result.message)
            if not result.success:
                notifications.warning(self, "C-GET failed", result.message)
                return
            notifications.information(self, "Retrieve complete", result.message)
            if result.files:
                # Emit the folder containing files
                self.seriesDownloaded.emit(str(out_dir))

        self._run_worker(get_series, cfg, study_uid, series_uid, out_dir, on_done=done)

    def _do_move_series(self) -> None:
        study_uid = self._selected_study_uid()
        series_uid = self._selected_series_uid()
        if not study_uid or not series_uid:
            notifications.information(self, "Select series", "Select a study and a series first.")
            return
        cfg = self._read_config()
        from PySide6.QtWidgets import QInputDialog
        dest_aet, ok = QInputDialog.getText(self, "C-MOVE Destination", "Destination AE Title:", text=cfg.calling_aet)
        if not ok or not dest_aet.strip():
            return
        self._set_busy(True, f"Sending C-MOVE to {cfg.host}:{cfg.port} (dest AET={dest_aet.strip()})...")

        def done(result: PacsResult):
            self._set_busy(False)
            self.status_label.setText(result.message)
            if result.success:
                notifications.information(self, "C-MOVE", result.message)
            else:
                notifications.warning(self, "C-MOVE failed", result.message)

        self._run_worker(move_series, cfg, study_uid, series_uid, dest_aet.strip(), on_done=done)
