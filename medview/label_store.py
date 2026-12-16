"""SQLite-backed slice label store for point annotations.

Stores labels in ~/.medview/medview.db and can export to CSV/XLSX.
"""
from __future__ import annotations

from contextlib import contextmanager

from pathlib import Path
from typing import Any, Optional
import csv
import sqlite3
import time
import uuid


class LabelStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else (Path.home() / ".medview" / "medview.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _db(self):
        """Context manager yielding a connection that is committed/rolled back
        and always closed (sqlite3's own context manager only handles the
        transaction; connections were leaked)."""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS slice_labels (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    plane TEXT NOT NULL,
                    slice_index INTEGER NOT NULL,
                    image_x REAL,
                    image_y REAL,
                    voxel_z INTEGER,
                    voxel_y INTEGER,
                    voxel_x INTEGER,
                    patient_x REAL,
                    patient_y REAL,
                    patient_z REAL,
                    series_uid TEXT,
                    study_uid TEXT,
                    source_path TEXT,
                    created_at TEXT,
                    segment_name TEXT,
                    segment_label INTEGER
                )
                """
            )
            # Migrate older DBs (add columns if missing)
            try:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(slice_labels)").fetchall()}
                if 'segment_name' not in cols:
                    conn.execute("ALTER TABLE slice_labels ADD COLUMN segment_name TEXT")
                if 'segment_label' not in cols:
                    conn.execute("ALTER TABLE slice_labels ADD COLUMN segment_label INTEGER")
            except Exception:
                pass
            conn.execute("CREATE INDEX IF NOT EXISTS idx_slice_labels_series ON slice_labels(series_uid)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_slice_labels_plane_slice ON slice_labels(plane, slice_index)")

    def add_label(self, *, text: str, plane: str, slice_index: int,
                  image_x: float, image_y: float,
                  voxel_zyx: Optional[tuple[int, int, int]] = None,
                  patient_xyz: Optional[tuple[float, float, float]] = None,
                  series_uid: str = "", study_uid: str = "", source_path: str = "",
                  segment_name: str = "", segment_label: Optional[int] = None) -> dict[str, Any]:
        label_id = "LBL_" + uuid.uuid4().hex[:10].upper()
        created_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        vz = vy = vx = None
        if voxel_zyx is not None:
            vz, vy, vx = [int(v) for v in voxel_zyx]
        px = py = pz = None
        if patient_xyz is not None:
            px, py, pz = [float(v) for v in patient_xyz]
        row = {
            "id": label_id,
            "text": str(text).strip(),
            "plane": str(plane),
            "slice_index": int(slice_index),
            "image_x": float(image_x),
            "image_y": float(image_y),
            "voxel_z": vz, "voxel_y": vy, "voxel_x": vx,
            "patient_x": px, "patient_y": py, "patient_z": pz,
            "series_uid": str(series_uid or ""),
            "study_uid": str(study_uid or ""),
            "source_path": str(source_path or ""),
            "created_at": created_at,
            "segment_name": str(segment_name or ""),
            "segment_label": (int(segment_label) if segment_label is not None else None),
        }
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO slice_labels
                (id, text, plane, slice_index, image_x, image_y, voxel_z, voxel_y, voxel_x,
                 patient_x, patient_y, patient_z, series_uid, study_uid, source_path, created_at,
                 segment_name, segment_label)
                VALUES (:id, :text, :plane, :slice_index, :image_x, :image_y, :voxel_z, :voxel_y, :voxel_x,
                        :patient_x, :patient_y, :patient_z, :series_uid, :study_uid, :source_path, :created_at,
                        :segment_name, :segment_label)
                """,
                row,
            )
        return row

    def list_labels(self, *, series_uid: str = "", study_uid: str = "") -> list[dict[str, Any]]:
        q = "SELECT * FROM slice_labels"
        params: list[Any] = []
        where = []
        if series_uid:
            where.append("series_uid = ?")
            params.append(str(series_uid))
        if study_uid:
            where.append("study_uid = ?")
            params.append(str(study_uid))
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY created_at DESC, id DESC"
        with self._db() as conn:
            rows = conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def delete_label(self, label_id: str) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM slice_labels WHERE id = ?", (str(label_id),))

    def export_csv(self, path: str | Path, *, series_uid: str = "", study_uid: str = "") -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_labels(series_uid=series_uid, study_uid=study_uid)
        cols = ["id","text","plane","slice_index","image_x","image_y","voxel_z","voxel_y","voxel_x","patient_x","patient_y","patient_z","segment_name","segment_label","series_uid","study_uid","source_path","created_at"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})
        return str(path)

    def export_xlsx(self, path: str | Path, *, series_uid: str = "", study_uid: str = "") -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_labels(series_uid=series_uid, study_uid=study_uid)
        cols = ["id","text","plane","slice_index","image_x","image_y","voxel_z","voxel_y","voxel_x","patient_x","patient_y","patient_z","segment_name","segment_label","series_uid","study_uid","source_path","created_at"]
        try:
            import openpyxl  # type: ignore
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Labels"
            ws.append(cols)
            for r in rows:
                ws.append([r.get(k, "") for k in cols])
            wb.save(str(path))
            return str(path)
        except Exception:
            # Fallback: write CSV next to requested path
            csv_path = path.with_suffix('.csv')
            return self.export_csv(csv_path, series_uid=series_uid, study_uid=study_uid)
