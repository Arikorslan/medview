"""Recent files/directories storage (SQLite).

Stores recently opened DICOM files and folders for the main window menu.
"""
from __future__ import annotations

from contextlib import contextmanager

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_db_path() -> Path:
    # Cross-platform per-user location.
    return Path.home() / ".medview" / "medview.db"


@dataclass
class RecentItem:
    path: str
    item_type: str  # "file" | "folder"
    display_name: str
    last_opened: str


class RecentFilesStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else default_db_path()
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
        con = sqlite3.connect(str(self.db_path), timeout=2.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    def _init_db(self) -> None:
        with self._db() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS recent_items (
                    path TEXT PRIMARY KEY,
                    item_type TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    last_opened TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_recent_items_last_opened ON recent_items(last_opened DESC)"
            )

    def add_recent(self, path: str | Path, item_type: str) -> None:
        p = Path(path)
        # Normalize to a stable string; keep absolute path.
        try:
            p_resolved = p.expanduser().resolve(strict=False)
        except Exception:
            p_resolved = p.expanduser()
        path_str = str(p_resolved)
        item_type = "folder" if str(item_type).lower() == "folder" else "file"
        name = p_resolved.name or path_str
        ts = _utc_now_iso()
        with self._db() as con:
            con.execute(
                """
                INSERT INTO recent_items(path, item_type, display_name, last_opened)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    item_type=excluded.item_type,
                    display_name=excluded.display_name,
                    last_opened=excluded.last_opened
                """,
                (path_str, item_type, name, ts),
            )
            # Keep DB small.
            con.execute(
                """
                DELETE FROM recent_items
                WHERE path NOT IN (
                    SELECT path FROM recent_items ORDER BY last_opened DESC LIMIT 100
                )
                """
            )

    def get_recent(self, limit: int = 15, existing_only: bool = False) -> list[RecentItem]:
        limit = max(1, min(int(limit), 100))
        with self._db() as con:
            rows = con.execute(
                """
                SELECT path, item_type, display_name, last_opened
                FROM recent_items
                ORDER BY last_opened DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items: list[RecentItem] = []
        for path, item_type, display_name, last_opened in rows:
            if existing_only:
                try:
                    if not Path(path).exists():
                        continue
                except Exception:
                    continue
            items.append(RecentItem(path=str(path), item_type=str(item_type), display_name=str(display_name), last_opened=str(last_opened)))
        return items

    def remove(self, path: str | Path) -> None:
        try:
            p = str(Path(path).expanduser().resolve(strict=False))
        except Exception:
            p = str(path)
        with self._db() as con:
            con.execute("DELETE FROM recent_items WHERE path = ?", (p,))

    def clear(self) -> None:
        with self._db() as con:
            con.execute("DELETE FROM recent_items")


def recent_items_as_dicts(store: RecentFilesStore, limit: int = 15) -> list[dict]:
    return [
        {
            "path": i.path,
            "item_type": i.item_type,
            "display_name": i.display_name,
            "last_opened": i.last_opened,
        }
        for i in store.get_recent(limit=limit)
    ]
