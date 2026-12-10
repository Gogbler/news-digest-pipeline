from __future__ import annotations

import sqlite3
from pathlib import Path

from src.models import DigestEdition


class SQLiteEditionStore:
    """Stores and retrieves DigestEdition payloads in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS editions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    edition_id TEXT UNIQUE NOT NULL,
                    generated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, edition: DigestEdition) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO editions (edition_id, generated_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (
                    edition.edition_id,
                    edition.generated_at.isoformat(),
                    edition.model_dump_json(),
                ),
            )
            conn.commit()

    def get_latest(self) -> DigestEdition | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM editions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return DigestEdition.model_validate_json(row[0])
