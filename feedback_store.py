"""Tiny SQLite feedback store for the answer quality loop.

The API and Streamlit UI write thumbs-up/down feedback keyed by request_id.
This is intentionally lightweight: it is a local demo of a closed loop
(answer -> feedback -> quality stats), not a production feedback platform.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "feedback.db"


def get_feedback_db_path() -> Path:
    return Path(os.getenv("TAXI_FEEDBACK_DB", str(DEFAULT_DB_PATH)))


def init_db(path: Path | str | None = None) -> Path:
    db_path = Path(path) if path else get_feedback_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                request_id TEXT PRIMARY KEY,
                helpful INTEGER NOT NULL CHECK (helpful IN (0, 1)),
                comment TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
    return db_path


def add_feedback(
    request_id: str,
    helpful: bool,
    comment: str | None = None,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert or update one feedback record."""
    db_path = init_db(path)
    now = datetime.now().isoformat(timespec="seconds")
    clean_comment = comment.strip() if comment else None
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO feedback (request_id, helpful, comment, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(request_id) DO UPDATE SET
                helpful = excluded.helpful,
                comment = excluded.comment,
                updated_at = excluded.updated_at
            """,
            (request_id, int(helpful), clean_comment, now, now),
        )
        row = conn.execute(
            "SELECT request_id, helpful, comment, created_at, updated_at "
            "FROM feedback WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    return {
        "request_id": row[0],
        "helpful": bool(row[1]),
        "comment": row[2],
        "created_at": row[3],
        "updated_at": row[4],
    }


def feedback_stats(path: Path | str | None = None) -> dict[str, Any]:
    """Return aggregate helpful/unhelpful counts."""
    db_path = init_db(path)
    with sqlite3.connect(db_path) as conn:
        total, helpful_count = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(helpful), 0) FROM feedback"
        ).fetchone()
    total = int(total)
    helpful_count = int(helpful_count)
    return {
        "total": total,
        "helpful": helpful_count,
        "unhelpful": total - helpful_count,
        "helpful_rate": round(helpful_count / total, 4) if total else None,
    }
