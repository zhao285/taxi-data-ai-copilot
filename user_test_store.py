"""Local SQLite store for the in-app v0.7 user test.

This is deliberately a small, transparent local store: anonymous participants,
events, and one final questionnaire response per participant. The public
Cloudflare link only serves the Streamlit app; data stays in this project's
``data/user_test_v0.7.db`` for the admin view and CSV export.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "data" / "user_test_v0.7.db"
ADMIN_KEY_FILE = ROOT / "data" / "user_test_admin_key.txt"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with closing(_connect()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS participants (
                participant_id TEXT PRIMARY KEY,
                session_id TEXT,
                created_at TEXT NOT NULL,
                consent INTEGER NOT NULL DEFAULT 0,
                background_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'started',
                completed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                event TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS responses (
                participant_id TEXT PRIMARY KEY,
                submitted_at TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_participant
                ON events(participant_id, event);
            """
        )
        conn.commit()


def create_participant(
    session_id: str | None,
    background: dict[str, Any] | None = None,
) -> str:
    """Create the next anonymous participant (P001, P002, ...)."""
    init_db()
    background = background or {}
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT participant_id FROM participants").fetchall()
        numbers = []
        for row in existing:
            value = str(row["participant_id"])
            if value.startswith("P") and value[1:].isdigit():
                numbers.append(int(value[1:]))
        participant_id = f"P{max(numbers, default=0) + 1:03d}"
        conn.execute(
            "INSERT INTO participants(participant_id, session_id, created_at, consent, background_json) "
            "VALUES (?, ?, ?, 1, ?)",
            (
                participant_id,
                session_id,
                _now(),
                json.dumps(background, ensure_ascii=False),
            ),
        )
        conn.commit()
    return participant_id


def get_participant(participant_id: str) -> dict[str, Any] | None:
    init_db()
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT * FROM participants WHERE participant_id = ?", (participant_id,)
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["background"] = json.loads(item.pop("background_json") or "{}")
    return item


def log_event(
    participant_id: str,
    event: str,
    payload: dict[str, Any] | None = None,
) -> None:
    if not participant_id:
        return
    init_db()
    with closing(_connect()) as conn:
        conn.execute(
            "INSERT INTO events(participant_id, event, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (
                participant_id,
                event,
                json.dumps(payload or {}, ensure_ascii=False),
                _now(),
            ),
        )
        conn.commit()


def save_response(participant_id: str, data: dict[str, Any]) -> None:
    """Persist the final questionnaire response and mark the participant complete."""
    init_db()
    with closing(_connect()) as conn:
        conn.execute(
            "INSERT INTO responses(participant_id, submitted_at, data_json) VALUES (?, ?, ?) "
            "ON CONFLICT(participant_id) DO UPDATE SET submitted_at=excluded.submitted_at, data_json=excluded.data_json",
            (participant_id, _now(), json.dumps(data, ensure_ascii=False)),
        )
        conn.execute(
            "UPDATE participants SET status='completed', completed_at=? WHERE participant_id=?",
            (_now(), participant_id),
        )
        conn.commit()


def load_all() -> dict[str, Any]:
    """Return participants, responses, and events for the admin view."""
    init_db()
    with closing(_connect()) as conn:
        participants = [dict(row) for row in conn.execute(
            "SELECT * FROM participants ORDER BY created_at"
        ).fetchall()]
        responses = [
            {
                "participant_id": row["participant_id"],
                "submitted_at": row["submitted_at"],
                "data": json.loads(row["data_json"] or "{}"),
            }
            for row in conn.execute("SELECT * FROM responses ORDER BY submitted_at").fetchall()
        ]
        events = [
            {
                "participant_id": row["participant_id"],
                "event": row["event"],
                "payload": json.loads(row["payload_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in conn.execute("SELECT * FROM events ORDER BY id").fetchall()
        ]
    for item in participants:
        item["background"] = json.loads(item.pop("background_json") or "{}")
    return {"participants": participants, "responses": responses, "events": events}


def get_admin_key() -> str:
    """Return a local admin password, generating one on first use."""
    if ADMIN_KEY_FILE.exists():
        value = ADMIN_KEY_FILE.read_text(encoding="utf-8").strip()
        if value:
            return value
    value = "ut-" + secrets.token_urlsafe(9)
    ADMIN_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    ADMIN_KEY_FILE.write_text(value + "\n", encoding="utf-8")
    return value
