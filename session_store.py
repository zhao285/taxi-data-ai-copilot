"""Persistent multi-turn memory for the analytics Agent (SQLite).

The v0.5 Agent was stateless: every request started from zero.  v0.6 stores
only the last few (question, answer) turns per session.  On the next request
the workflow puts those turns into the Agent prompt so short follow-ups such
as "那快车呢？" can be resolved to the previous topic (e.g. airport × express).

What is stored: question, final answer, grounded flag, knowledge chunk ids,
request_id, timestamps.  What is not stored: raw SQL result tables, chain of
thought, API keys.  The memory is intentionally small and local (demo-grade).
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "sessions.db"


def get_session_db_path() -> Path:
    return Path(os.getenv("TAXI_SESSION_DB", str(DEFAULT_DB_PATH)))


def init_db(path: Path | str | None = None) -> Path:
    db_path = Path(path) if path else get_session_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                request_id TEXT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                grounded INTEGER,
                knowledge_ids TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id)")
    return db_path


def save_turn(
    session_id: str,
    question: str,
    answer: str,
    *,
    request_id: str | None = None,
    grounded: bool | None = None,
    knowledge_ids: list[str] | None = None,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Append one completed turn and return its stored record."""
    db_path = init_db(path)
    now = datetime.now().isoformat(timespec="seconds")
    grounded_value = None if grounded is None else int(bool(grounded))
    knowledge_json = json.dumps(knowledge_ids or [], ensure_ascii=False)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, created_at, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
            """,
            (session_id, now, now),
        )
        cursor = conn.execute(
            """
            INSERT INTO turns
                (session_id, request_id, question, answer, grounded, knowledge_ids, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, request_id, question.strip(), answer, grounded_value, knowledge_json, now),
        )
        turn_id = cursor.lastrowid
    return {
        "id": turn_id,
        "session_id": session_id,
        "request_id": request_id,
        "question": question.strip(),
        "answer": answer,
        "grounded": grounded,
        "knowledge_ids": knowledge_ids or [],
        "created_at": now,
    }


def _row_to_turn(row: tuple[Any, ...]) -> dict[str, Any]:
    try:
        knowledge_ids = json.loads(row[6] or "[]")
    except json.JSONDecodeError:
        knowledge_ids = []
    return {
        "id": row[0],
        "session_id": row[1],
        "request_id": row[2],
        "question": row[3],
        "answer": row[4],
        "grounded": None if row[5] is None else bool(row[5]),
        "knowledge_ids": knowledge_ids,
        "created_at": row[7],
    }


def load_recent_turns(
    session_id: str | None,
    limit: int = 3,
    *,
    path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return the latest ``limit`` turns in chronological order (oldest first)."""
    if not session_id or limit < 1:
        return []
    db_path = init_db(path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, session_id, request_id, question, answer, grounded, knowledge_ids, created_at
            FROM turns
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [_row_to_turn(row) for row in reversed(rows)]


def get_session_turns(
    session_id: str,
    limit: int = 20,
    *,
    path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return turns for the session debug endpoint (chronological)."""
    return load_recent_turns(session_id, limit=limit, path=path)


def format_history_for_prompt(
    turns: list[dict[str, Any]],
    *,
    max_answer_chars: int = 700,
) -> str:
    """Build a compact prompt block from prior turns.

    The block is clearly delimited and marked as context only: prior numbers
    are not evidence for the new turn; the Agent must query again.
    """
    if not turns:
        return ""
    lines = [
        "【同一会话最近对话（仅用于理解指代和延续话题；其中的旧数字不是本轮证据）】",
        "遇到“那…呢/这个/这里/继续”等短追问时，请结合下列对话把问题补全后，重新调用检索和 SQL 取数；不要直接沿用旧答案的数字。",
    ]
    for index, turn in enumerate(turns, start=1):
        answer = " ".join((turn.get("answer") or "").split())
        if len(answer) > max_answer_chars:
            answer = answer[:max_answer_chars] + "……"
        lines.append(f"[第{index}轮] 用户：{turn.get('question', '')}")
        lines.append(f"助手：{answer}")
    return "\n".join(lines)
