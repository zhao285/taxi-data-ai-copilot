"""Real Harbin taxi pilot assistant: natural language -> SQL or CLARIFY."""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assistant_v2 import parse_response  # noqa: E402
from generate_sql import make_client  # noqa: E402

DB_FILE = ROOT / "data" / "real_taxi.db"
PROMPT_FILE = ROOT / "prompts" / "real_taxi_v1.txt"


def load_system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


def load_schema_description() -> str:
    """The data-table section of the SQL prompt, for the answer writer."""
    prompt = load_system_prompt()
    start = prompt.index("【数据表（SQLite）】")
    end = prompt.index("【口径规则】")
    return prompt[start:end].strip()


def run_real_select(sql: str) -> pd.DataFrame:
    uri = DB_FILE.as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        cursor = conn.execute(sql)
        columns = [item[0] for item in cursor.description]
        rows = cursor.fetchmany(100)
    return pd.DataFrame(rows, columns=columns)


def ask_real_taxi(question: str) -> dict:
    client, model = make_client()
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": load_system_prompt()},
            {"role": "user", "content": question},
        ],
    )
    seconds = round(time.perf_counter() - started, 2)
    raw = response.choices[0].message.content or ""
    parsed = parse_response(raw)
    parsed.update(
        {
            "raw": raw,
            "model": model,
            "seconds": seconds,
            "usage": response.usage.model_dump() if getattr(response, "usage", None) is not None else None,
        }
    )
    return parsed
