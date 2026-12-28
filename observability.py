"""Minimal structured request logging for the v0.4 API/pipeline.

Logs are local JSONL files (one JSON object per request).  They contain
request metadata, timings and eval-related flags; no API keys or raw LLM
credentials are ever written.  Set ``TAXI_REQUEST_LOG`` to override the
default path (used by tests).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = ROOT / "logs" / "requests.jsonl"


def get_log_path() -> Path:
    return Path(os.getenv("TAXI_REQUEST_LOG", str(DEFAULT_LOG_PATH)))


def append_request_log(record: dict[str, Any]) -> str:
    """Append one JSONL record and return the path used."""
    path = get_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    enriched = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        **record,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(enriched, ensure_ascii=False, default=str) + "\n")
    return str(path)
