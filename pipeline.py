"""Orchestration for one question: retrieval -> SQL -> execute -> answer -> log.

This keeps the Streamlit demo, CLI and FastAPI service on the same chain.
The helper functions are module-level so tests can monkeypatch the LLM
functions without touching the network.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import pandas as pd

from answer_layer import generate_answer
from assistant_v2 import ask_v2
from generate_sql import run_select
from observability import append_request_log


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a small result frame to JSON-safe records (NaN -> null)."""
    if df.empty:
        return []
    # to_json handles numpy scalar types and NaN; keep the original Chinese text.
    return json.loads(df.to_json(orient="records", force_ascii=False))


def answer_question(question: str, top_k: int = 3) -> dict[str, Any]:
    """Run the full v0.4 chain and return a JSON-serializable dict.

    ``top_k=0`` and an empty ``retrieval`` list still produce a usable answer;
    this option is useful for an ablation or for a no-network unit test.
    """
    request_id = "req_" + uuid.uuid4().hex[:12]
    started = time.perf_counter()
    question = (question or "").strip()

    if not question:
        raise ValueError("question must not be empty")

    try:
        response = ask_v2(question, top_k=top_k)
    except Exception:
        # Keep a trace of failed LLM calls without swallowing the exception
        # for API callers; API maps it to a 502.
        append_request_log(
            {
                "request_id": request_id,
                "question": question,
                "type": "error",
                "stage": "sql_generation",
                "top_k": top_k,
                "retrieval_ids": [],
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
        raise

    retrieval = response.get("retrieval") or []
    timings = {
        "sql_gen_ms": round(float(response.get("seconds") or 0) * 1000, 1),
    }
    result: dict[str, Any] = {
        "request_id": request_id,
        "type": response["type"],
        "answer": None,
        "sql": response.get("sql"),
        "message": response.get("message"),
        "grounded": None,
        "ungrounded_numbers": [],
        "error": None,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "retrieval": retrieval,
        "timings_ms": timings,
        "model": response.get("model"),
        "usage": {"sql": response.get("usage")},
    }

    if response["type"] == "sql":
        sql = response["sql"]
        executed = time.perf_counter()
        try:
            df = run_select(sql)
        except Exception as exc:
            result.update(
                {
                    "type": "invalid",
                    "error": f"SQL 执行失败：{exc}",
                    "message": "模型生成了 SQL，但只读执行失败；请换一种问法或查看错误信息。",
                    "timings_ms": {
                        **result["timings_ms"],
                        "execute_ms": round((time.perf_counter() - executed) * 1000, 1),
                        "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                }
            )
            _log_result(result, question, top_k, started)
            return result

        result["columns"] = list(df.columns)
        result["rows"] = _records(df)
        result["row_count"] = len(df)
        result["timings_ms"]["execute_ms"] = round((time.perf_counter() - executed) * 1000, 1)

        generated = time.perf_counter()
        try:
            answer = generate_answer(question, sql, df)
        except Exception as exc:
            result["error"] = f"回答层生成失败：{exc}"
            result["message"] = "SQL 已执行，但回答层生成失败；可查看表格与 SQL。"
            result["timings_ms"]["answer_gen_ms"] = round(
                (time.perf_counter() - generated) * 1000, 1
            )
        else:
            result["timings_ms"]["answer_gen_ms"] = round(
                (time.perf_counter() - generated) * 1000, 1
            )
            result.update(
                {
                    "answer": answer["answer"],
                    "grounded": answer["grounded"],
                    "ungrounded_numbers": answer["ungrounded_numbers"],
                    "usage": {
                        "sql": response.get("usage"),
                        "answer": answer.get("usage"),
                    },
                }
            )
    elif response["type"] == "clarify":
        result["message"] = response.get("message")
    else:
        result["message"] = response.get("message") or "模型回复格式无法解析"

    result["timings_ms"]["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    _log_result(result, question, top_k, started)
    return result


def _log_result(
    result: dict[str, Any],
    question: str,
    top_k: int,
    started: float,
) -> None:
    """Write metadata (not answer text) to the local JSONL request log."""
    try:
        append_request_log(
            {
                "request_id": result["request_id"],
                "question": question,
                "type": result["type"],
                "top_k": top_k,
                "retrieval_ids": [item["id"] for item in result.get("retrieval", [])],
                "row_count": result.get("row_count", 0),
                "grounded": result.get("grounded"),
                "sql_chars": len(result.get("sql") or ""),
                "answer_chars": len(result.get("answer") or ""),
                "timings_ms": result.get("timings_ms", {}),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "error": result.get("error"),
            }
        )
    except OSError:
        # Logging must never break a user-facing answer.
        pass
