from __future__ import annotations

import pandas as pd
import pytest

import pipeline


def _sql_response():
    return {
        "type": "sql",
        "sql": "SELECT hour, COUNT(*) AS order_count FROM rides GROUP BY hour",
        "message": None,
        "raw": "SQL: ...",
        "model": "fake-model",
        "seconds": 0.12,
        "usage": {"total_tokens": 10},
        "retrieval": [{"id": "hour_pattern", "title": "分时段订单规律", "score": 0.1}],
    }


def test_pipeline_happy_path(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(pipeline, "ask_v2", lambda q, top_k=3: _sql_response())
    monkeypatch.setattr(
        pipeline,
        "run_select",
        lambda sql: pd.DataFrame([{"hour": 18, "order_count": 447}]),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        lambda q, sql, df: {
            "answer": "18 点订单最多，447 单。",
            "grounded": True,
            "ungrounded_numbers": [],
            "usage": {"total_tokens": 7},
        },
    )
    original_log = pipeline.append_request_log

    def capture(record):
        calls["record"] = record
        return original_log(record)

    monkeypatch.setattr(pipeline, "append_request_log", capture)

    out = pipeline.answer_question("哪个小时订单最多？", top_k=3)
    assert out["type"] == "sql"
    assert out["answer"].startswith("18 点")
    assert out["row_count"] == 1
    assert out["rows"] == [{"hour": 18, "order_count": 447}]
    assert out["retrieval"][0]["id"] == "hour_pattern"
    assert "total_ms" in out["timings_ms"]
    assert calls["record"]["request_id"] == out["request_id"]


def test_pipeline_clarify_does_not_run_sql(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(
        pipeline,
        "ask_v2",
        lambda q, top_k=3: {
            "type": "clarify",
            "sql": None,
            "message": "请说明时间范围。",
            "raw": "CLARIFY: ...",
            "model": "fake-model",
            "seconds": 0.05,
            "usage": None,
            "retrieval": [],
        },
    )
    monkeypatch.setattr(pipeline, "run_select", lambda sql: pytest.fail("should not execute SQL"))
    out = pipeline.answer_question("最近怎么样？", top_k=0)
    assert out["type"] == "clarify"
    assert out["answer"] is None
    assert out["message"] == "请说明时间范围。"


def test_pipeline_sql_failure_is_captured(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(pipeline, "ask_v2", lambda q, top_k=3: _sql_response())
    monkeypatch.setattr(pipeline, "run_select", lambda sql: (_ for _ in ()).throw(RuntimeError("boom")))
    out = pipeline.answer_question("哪个小时订单最多？")
    assert out["type"] == "invalid"
    assert "SQL 执行失败" in out["error"]
