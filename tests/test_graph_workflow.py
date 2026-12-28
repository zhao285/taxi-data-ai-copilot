from __future__ import annotations

import pandas as pd

import agent
import graph_workflow
from tests.helpers import FakeClient, answer_script, response, tool_call


def test_workflow_happy_path_saves_memory_and_citations(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_SESSION_DB", str(tmp_path / "sessions.db"))
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setenv("TAXI_KB_EMBED_BACKEND", "lexical")
    monkeypatch.setattr(agent, "run_select", lambda sql: pd.DataFrame([{"hour": 12, "cancel_rate_pct": 11.11}]))
    events = []
    client = FakeClient(answer_script("取消率最高的是 12 点，约 11.11% [K1]。"))
    out = graph_workflow.run_workflow(
        "哪个小时的订单取消率最高？",
        client=client,
        model="fake",
        on_event=events.append,
    )

    assert out["engine"] == "langgraph"
    assert out["workflow_trace"] == ["memory", "knowledge", "agent", "verify", "persist"]
    assert out["grounded"] is True
    assert out["citations_used"] == ["K1"]
    assert out["session_id"].startswith("sess_")
    assert out["memory_saved"] is True
    assert out["memory_used"] == 0
    assert out["knowledge_backend"] == "lexical"
    assert out["knowledge"]
    assert out["trace"][0]["tool"] == "search_metric_guidance"
    event_types = [event["type"] for event in events]
    assert event_types[0] == "workflow_started"
    for name in ("memory_loaded", "knowledge_retrieved", "tool_start", "tool_result", "verify_completed", "memory_saved", "workflow_completed"):
        assert name in event_types
    # The second call must carry the first turn into the system prompt.
    second_client = FakeClient(answer_script("第二次回答。"))
    second = graph_workflow.run_workflow(
        "那快车呢？",
        session_id=out["session_id"],
        client=second_client,
        model="fake",
    )
    assert second["memory_used"] == 1
    system_prompt = second_client.completions.calls[0]["messages"][0]["content"]
    assert "同一会话最近对话" in system_prompt
    assert "哪个小时的订单取消率最高？" in system_prompt
    assert "旧数字不是本轮证据" in system_prompt


def test_workflow_without_persistence_does_not_save(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_SESSION_DB", str(tmp_path / "sessions.db"))
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setenv("TAXI_KB_EMBED_BACKEND", "lexical")
    monkeypatch.setattr(agent, "run_select", lambda sql: pd.DataFrame([{"hour": 12, "cancel_rate_pct": 11.11}]))
    out = graph_workflow.run_workflow(
        "哪个小时取消率最高？",
        persist=False,
        client=FakeClient(answer_script()),
        model="fake",
    )
    assert out["session_id"] is None
    assert out["memory_saved"] is False
    assert out["memory_used"] == 0


def test_workflow_mermaid_contains_nodes():
    mermaid = graph_workflow.workflow_mermaid()
    for node in ("memory", "knowledge", "agent", "verify", "persist"):
        assert node in mermaid
