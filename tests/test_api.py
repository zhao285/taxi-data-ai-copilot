from __future__ import annotations

from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "0.6.0"
    assert "sse" in body["features"]


def test_metrics_search_endpoint():
    response = client.get("/api/v1/metrics/search", params={"q": "下雪天取消率是多少？", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["id"] == "cancel_rate"


def test_ask_endpoint_success(monkeypatch):
    fake = {
        "request_id": "req_test123456",
        "type": "sql",
        "answer": "18 点订单最多，447 单。",
        "sql": "SELECT hour, COUNT(*) FROM rides GROUP BY hour",
        "message": None,
        "grounded": True,
        "ungrounded_numbers": [],
        "error": None,
        "columns": ["hour", "order_count"],
        "rows": [{"hour": 18, "order_count": 447}],
        "row_count": 1,
        "retrieval": [],
        "timings_ms": {"total_ms": 1.0},
        "model": "fake",
        "usage": None,
    }
    monkeypatch.setattr(api, "answer_question", lambda question, top_k=3: fake)
    response = client.post("/api/v1/ask", json={"question": " 哪个小时订单最多？ "})
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "req_test123456"
    assert body["answer"].startswith("18 点")
    assert body["row_count"] == 1


def test_ask_validation_and_upstream_failure(monkeypatch):
    assert client.post("/api/v1/ask", json={"question": " "}).status_code == 422

    def boom(question, top_k=3):
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(api, "answer_question", boom)
    response = client.post("/api/v1/ask", json={"question": "哪个小时订单最多？"})
    assert response.status_code == 502
    assert "模型调用失败" in response.json()["detail"]
    assert "upstream unavailable" not in response.json()["detail"]


def test_feedback_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("TAXI_FEEDBACK_DB", str(tmp_path / "feedback.db"))
    response = client.post(
        "/api/v1/feedback",
        json={"request_id": "req_test123456", "helpful": True, "comment": "回答清楚"},
    )
    assert response.status_code == 200
    assert response.json()["helpful"] is True
    stats = client.get("/api/v1/feedback/stats")
    assert stats.status_code == 200
    assert stats.json()["total"] == 1
    assert stats.json()["helpful"] == 1


def test_agent_endpoint_success(monkeypatch):
    fake = {
        "request_id": "agt_test123456",
        "answer": "取消率最高的是 12 点，约 11.11%。",
        "grounded": True,
        "ungrounded_numbers": [],
        "trace": [
            {"step": 1, "tool": "search_metric_guidance", "ok": True},
            {"step": 2, "tool": "run_sql", "ok": True, "row_count": 1},
        ],
        "retrieval": [],
        "timings_ms": {"total_ms": 1.0},
        "model": "fake",
        "usage": None,
        "steps": 3,
        "error": None,
        "session_id": "sess_test1234",
        "memory_used": 0,
        "memory_saved": True,
        "knowledge": [],
        "citations_used": [],
        "workflow_trace": ["memory", "knowledge", "agent", "verify", "persist"],
        "engine": "langgraph",
    }
    monkeypatch.setattr(api, "run_workflow", lambda *args, **kwargs: fake)
    response = client.post(
        "/api/v1/agent/ask",
        json={"question": "哪个小时的订单取消率最高？", "max_steps": 4, "session_id": "sess_test1234"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "agt_test123456"
    assert body["grounded"] is True
    assert [s["tool"] for s in body["trace"]] == ["search_metric_guidance", "run_sql"]
    assert body["engine"] == "langgraph"
    assert body["session_id"] == "sess_test1234"


def test_agent_endpoint_validation_and_failure(monkeypatch):
    assert client.post("/api/v1/agent/ask", json={"question": " "}).status_code == 422
    assert client.post("/api/v1/agent/ask", json={"question": "测试问题", "max_steps": 99}).status_code == 422

    def boom(*args, **kwargs):
        raise RuntimeError("agent upstream unavailable")

    monkeypatch.setattr(api, "run_workflow", boom)
    response = client.post("/api/v1/agent/ask", json={"question": "测试一个问题"})
    assert response.status_code == 502
    assert "Agent 模型调用失败" in response.json()["detail"]


def test_knowledge_search_endpoint(monkeypatch):
    monkeypatch.setenv("TAXI_KB_EMBED_BACKEND", "lexical")
    response = client.get("/api/v1/knowledge/search", params={"q": "机场订单取消率怎么排查？", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["backend"] == "lexical"
    assert body["results"][0]["citation_id"] == "K1"
    assert "SOP" in body["results"][0]["title"]


def test_workflow_info_endpoint():
    response = client.get("/api/v1/agent/workflow")
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "langgraph"
    assert body["nodes"][0] == "memory"
    assert "agent" in body["nodes"]
    assert "mermaid" in body["mermaid"].lower() or "flowchart" in body["mermaid"].lower()


def test_agent_stream_endpoint(monkeypatch):
    def fake_workflow(question, **kwargs):
        emit = kwargs["on_event"]
        emit({"type": "workflow_started", "question": question, "request_id": "agt_stream"})
        emit({"type": "knowledge_retrieved", "count": 1})
        emit({"type": "workflow_completed", "answer": "12 点最高", "grounded": True})
        return {"answer": "12 点最高"}

    monkeypatch.setattr(api, "run_workflow", fake_workflow)
    with client.stream(
        "POST",
        "/api/v1/agent/stream",
        json={"question": "哪个小时取消率最高？", "max_steps": 3},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    assert "event: workflow_started" in body
    assert "event: knowledge_retrieved" in body
    assert "event: workflow_completed" in body
    assert "event: done" in body
    assert '"answer": "12 点最高"' in body


def test_session_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("TAXI_SESSION_DB", str(tmp_path / "sessions.db"))
    from session_store import save_turn

    save_turn("sess_api_test", "机场取消率是多少？", "9.00%", request_id="agt_1", grounded=True)
    response = client.get("/api/v1/sessions/sess_api_test")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["turns"][0]["question"] == "机场取消率是多少？"
