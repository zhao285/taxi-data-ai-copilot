from __future__ import annotations

from fastapi.testclient import TestClient

import analytics
import api


client = TestClient(api.app)


def test_health_reports_v07_and_feature_flags():
    body = client.get("/health").json()
    assert body["version"] == "0.7.0"
    for feature in ("hybrid_rag", "claim_audit", "citation_repair", "sse"):
        assert feature in body["features"]


def test_ready_checks_database_and_knowledge_index():
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["ok"] is True
    assert body["checks"]["database"]["rows"] == 5000
    assert body["checks"]["knowledge_index"]["chunks"] == 18
    assert body["checks"]["knowledge_index"]["docs"] == 5


def test_ready_returns_503_when_database_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(analytics, "DB_FILE", tmp_path / "rides_missing.db")
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"]["ok"] is False
    assert body["checks"]["knowledge_index"]["ok"] is True


def test_ready_returns_503_when_knowledge_index_is_empty(monkeypatch):
    monkeypatch.setattr(
        api,
        "index_info",
        lambda: {"chunks": 0, "docs": 0, "active_backend": "lexical", "reranker_cached": False},
    )
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"]["ok"] is True
    assert body["checks"]["knowledge_index"]["ok"] is False


def test_auto_retrieval_falls_back_to_lexical_without_dense_model(monkeypatch):
    import vector_rag

    monkeypatch.setattr(vector_rag, "embeddings_available", lambda: False)
    monkeypatch.setattr(vector_rag, "_dense_model_cached", lambda: False)
    assert vector_rag._resolve_backend("auto") == "lexical"


def test_agent_response_keeps_claim_audit_and_citation_repair(monkeypatch):
    fake = {
        "request_id": "agt_contract_test",
        "answer": "机场取消率 9.00%。建议先按区域拆分。[K1]",
        "grounded": True,
        "claim_audit": {
            "claim_count": 2,
            "numeric_claims": 1,
            "numeric_claims_supported": 1,
            "numeric_support_rate": 1.0,
            "cited_claims": 1,
            "recommendation_claims": 1,
            "uncited_recommendations": 0,
            "claims": [{"index": 1, "kind": "numeric", "text": "机场取消率 9.00%。"}],
        },
        "citation_repair": {
            "attempted": True,
            "accepted": True,
            "before_uncited": 1,
            "after_uncited": 0,
        },
    }
    monkeypatch.setattr(api, "run_workflow", lambda *args, **kwargs: fake)
    response = client.post("/api/v1/agent/ask", json={"question": "机场取消率是多少？"})
    assert response.status_code == 200
    body = response.json()
    assert body["claim_audit"]["numeric_claims_supported"] == 1
    assert body["claim_audit"]["claims"][0]["kind"] == "numeric"
    assert body["citation_repair"]["accepted"] is True


def test_knowledge_search_exposes_hybrid_metadata_fields(monkeypatch):
    monkeypatch.setenv("TAXI_KB_EMBED_BACKEND", "lexical")
    response = client.get(
        "/api/v1/knowledge/search", params={"q": "机场订单取消率怎么排查？", "top_k": 2}
    )
    assert response.status_code == 200
    hit = response.json()["results"][0]
    for field in (
        "backend",
        "dense_score",
        "lexical_score",
        "rrf_score",
        "rerank_score",
        "rerank_backend",
    ):
        assert field in hit
