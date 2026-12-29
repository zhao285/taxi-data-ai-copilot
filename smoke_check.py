"""Offline release smoke check (no LLM/network required).

Run after pytest and before deploying:

    python smoke_check.py

It verifies core artifacts, starts the FastAPI ASGI app through TestClient,
checks liveness/readiness, knowledge and metric retrieval, workflow metadata,
request validation and the v0.7 API contract.  Exit code 1 means do not deploy.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import api


ROOT = Path(__file__).resolve().parent
REQUIRED_ARTIFACTS = (
    "data/rides.db",
    "knowledge/knowledge_chunks.json",
    "docs/eval_agent_v07.json",
    "docs/eval_rag_v07.json",
    "docs/eval_claim_audit_v07.json",
)


def run_checks() -> tuple[list[str], list[str]]:
    passed: list[str] = []
    failed: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            passed.append(name)
        else:
            failed.append(f"{name}: {detail}")

    for relative in REQUIRED_ARTIFACTS:
        check(f"artifact exists: {relative}", (ROOT / relative).is_file(), "missing file")

    try:
        eval_agent = json.loads((ROOT / "docs" / "eval_agent_v07.json").read_text(encoding="utf-8"))
        summary = eval_agent.get("summary", {})
        check(
            "eval_agent artifact has cases and pass count",
            int(summary.get("cases", 0)) >= 50 and int(summary.get("passed", 0)) > 0,
            f"cases={summary.get('cases')} passed={summary.get('passed')}",
        )
        rag = json.loads((ROOT / "docs" / "eval_rag_v07.json").read_text(encoding="utf-8"))
        check(
            "eval_rag artifact has hybrid and dense results",
            {"dense", "hybrid"} <= set(rag.get("results", {})),
            f"results={sorted(rag.get('results', {}))}",
        )
    except (OSError, json.JSONDecodeError) as exc:
        failed.append(f"eval artifact parse: {type(exc).__name__}")

    client = TestClient(api.app)

    health = client.get("/health")
    health_body = health.json() if health.status_code == 200 else {}
    check("GET /health -> 200", health.status_code == 200, f"status={health.status_code}")
    check("health version is 0.7.0", health_body.get("version") == "0.7.0", str(health_body.get("version")))
    check(
        "health exposes hybrid/claim/citation features",
        {"hybrid_rag", "claim_audit", "citation_repair"} <= set(health_body.get("features", [])),
        str(health_body.get("features")),
    )

    ready = client.get("/ready")
    ready_body = ready.json() if ready.status_code in (200, 503) else {}
    check("GET /ready -> 200", ready.status_code == 200, f"status={ready.status_code}")
    check(
        "ready database has 5000 rows",
        ready_body.get("checks", {}).get("database", {}).get("rows") == 5000,
        str(ready_body.get("checks", {}).get("database")),
    )
    check(
        "ready knowledge index has 18 chunks",
        ready_body.get("checks", {}).get("knowledge_index", {}).get("chunks") == 18,
        str(ready_body.get("checks", {}).get("knowledge_index")),
    )

    knowledge = client.get(
        "/api/v1/knowledge/search",
        params={"q": "机场订单取消率怎么排查？", "top_k": 3},
    )
    knowledge_body = knowledge.json() if knowledge.status_code == 200 else {}
    hits = knowledge_body.get("results", [])
    check("GET /api/v1/knowledge/search -> 200 + 3 hits", knowledge.status_code == 200 and len(hits) == 3, f"status={knowledge.status_code} hits={len(hits)}")
    check(
        "knowledge hit has citation and hybrid metadata fields",
        bool(hits)
        and hits[0].get("citation_id") == "K1"
        and {"backend", "rrf_score", "rerank_backend"} <= set(hits[0]),
        str(hits[0].keys() if hits else []),
    )

    metrics = client.get("/api/v1/metrics/search", params={"q": "取消率", "top_k": 3})
    metrics_body = metrics.json() if metrics.status_code == 200 else {}
    check(
        "GET /api/v1/metrics/search -> 200 + cancel_rate first",
        metrics.status_code == 200
        and bool(metrics_body.get("results"))
        and metrics_body["results"][0].get("id") == "cancel_rate",
        f"status={metrics.status_code}",
    )

    workflow = client.get("/api/v1/agent/workflow")
    workflow_body = workflow.json() if workflow.status_code == 200 else {}
    check(
        "GET /api/v1/agent/workflow -> 200 + nodes",
        workflow.status_code == 200
        and workflow_body.get("nodes") == ["memory", "knowledge", "agent", "verify", "persist"],
        f"status={workflow.status_code}",
    )

    invalid = client.post(
        "/api/v1/agent/ask",
        json={"question": "测试问题", "max_steps": 99},
    )
    check("invalid max_steps -> 422 (no LLM call)", invalid.status_code == 422, f"status={invalid.status_code}")

    openapi = api.app.openapi()
    agent_schema = openapi.get("components", {}).get("schemas", {}).get("AgentAskResponse", {})
    properties = agent_schema.get("properties", {})
    check(
        "OpenAPI AgentAskResponse includes claim_audit/citation_repair",
        {"claim_audit", "citation_repair"} <= set(properties),
        str(sorted(properties)),
    )
    check("OpenAPI exposes /ready", "/ready" in openapi.get("paths", {}), "missing /ready")

    return passed, failed


def main() -> int:
    passed, failed = run_checks()
    for name in passed:
        print(f"[ok] {name}")
    for problem in failed:
        print(f"[FAIL] {problem}")
    print(f"\n{len(passed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
