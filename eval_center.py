"""Read-only summary loader for the workbench evaluation-center view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
GITHUB_BLOBS = "https://github.com/zhao285/taxi-data-ai-copilot/blob/main/"
CURRENT_PYTEST_COUNT = 102

# These are the locally verifiable pretest records in docs/. Do not inflate to
# "10 users" unless raw records exist and are added to the repository.
USER_PRETEST = {
    "participants": 2,
    "records": 24,
    "summary": "P1 12 条预试 + Q1 12 条 v0.3 记录（2 位匿名参与者）",
    "issues": "发现“过度澄清”和“该答未答”2 类问题；修改提示词/规则后复测",
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_eval_summary() -> dict[str, Any]:
    """Load the newest committed Agent / retrieval evaluations."""
    agent = _read_json(ROOT / "docs" / "eval_agent_v07.json")
    agent_version = "v0.7"
    if not agent:
        agent = _read_json(ROOT / "docs" / "eval_agent_v06.json")
        agent_version = "v0.6"
    rag = _read_json(ROOT / "docs" / "eval_rag_v07.json")
    knowledge_version = "v0.7"
    if rag:
        knowledge = {}
        for key, value in rag.get("results", {}).items():
            doc = value.get("doc", {})
            chunk = value.get("chunk", {})
            knowledge[key] = {
                "n": doc.get("n"),
                "top1": doc.get("top1"),
                "top3": doc.get("top3"),
                "mrr": doc.get("mrr"),
                "chunk_n": chunk.get("n"),
                "chunk_top1": chunk.get("top1"),
                "chunk_top3": chunk.get("top3"),
                "chunk_mrr": chunk.get("mrr"),
                "actual_backends": value.get("actual_backends", []),
                "rerank_backends": value.get("rerank_backends", []),
            }
        knowledge_note = rag.get("note", "")
        knowledge_index = rag.get("index", {})
    else:
        old = _read_json(ROOT / "docs" / "eval_knowledge_v06.json")
        knowledge_version = "v0.6"
        knowledge = {
            key: {k: v for k, v in value.items() if k != "rows"}
            for key, value in old.get("results", {}).items()
        }
        knowledge_note = old.get("note", "")
        knowledge_index = old.get("index", {})

    return {
        "agent": agent.get("summary", {}),
        "agent_records": agent.get("records", []),
        "agent_generated_at": agent.get("generated_at", ""),
        "agent_note": agent.get("note", ""),
        "agent_version": agent_version,
        "knowledge": knowledge,
        "knowledge_version": knowledge_version,
        "knowledge_note": knowledge_note,
        "knowledge_index": knowledge_index,
        "pytest_count": CURRENT_PYTEST_COUNT,
        "user_pretest": USER_PRETEST,
    }


def link(name: str) -> str:
    """GitHub link for a repository-relative document path."""
    return GITHUB_BLOBS + name
