"""Read-only summary loader for the workbench evaluation-center view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
GITHUB_BLOBS = "https://github.com/zhao285/taxi-data-ai-copilot/blob/main/"
CURRENT_PYTEST_COUNT = 78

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
    """Load the newest committed Agent evaluation plus the v0.6 knowledge summary."""
    agent = _read_json(ROOT / "docs" / "eval_agent_v07.json")
    agent_version = "v0.7"
    if not agent:
        agent = _read_json(ROOT / "docs" / "eval_agent_v06.json")
        agent_version = "v0.6"
    knowledge = _read_json(ROOT / "docs" / "eval_knowledge_v06.json")

    return {
        "agent": agent.get("summary", {}),
        "agent_records": agent.get("records", []),
        "agent_generated_at": agent.get("generated_at", ""),
        "agent_note": agent.get("note", ""),
        "agent_version": agent_version,
        "knowledge": {
            key: {
                k: v for k, v in value.items() if k != "rows"
            }
            for key, value in knowledge.get("results", {}).items()
        },
        "knowledge_note": knowledge.get("note", ""),
        "knowledge_index": knowledge.get("index", {}),
        "pytest_count": CURRENT_PYTEST_COUNT,
        "user_pretest": USER_PRETEST,
    }


def link(name: str) -> str:
    """GitHub link for a repository-relative document path."""
    return GITHUB_BLOBS + name
