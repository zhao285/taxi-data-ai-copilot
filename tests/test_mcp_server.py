from __future__ import annotations

import asyncio
import json

import mcp_server


def _call(name: str, arguments: dict) -> dict:
    result = asyncio.run(mcp_server.mcp.call_tool(name, arguments))
    return json.loads(result.content[0].text)


def test_mcp_lists_three_tools():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {tool.name for tool in tools} == {
        "search_metric_guidance",
        "search_knowledge",
        "run_sql",
    }


def test_mcp_run_sql_is_read_only():
    ok = _call("run_sql", {"sql": "SELECT COUNT(*) AS n FROM rides"})
    assert ok["ok"] is True
    assert ok["rows"][0]["n"] == 5000

    blocked = _call("run_sql", {"sql": "DELETE FROM rides"})
    assert blocked["ok"] is False
    assert "error" in blocked


def test_mcp_knowledge_tool_returns_citations():
    result = _call("search_knowledge", {"query": "机场取消率怎么排查？", "top_k": 2})
    assert result["ok"] is True
    assert result["backend"] in {"dense", "lexical", "hybrid", "hybrid_rerank"}
    assert result["results"][0]["citation_id"] == "K1"
    assert "SOP" in result["results"][0]["title"]
