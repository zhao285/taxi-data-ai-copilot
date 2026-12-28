"""MCP server exposing the taxi Agent's tools to MCP clients.

Run (stdio, for Claude Desktop / Cursor / other MCP clients):
    python mcp_server.py

Tools:
- search_metric_guidance: metric-card TF-IDF RAG (definitions + caveats);
- search_knowledge: vector SOP/docs RAG with citation ids;
- run_sql: guarded read-only SQL against the local SQLite demo data.

This is intentionally a thin adapter: safety checks live in ``generate_sql``
and RAG code lives in the modules already used by the in-process Agent, so
the MCP surface cannot bypass the SQL guard.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

import vector_rag
from generate_sql import extract_sql, run_select
from metric_retriever import search_metrics


mcp = MCPServer(
    name="taxi-ops-agent",
    instructions=(
        "网约车运营数据分析工具集（模拟数据，覆盖 2026-01-01 至 2026-03-31）。"
        "先用 search_metric_guidance 确认口径，再用 run_sql 查数；"
        "需要分析流程时用 search_knowledge。所有数据均为合成数据，不代表真实平台。"
    ),
)


@mcp.tool()
def search_metric_guidance(query: str, top_k: int = 3) -> dict[str, Any]:
    """检索指标口径卡：返回指标定义、SQL 规则和边界提醒，不返回数据值。"""
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "query 不能为空"}
    top_k = max(1, min(int(top_k), 5))
    hits = search_metrics(query, top_k=top_k)
    return {
        "ok": True,
        "query": query,
        "results": [
            {
                "id": hit["id"],
                "title": hit["title"],
                "score": hit["score"],
                "definition": hit.get("definition", ""),
                "caveats": hit.get("caveats", []),
            }
            for hit in hits
        ],
    }


@mcp.tool()
def search_knowledge(query: str, top_k: int = 3) -> dict[str, Any]:
    """检索运营 SOP 知识库（BGE 向量检索 + lexical fallback），返回 [K#] 引用片段。"""
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "query 不能为空"}
    top_k = max(1, min(int(top_k), 8))
    hits = vector_rag.search_knowledge(query, top_k=top_k)
    return {
        "ok": True,
        "query": query,
        "backend": hits[0]["backend"] if hits else vector_rag.index_info()["active_backend"],
        "results": hits,
    }


@mcp.tool()
def run_sql(sql: str) -> dict[str, Any]:
    """执行一条只读 SQLite SELECT/CTE 查询（仅 rides 表，最多 100 行；拒绝写操作）。"""
    try:
        clean_sql = extract_sql(sql or "")
        frame = run_select(clean_sql)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    rows = json.loads(frame.to_json(orient="records", force_ascii=False)) if not frame.empty else []
    return {
        "ok": True,
        "sql": clean_sql,
        "columns": list(frame.columns),
        "row_count": len(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    mcp.run("stdio")
