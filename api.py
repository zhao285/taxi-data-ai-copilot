"""FastAPI service exposing the v0.5 taxi analytics assistant + Agent.

Run:
    uvicorn api:app --reload --port 8000
Interactive docs:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query

from api_models import (
    AskRequest,
    AskResponse,
    AgentAskRequest,
    AgentAskResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
    MetricHit,
    MetricsSearchResponse,
)
from feedback_store import add_feedback, feedback_stats
from metric_retriever import search_metrics
from pipeline import answer_question
from agent import run_agent


VERSION = "0.5.0"
app = FastAPI(
    title="网约车运营数据 AI 分析助手 API",
    description=(
        "口语化问题 -> 指标卡检索 -> SQL -> 只读执行 -> 回答 -> 反馈。"
        "也提供 Tool-calling Agent：/api/v1/agent/ask。"
        "全部数据为模拟数据；接口用于学习与作品集演示。"
    ),
    version=VERSION,
)


def _hits(question: str, top_k: int) -> list[dict[str, Any]]:
    return search_metrics(question, top_k=top_k)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "taxi-data-ai-copilot", "version": VERSION}


@app.post("/api/v1/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        result = answer_question(payload.question, top_k=payload.top_k)
    except Exception as exc:  # LLM/network/config error: don't echo secrets or keys
        raise HTTPException(status_code=502, detail=f"模型调用失败：{type(exc).__name__}") from exc
    return AskResponse(**result)


@app.post("/api/v1/agent/ask", response_model=AgentAskResponse)
def agent_ask(payload: AgentAskRequest) -> AgentAskResponse:
    """多步工具调用 Agent：指标检索 → 多次只读 SQL → 最终结论 + trace。"""
    try:
        result = run_agent(payload.question, max_steps=payload.max_steps)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent 模型调用失败：{type(exc).__name__}") from exc
    return AgentAskResponse(**result)


@app.get("/api/v1/metrics/search", response_model=MetricsSearchResponse)
def metrics_search(
    q: str = Query(..., min_length=2, max_length=300, description="用于检索指标卡的问题"),
    top_k: int = Query(default=3, ge=1, le=8),
) -> MetricsSearchResponse:
    results = _hits(q.strip(), top_k)
    return MetricsSearchResponse(
        question=q.strip(),
        top_k=top_k,
        results=[MetricHit(**hit) for hit in results],
    )


@app.post("/api/v1/feedback", response_model=FeedbackResponse)
def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    row = add_feedback(
        request_id=payload.request_id,
        helpful=payload.helpful,
        comment=payload.comment,
    )
    return FeedbackResponse(**row)


@app.get("/api/v1/feedback/stats", response_model=FeedbackStatsResponse)
def get_feedback_stats() -> FeedbackStatsResponse:
    return FeedbackStatsResponse(**feedback_stats())
