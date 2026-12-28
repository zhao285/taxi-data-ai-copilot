"""FastAPI service exposing the v0.6 taxi analytics assistant + Agent.

Run:
    uvicorn api:app --reload --port 8000
Interactive docs:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from api_models import (
    AskRequest,
    AskResponse,
    AgentAskRequest,
    AgentAskResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
    KnowledgeSearchResponse,
    MetricHit,
    MetricsSearchResponse,
    SessionResponse,
    WorkflowInfoResponse,
)
from feedback_store import add_feedback, feedback_stats
from metric_retriever import search_metrics
from pipeline import answer_question
from graph_workflow import run_workflow, workflow_mermaid
from session_store import get_session_turns
from vector_rag import index_info, search_knowledge


VERSION = "0.6.0"
app = FastAPI(
    title="网约车运营数据 AI 分析助手 API",
    description=(
        "口语化问题 -> 指标卡检索 -> SQL -> 只读执行 -> 回答 -> 反馈。"
        "v0.6：LangGraph 工作流 + Tool-calling Agent（RAG / 向量知识库 / 多轮记忆 / SSE）。"
        "全部数据为模拟数据；接口用于学习与作品集演示。"
    ),
    version=VERSION,
)


def _hits(question: str, top_k: int) -> list[dict[str, Any]]:
    return search_metrics(question, top_k=top_k)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "taxi-data-ai-copilot",
        "version": VERSION,
        "features": ["langgraph", "agent", "vector_rag", "memory", "sse", "mcp", "docker"],
    }


@app.post("/api/v1/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        result = answer_question(payload.question, top_k=payload.top_k)
    except Exception as exc:  # LLM/network/config error: don't echo secrets or keys
        raise HTTPException(status_code=502, detail=f"模型调用失败：{type(exc).__name__}") from exc
    return AskResponse(**result)


@app.post("/api/v1/agent/ask", response_model=AgentAskResponse)
def agent_ask(payload: AgentAskRequest) -> AgentAskResponse:
    """v0.6 默认入口：LangGraph 工作流（记忆 → 向量 RAG → Agent → 核验 → 记忆）。"""
    try:
        result = run_workflow(
            payload.question,
            max_steps=payload.max_steps,
            session_id=payload.session_id,
            memory_turns=payload.memory_turns,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent 模型调用失败：{type(exc).__name__}") from exc
    return AgentAskResponse(**result)


def _sse_encode(event: dict[str, Any]) -> str:
    event_name = str(event.get("type") or "message")
    return (
        f"event: {event_name}\n"
        f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
    )


async def _agent_event_stream(payload: AgentAskRequest):
    """Run the workflow in a worker thread and forward its events as SSE."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def emit(event: dict[str, Any]) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except RuntimeError:
            pass

    async def runner() -> None:
        try:
            await asyncio.to_thread(
                run_workflow,
                payload.question,
                max_steps=payload.max_steps,
                session_id=payload.session_id,
                memory_turns=payload.memory_turns,
                on_event=emit,
            )
        except Exception as exc:
            emit({"type": "error", "message": f"{type(exc).__name__}: Agent 调用失败"})
        finally:
            emit({"type": "done"})

    task = asyncio.create_task(runner())
    try:
        while True:
            event = await queue.get()
            yield _sse_encode(event)
            if event.get("type") == "done":
                break
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@app.post("/api/v1/agent/stream")
async def agent_stream(payload: AgentAskRequest) -> StreamingResponse:
    """实时事件流（SSE）：检索、工具调用、SQL 观察、回答、记忆保存逐步到达。"""
    return StreamingResponse(
        _agent_event_stream(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/agent/workflow", response_model=WorkflowInfoResponse)
def agent_workflow_info() -> WorkflowInfoResponse:
    """The LangGraph node list and Mermaid diagram for the current workflow."""
    try:
        mermaid = workflow_mermaid()
    except Exception:
        mermaid = ""
    return WorkflowInfoResponse(
        engine="langgraph",
        nodes=["memory", "knowledge", "agent", "verify", "persist"],
        mermaid=mermaid,
    )


@app.get("/api/v1/knowledge/search", response_model=KnowledgeSearchResponse)
def knowledge_search(
    q: str = Query(..., min_length=2, max_length=300),
    top_k: int = Query(default=3, ge=1, le=8),
) -> KnowledgeSearchResponse:
    """向量知识库检索：返回带 citation_id 的 SOP 片段。"""
    hits = search_knowledge(q.strip(), top_k=top_k)
    return KnowledgeSearchResponse(
        question=q.strip(),
        top_k=top_k,
        backend=(hits[0]["backend"] if hits else index_info()["active_backend"]),
        results=hits,  # type: ignore[arg-type]
    )


@app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
def session_detail(
    session_id: str,
    limit: int = Query(default=20, ge=1, le=100),
) -> SessionResponse:
    turns = get_session_turns(session_id, limit=limit)
    return SessionResponse(session_id=session_id, count=len(turns), turns=turns)  # type: ignore[arg-type]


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
