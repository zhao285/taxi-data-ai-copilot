"""v0.6 LangGraph orchestration around the v0.5 tool-calling Agent.

Why LangGraph instead of only the hand-written loop?
The Agent loop decides *which tool to call*; the workflow decides *what must
happen around every question* in a repeatable order:

    load memory -> vector-retrieve SOPs -> run Agent loop -> verify citations
    -> save memory

The graph makes those stages explicit and inspectable, so a new step (e.g.
human approval or a different retrieval channel) can be added as a node
without growing one large function.  The tool-calling loop itself is kept in
``agent.py`` so tool safety/tests stay in one place.

Events are emitted through ``on_event`` for the SSE endpoint and Streamlit.
Every node also records its name in ``workflow_trace``.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

import agent
import vector_rag
from session_store import format_history_for_prompt, load_recent_turns, save_turn


class WorkflowState(TypedDict, total=False):
    request_id: str
    session_id: str | None
    question: str
    max_steps: int
    max_tool_calls: int
    memory_turns: int
    persist: bool
    history: list[dict[str, Any]]
    memory_used: int
    knowledge_hits: list[dict[str, Any]]
    knowledge_backend: str | None
    knowledge_ms: float
    knowledge_index: dict[str, Any]
    agent_result: dict[str, Any]
    workflow_trace: list[str]
    citations_used: list[str]
    invalid_citations: list[str]
    memory_saved: bool
    error: str | None


def _emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        pass


def build_workflow(client=None, model: str | None = None, on_event=None):
    """Compile the LangGraph state machine for one workflow run."""

    def emit(event: dict[str, Any]) -> None:
        _emit(on_event, event)

    def memory_node(state: WorkflowState) -> WorkflowState:
        session_id = state.get("session_id")
        history = (
            load_recent_turns(session_id, limit=int(state.get("memory_turns", 3)))
            if session_id and state.get("persist", True)
            else []
        )
        emit(
            {
                "type": "memory_loaded",
                "turns": len(history),
                "questions": [turn.get("question", "")[:80] for turn in history],
            }
        )
        return {
            "history": history,
            "memory_used": len(history),
            "workflow_trace": state.get("workflow_trace", []) + ["memory"],
        }

    def knowledge_node(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        try:
            hits = vector_rag.search_knowledge(state["question"], top_k=3)
            backend = hits[0]["backend"] if hits else vector_rag.index_info()["active_backend"]
        except Exception:
            hits = []
            backend = None
        knowledge_ms = round((time.perf_counter() - started) * 1000, 1)
        emit(
            {
                "type": "knowledge_retrieved",
                "backend": backend,
                "count": len(hits),
                "duration_ms": knowledge_ms,
                "citations": [
                    {
                        "citation_id": hit["citation_id"],
                        "title": hit["title"],
                        "heading": hit["heading"],
                        "score": hit["score"],
                    }
                    for hit in hits
                ],
            }
        )
        return {
            "knowledge_hits": hits,
            "knowledge_backend": backend,
            "knowledge_ms": knowledge_ms,
            "knowledge_index": vector_rag.index_info(),
            "workflow_trace": state.get("workflow_trace", []) + ["knowledge"],
        }

    def agent_node(state: WorkflowState) -> WorkflowState:
        result = agent.run_agent(
            state["question"],
            max_steps=int(state.get("max_steps", 6)),
            max_tool_calls=int(state.get("max_tool_calls", 8)),
            client=client,
            model=model,
            request_id=state["request_id"],
            prior_turns=state.get("history", []),
            knowledge_hits=state.get("knowledge_hits", []),
            session_id=state.get("session_id"),
            on_event=emit,
        )
        return {
            "agent_result": result,
            "workflow_trace": state.get("workflow_trace", []) + ["agent"],
        }

    def verify_node(state: WorkflowState) -> WorkflowState:
        result = state.get("agent_result", {})
        valid_ids = {hit["citation_id"] for hit in state.get("knowledge_hits", [])}
        used = [cid for cid in result.get("citations_used", []) if cid in valid_ids]
        invalid = [cid for cid in result.get("citations_used", []) if cid not in valid_ids]
        emit(
            {
                "type": "verify_completed",
                "grounded": result.get("grounded"),
                "citations_used": used,
                "invalid_citations": invalid,
                "ungrounded_numbers": result.get("ungrounded_numbers", []),
            }
        )
        return {
            "citations_used": used,
            "invalid_citations": invalid,
            "workflow_trace": state.get("workflow_trace", []) + ["verify"],
        }

    def persist_node(state: WorkflowState) -> WorkflowState:
        result = state.get("agent_result", {})
        saved = False
        session_id = state.get("session_id")
        if state.get("persist", True) and session_id and result.get("answer"):
            used = set(state.get("citations_used", []))
            knowledge_ids = [
                hit["chunk_id"]
                for hit in state.get("knowledge_hits", [])
                if hit["citation_id"] in used
            ]
            save_turn(
                session_id,
                state["question"],
                result["answer"],
                request_id=state["request_id"],
                grounded=result.get("grounded"),
                knowledge_ids=knowledge_ids,
            )
            saved = True
        emit({"type": "memory_saved", "saved": saved, "session_id": session_id})
        return {
            "memory_saved": saved,
            "workflow_trace": state.get("workflow_trace", []) + ["persist"],
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("memory", memory_node)
    graph.add_node("knowledge", knowledge_node)
    graph.add_node("agent", agent_node)
    graph.add_node("verify", verify_node)
    graph.add_node("persist", persist_node)
    graph.add_edge(START, "memory")
    graph.add_edge("memory", "knowledge")
    graph.add_edge("knowledge", "agent")
    graph.add_edge("agent", "verify")
    graph.add_edge("verify", "persist")
    graph.add_edge("persist", END)
    return graph.compile()


def run_workflow(
    question: str,
    *,
    session_id: str | None = None,
    max_steps: int = 6,
    max_tool_calls: int = 8,
    memory_turns: int = 3,
    persist: bool = True,
    client=None,
    model: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the full v0.6 LangGraph workflow and return a JSON-safe result."""
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    started = time.perf_counter()
    request_id = "agt_" + uuid.uuid4().hex[:12]
    requested_session = (session_id or "").strip()
    run_session = requested_session or ("sess_" + uuid.uuid4().hex[:10] if persist else None)

    def emit(event: dict[str, Any]) -> None:
        payload = {"request_id": request_id, **event}
        if run_session and "session_id" not in payload:
            payload["session_id"] = run_session
        _emit(on_event, payload)

    emit(
        {
            "type": "workflow_started",
            "question": question,
            "max_steps": max_steps,
            "memory_turns": memory_turns,
        }
    )
    initial: WorkflowState = {
        "request_id": request_id,
        "session_id": run_session,
        "question": question,
        "max_steps": max_steps,
        "max_tool_calls": max_tool_calls,
        "memory_turns": memory_turns,
        "persist": persist,
        "workflow_trace": [],
    }
    try:
        compiled = build_workflow(client=client, model=model, on_event=emit)
        final = compiled.invoke(initial, config={"recursion_limit": 40})
    except Exception as exc:
        emit({"type": "workflow_error", "error": f"{type(exc).__name__}: {exc}"})
        raise

    agent_result = dict(final.get("agent_result") or {})
    overall_ms = round((time.perf_counter() - started) * 1000, 1)
    timings = dict(agent_result.get("timings_ms") or {})
    timings.update(
        {
            "knowledge_ms": final.get("knowledge_ms", 0.0),
            "workflow_ms": overall_ms,
        }
    )
    result: dict[str, Any] = {
        **agent_result,
        "request_id": request_id,
        "session_id": run_session if persist else final.get("session_id"),
        "memory_used": int(final.get("memory_used", 0)),
        "memory_saved": bool(final.get("memory_saved", False)),
        "knowledge": final.get("knowledge_hits", []),
        "knowledge_backend": final.get("knowledge_backend"),
        "knowledge_index": final.get("knowledge_index", {}),
        "citations_used": final.get("citations_used", []),
        "invalid_citations": final.get("invalid_citations", []),
        "workflow_trace": final.get("workflow_trace", []),
        "engine": "langgraph",
        "timings_ms": timings,
    }
    emit(
        {
            "type": "workflow_completed",
            "engine": "langgraph",
            "grounded": result.get("grounded"),
            "steps": result.get("steps", 0),
            "elapsed_ms": overall_ms,
            "answer": result.get("answer"),
            "result": result,
        }
    )
    return result


def workflow_mermaid() -> str:
    """Return the Mermaid graph description for docs/README."""
    compiled = build_workflow()
    return compiled.get_graph().draw_mermaid()


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]).strip() or "哪个小时的订单取消率最高？"
    out = run_workflow(q)
    print(out.get("answer"))
