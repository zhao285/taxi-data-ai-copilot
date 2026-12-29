"""v0.5 tool-calling analytics agent.

The v0.4 assistant is a fixed chain (retrieval → one SQL → answer).  This
module adds an explicit Agent loop on top of the same safety tools:

1. The model must first call ``search_metric_guidance`` (RAG over metric cards).
2. It then decides whether to call ``run_sql`` (one or more read-only queries).
3. It reads each observation and decides on the next tool call.
4. When it has enough evidence it writes the final answer; numbers are
   checked against *all* SQL result tables returned during the run.

The loop is deterministic to test: LLM calls can be injected through a
``client`` object, and every tool call is recorded in the returned trace.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Callable

from answer_layer import find_ungrounded_numbers_many
from claim_verifier import audit_claims
from generate_sql import SCHEMA, extract_sql, make_client, run_select
from metric_retriever import format_metric_context, retrieval_metadata, search_metrics
from observability import append_request_log
from session_store import format_history_for_prompt
from vector_rag import format_knowledge_context


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_metric_guidance",
            "description": (
                "检索本地指标口径卡（RAG）。返回指标定义、SQL 规则、边界提醒和卡片 id。"
                "不要用这个工具查数据值。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查的口语化指标/口径问题"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "在只读 SQLite 模拟网约车数据上执行一条 SELECT 或 WITH...SELECT 查询，"
                "返回列名、行数和最多 100 行结果。只能查 rides 表。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "单条 SQLite SELECT/CTE 查询"},
                },
                "required": ["sql"],
            },
        },
    },
]


AGENT_SYSTEM_PROMPT = """你是“网约车运营数据分析 Agent”，服务于不会写 SQL 的运营同学。
你要通过工具获取证据，不要凭记忆直接回答。

工具使用规则：
1. 第一步只调用一次 search_metric_guidance 检索指标口径与边界（query 直接用用户问题）；
   检索卡只提供定义，不代表数据结果。
2. 需要数据时调用 run_sql。SQL 只允许 SQLite 的一条 SELECT 或 WITH...SELECT，只能访问 rides 表；
   程序会强制只读、拒绝写操作并最多返回 100 行。
3. 复杂问题可拆成多次查询，但总工具调用预算约 8 次（1 次检索 + 最多 5–7 条 SQL）：
   每次看结果的行数、口径、空值和时间范围，再决定是否继续查。优先用综合 SQL 定位；
   不要逐小时/逐车型/逐天气穷举，不要重复查同一件事。SQL 报错时读取错误并修正，最多重试一次。
4. 最终回答必须中文、结论先行、控制在 300–500 字：2–4 条关键发现 + 1–2 条限制或试验方向；
   只列支撑结论的关键数字，不要复述所有查询结果；数字必须直接来自工具返回的结果，
   不要自行心算差值、汇总或“约”数——需要汇总/占比/差值时，请先用 SQL 算出来；
   不要编造工具没有返回的数字、字段或因果原因。
5. 数据只覆盖 2026-01-01 至 2026-03-31 的模拟数据，不能代表真实城市或平台。
   如果问题超出范围、信息不足或需要成本/供给等外部数据，直接说明限制并请用户补充。
6. 对“提升收入/怎么优化”类问题，给出基于查询结果的 2–3 条试验方向，并说明是假设、不承诺收益。
7. 最终答案不用贴 SQL；系统会自动展示执行轨迹和依据。
8. 引用格式（硬性要求，优先保留）：
   - 只要你采用了知识库 SOP 的方法、口径、边界或建议，该句的句末必须带对应 [K#]。
   - 每条独立的建议、试验方向、限制说明、口径规则句，都要各自带 [K#]；不得只在段落末尾或小标题后集中标注。
   - 多条建议分条列（①②③），每条末尾各自标注；不要把多条建议塞进一句只标一个引用。编号很短，不要为了控制字数省略。
   - 一个句子同时用到多条 SOP，写 [K1][K2]；只引用真正用到的编号，不要编造不存在的 K 编号。
   - 纯数字事实句由 SQL 支撑，不必强行加 [K#]；如果同一句同时给出建议/规则，仍要在句末标 [K#]。
   - 给出最终回答前逐条自查所有建议/口径/限制句是否都有 [K#]；没有就补上。例如：建议先按区域、时段、车型拆分，再做交叉定位 [K2]。（编号仅示意，必须用实际检索到的编号。）
"""


def _records(frame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def _usage_dict(response) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        data = usage.model_dump()
    elif isinstance(usage, dict):
        data = usage
    else:
        data = {}
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: int(data.get(key) or 0) for key in keys if data.get(key) is not None}


def _add_usage(total: dict[str, int], one: dict[str, int]) -> None:
    for key, value in one.items():
        total[key] = total.get(key, 0) + value


def _assistant_message(message) -> dict[str, Any]:
    """Convert an SDK message (or test double) into the API message format."""
    if isinstance(message, dict):
        return message
    tool_calls = getattr(message, "tool_calls", None) or []
    out: dict[str, Any] = {"role": "assistant", "content": getattr(message, "content", None) or ""}
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in tool_calls
        ]
    return out


def _tool_call_parts(call) -> tuple[str, str, str, str]:
    """Return (call_id, name, raw_arguments, arguments_json)."""
    call_id = getattr(call, "id", "")
    function = getattr(call, "function", None)
    name = getattr(function, "name", "")
    raw_arguments = getattr(function, "arguments", "") or ""
    return call_id, name, raw_arguments, raw_arguments


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _execute_tool(
    name: str,
    arguments: dict[str, Any],
    question: str,
    retrieval_hits: dict[str, dict[str, Any]],
    result_frames: list[Any],
) -> tuple[str, dict[str, Any]]:
    """Execute one tool and return (tool message content, trace info)."""
    if name == "search_metric_guidance":
        query = str(arguments.get("query") or question).strip()
        try:
            top_k = max(1, min(int(arguments.get("top_k", 3)), 5))
        except (TypeError, ValueError):
            top_k = 3
        hits = search_metrics(query, top_k=top_k)
        for hit in hits:
            existing = retrieval_hits.get(hit["id"])
            if existing is None or hit["score"] > existing["score"]:
                retrieval_hits[hit["id"]] = hit
        content = json.dumps(
            {
                "cards": [
                    {
                        "id": hit["id"],
                        "title": hit["title"],
                        "similarity": hit["score"],
                    }
                    for hit in hits
                ],
                "context": format_metric_context(hits) or "没有匹配到指标卡。",
            },
            ensure_ascii=False,
        )
        summary = "检索到 " + ("、".join(hit["id"] for hit in hits) if hits else "0 张卡")
        return content, {
            "tool": name,
            "arguments": {"query": query, "top_k": top_k},
            "ok": True,
            "summary": summary,
            "retrieved": [hit["id"] for hit in hits],
        }

    if name == "run_sql":
        raw_sql = str(arguments.get("sql") or "")
        started = time.perf_counter()
        try:
            sql = extract_sql(raw_sql)
            frame = run_select(sql)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return json.dumps({"ok": False, "error": message}, ensure_ascii=False), {
                "tool": name,
                "arguments": {"sql": raw_sql},
                "ok": False,
                "error": message,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        result_frames.append(frame)
        rows = _records(frame)
        preview = rows[:20]
        content = json.dumps(
            {
                "ok": True,
                "sql": sql,
                "columns": list(frame.columns),
                "row_count": len(rows),
                "rows": preview,
                "rows_truncated": len(rows) > len(preview),
            },
            ensure_ascii=False,
            default=str,
        )
        return content, {
            "tool": name,
            "arguments": {"sql": sql},
            "ok": True,
            "row_count": len(rows),
            "columns": list(frame.columns),
            "preview_rows": preview[:5],
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    message = f"未知工具：{name}"
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False), {
        "tool": name,
        "arguments": arguments,
        "ok": False,
        "error": message,
    }


def _check_agent_grounding(
    question: str,
    frames: list,
    answer: str,
    extra_texts: list[str] | None = None,
) -> list[float]:
    """Check the final answer against all SQL result tables."""
    return find_ungrounded_numbers_many(question, frames, answer, extra_texts=extra_texts)


def _should_force_sql(question: str, retrieval_hits: dict[str, dict[str, Any]]) -> bool:
    """After RAG, ensure a data question does not end without any data evidence.

    Out-of-scope/ambiguous questions (top card = data_scope, or no meaningful
    retrieval hit) are left to the model to clarify.  Other questions force
    one ``run_sql`` call on the next turn, after which the model chooses freely.
    """
    if not retrieval_hits:
        return False
    top = max(retrieval_hits.values(), key=lambda hit: hit["score"])
    # A causal "why" question can match region_analysis just below the old
    # 0.06 cutoff (e.g. 0.055) and then be refused without any SQL.  Keep the
    # data-scope exemption, but force one read-only query a little earlier.
    if top["id"] == "data_scope" or top["score"] < 0.05:
        return False
    return True


def _emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    """Send one workflow/Agent event without ever letting a UI callback break a run."""
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        pass


def _citations_used(answer: str) -> list[str]:
    found = {f"K{number}" for number in re.findall(r"\[K(\d+)\]", answer or "")}
    return sorted(found, key=lambda value: int(value[1:]))


CITATION_REPAIR_SYSTEM_PROMPT = """你是“引用格式修复器”。只修复句末引用，不改事实、数字或结构。
规则：
1. 下面给出本轮可用的 SOP 编号和未带引用的建议/试验/口径/限制句；只在这些句子的句末补上最合适的 [K#]。
2. 只能使用给定的 SOP 编号；最多用实际相关的 1–2 个，不要编造不存在的编号。
3. 不改数字、不删内容、不添加新事实/新建议，不修改已有正确引用。把引用放在句号前，如“……[K1]。”。
4. 多条建议分条列时，每条末尾各自标 [K#]；如果某句实在没有对应 SOP，保留原句不加引用，不要硬标。
5. 只输出修复后的完整回答，不要解释，不要代码块。"""


def _repair_citations(
    client,
    *,
    model: str,
    answer: str,
    knowledge_hits: list[dict[str, Any]],
    uncited_claims: list[dict[str, Any]],
):
    """One no-tool LLM pass to add missing sentence-end citations.

    Returns (repaired_text_or_None, raw_response_or_None).  The caller re-audits
    the candidate and only accepts it if uncited recommendations decrease
    without new invalid citations / ungrounded numbers.
    """
    if not answer or not knowledge_hits or not uncited_claims:
        return None, None
    sop_lines = [
        f"[{hit.get('citation_id')}] 《{hit.get('title', '')}》·{hit.get('heading', '')}：{hit.get('text', '')}"
        for hit in knowledge_hits
    ]
    uncited_lines = [
        f"{index}. {claim.get('text', '')}"
        for index, claim in enumerate(uncited_claims, start=1)
    ]
    user_content = (
        "【本轮可用的 SOP】\n"
        + "\n".join(sop_lines)
        + "\n\n【需要补引用的句子】\n"
        + "\n".join(uncited_lines)
        + "\n\n【原回答】\n"
        + answer
    )
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": CITATION_REPAIR_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
    except Exception:
        return None, None
    content = getattr(response.choices[0].message, "content", None) or ""
    repaired = str(content).strip()
    if not repaired or "DSML" in repaired or "<｜" in repaired:
        return None, response
    return repaired, response


def run_agent(
    question: str,
    *,
    max_steps: int = 6,
    max_tool_calls: int = 8,
    client=None,
    model: str | None = None,
    request_id: str | None = None,
    prior_turns: list[dict[str, Any]] | None = None,
    knowledge_hits: list[dict[str, Any]] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Run the tool-calling Agent loop and return a JSON-serializable result."""
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    if client is None:
        client, model = make_client()
    model = model or "unknown"

    request_id = request_id or ("agt_" + uuid.uuid4().hex[:12])
    started = time.perf_counter()
    history_block = format_history_for_prompt(prior_turns or [])
    knowledge_block = format_knowledge_context(knowledge_hits or [])
    system_content = AGENT_SYSTEM_PROMPT + "\n\n【表结构】\n" + SCHEMA
    if knowledge_block:
        system_content += "\n\n" + knowledge_block
    if history_block:
        system_content += "\n\n" + history_block
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]
    trace: list[dict[str, Any]] = []
    retrieval_hits: dict[str, dict[str, Any]] = {}
    result_frames: list[Any] = []
    usage_total: dict[str, int] = {}
    model_ms = 0.0
    answer: str | None = None
    error: str | None = None
    steps_used = 0
    sql_attempted = False
    _emit(
        on_event,
        {
            "type": "agent_started",
            "request_id": request_id,
            "session_id": session_id,
            "max_steps": max_steps,
            "memory_used": len(prior_turns or []),
            "knowledge_count": len(knowledge_hits or []),
        },
    )

    for step in range(1, max_steps + 1):
        steps_used = step
        # First step: force the RAG tool so retrieval isn't optional/forgotten.
        tool_choice: Any = "auto"
        if step == max_steps and step > 1:
            # Reserve the last step for the final answer. Without this, a
            # complex question can spend every step on SQL and end with
            # "达到最大步数" even though the data evidence is already there.
            tool_choice = "none"
        elif step == 1:
            tool_choice = {
                "type": "function",
                "function": {"name": "search_metric_guidance"},
            }
        elif not sql_attempted and _should_force_sql(question, retrieval_hits):
            # If the model is tempted to stop after retrieval alone, require
            # one read-only SQL observation before allowing a final answer.
            tool_choice = {"type": "function", "function": {"name": "run_sql"}}
        model_started = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=messages,
            tools=AGENT_TOOLS,
            tool_choice=tool_choice,
        )
        model_ms += (time.perf_counter() - model_started) * 1000
        _add_usage(usage_total, _usage_dict(response))
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        content = getattr(message, "content", None) or ""
        messages.append(_assistant_message(message))

        if not tool_calls:
            need_sql = (not sql_attempted) and _should_force_sql(question, retrieval_hits)
            if need_sql and step < max_steps:
                # Some model responses (rarely) ignore the forced tool choice
                # and claim no SQL tool exists. Never accept that as final for
                # a data question: remind it and continue the loop.
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "提醒：你尚未调用 run_sql，当前没有数据证据；run_sql 工具仍然可用。"
                            "请先调用 run_sql 查询，再基于工具结果给出最终回答。"
                        ),
                    }
                )
                continue
            answer = str(content).strip()
            break

        for call in tool_calls:
            call_id, name, raw_arguments, _ = _tool_call_parts(call)
            arguments = _parse_arguments(raw_arguments)
            if name == "run_sql":
                sql_attempted = True
            if len(trace) >= max_tool_calls:
                tool_content = json.dumps(
                    {
                        "ok": False,
                        "error": "工具调用预算已用完，请立即基于已有工具结果写最终回答。",
                    },
                    ensure_ascii=False,
                )
                trace.append(
                    {
                        "step": step,
                        "tool": name,
                        "arguments": arguments,
                        "ok": False,
                        "error": "tool_call_budget_exhausted",
                        "elapsed_ms": 0.0,
                    }
                )
                messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})
                continue
            tool_started = time.perf_counter()
            _emit(
                on_event,
                {
                    "type": "tool_start",
                    "request_id": request_id,
                    "step": step,
                    "tool": name,
                    "arguments": arguments,
                },
            )
            tool_content, trace_info = _execute_tool(
                name, arguments, question, retrieval_hits, result_frames
            )
            elapsed_ms = round((time.perf_counter() - tool_started) * 1000, 1)
            trace.append({"step": step, "elapsed_ms": elapsed_ms, **trace_info})
            _emit(
                on_event,
                {
                    "type": "tool_result",
                    "request_id": request_id,
                    "step": step,
                    "tool": name,
                    "ok": bool(trace_info.get("ok")),
                    "row_count": trace_info.get("row_count"),
                    "error": trace_info.get("error"),
                    "summary": trace_info.get("summary"),
                    "retrieved": trace_info.get("retrieved"),
                    "duration_ms": elapsed_ms,
                },
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})
    else:
        # We exhausted the loop on a tool call without receiving a final answer.
        error = f"达到最大步数 {max_steps}，Agent 还没有给出最终回答。"

    if answer is None and error is None:
        error = "模型没有返回最终回答。"

    bad_numbers: list[float] = []
    grounded: bool | None = None
    extra_texts: list[str] = []
    for hit in retrieval_hits.values():
        extra_texts.append(str(hit.get("definition", "")))
        extra_texts.extend(str(caveat) for caveat in hit.get("caveats", []) or [])
    for hit in knowledge_hits or []:
        extra_texts.extend(
            [str(hit.get("title", "")), str(hit.get("heading", "")), str(hit.get("text", ""))]
        )
    # Clarifications/out-of-scope answers may contain dates; only run the
    # numeric check once the Agent actually retrieved a data table.
    if answer and result_frames:
        bad_numbers = _check_agent_grounding(question, result_frames, answer, extra_texts=extra_texts)
        grounded = not bad_numbers

    hits_sorted = sorted(retrieval_hits.values(), key=lambda hit: hit["score"], reverse=True)
    citations_used = _citations_used(answer or "")
    claim_audit = audit_claims(
        answer or "",
        result_frames,
        knowledge_hits or [],
        question=question,
        retrieval_hits=hits_sorted,
    )
    repair_meta: dict[str, Any] = {"attempted": False, "accepted": False}
    if answer and knowledge_hits and claim_audit.get("uncited_recommendations", 0) > 0:
        uncited_claims = [
            claim
            for claim in claim_audit.get("claims", [])
            if claim.get("is_recommendation") and not claim.get("citations")
        ]
        repair_meta.update(
            {
                "attempted": True,
                "before_uncited": claim_audit.get("uncited_recommendations", 0),
            }
        )
        repair_started = time.perf_counter()
        repaired_answer, repair_response = _repair_citations(
            client,
            model=model,
            answer=answer or "",
            knowledge_hits=knowledge_hits,
            uncited_claims=uncited_claims,
        )
        model_ms += (time.perf_counter() - repair_started) * 1000
        if repair_response is not None:
            _add_usage(usage_total, _usage_dict(repair_response))
        if repaired_answer:
            repaired_audit = audit_claims(
                repaired_answer,
                result_frames,
                knowledge_hits,
                question=question,
                retrieval_hits=hits_sorted,
            )
            repaired_bad = (
                _check_agent_grounding(question, result_frames, repaired_answer, extra_texts=extra_texts)
                if result_frames
                else []
            )
            accepted = (
                repaired_audit.get("uncited_recommendations", 0) < claim_audit.get("uncited_recommendations", 0)
                and repaired_audit.get("invalid_citation_claims", 0)
                <= claim_audit.get("invalid_citation_claims", 0)
                and len(repaired_audit.get("ungrounded_numeric_claims", []))
                <= len(claim_audit.get("ungrounded_numeric_claims", []))
                and len(repaired_bad) <= len(bad_numbers)
                and len(repaired_answer) >= int(len(answer or "") * 0.6)
            )
            if accepted:
                answer = repaired_answer
                claim_audit = repaired_audit
                bad_numbers = repaired_bad
                if result_frames:
                    grounded = not bad_numbers
                citations_used = _citations_used(answer or "")
                repair_meta.update(
                    {
                        "accepted": True,
                        "after_uncited": repaired_audit.get("uncited_recommendations", 0),
                    }
                )
    timings = {
        "model_ms": round(model_ms, 1),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    _emit(
        on_event,
        {
            "type": "answer_ready",
            "request_id": request_id,
            "answer": answer,
            "grounded": grounded,
            "ungrounded_numbers": bad_numbers,
            "steps": steps_used,
        },
    )
    result = {
        "request_id": request_id,
        "answer": answer,
        "grounded": grounded,
        "ungrounded_numbers": bad_numbers,
        "trace": trace,
        "retrieval": retrieval_metadata(hits_sorted),
        "timings_ms": timings,
        "model": model,
        "usage": usage_total or None,
        "steps": steps_used,
        "error": error,
        "session_id": session_id,
        "memory_used": len(prior_turns or []),
        "knowledge": knowledge_hits or [],
        "citations_used": citations_used,
        "claim_audit": claim_audit,
        "citation_repair": repair_meta,
    }
    try:
        append_request_log(
            {
                "request_id": request_id,
                "question": question,
                "mode": "agent",
                "session_id": session_id,
                "memory_turns": len(prior_turns or []),
                "knowledge_ids": [hit.get("chunk_id") for hit in (knowledge_hits or [])],
                "citations_used": citations_used,
                "citation_repair": repair_meta,
                "claim_audit_summary": {
                    key: value
                    for key, value in claim_audit.items()
                    if key not in {"claims", "ungrounded_numeric_claims"}
                },
                "answer_chars": len(answer or ""),
                "grounded": grounded,
                "ungrounded_numbers": bad_numbers,
                "retrieval_ids": [hit["id"] for hit in hits_sorted],
                "tool_calls": [entry["tool"] for entry in trace],
                "steps": steps_used,
                "timings_ms": timings,
                "usage": usage_total or None,
                "error": error,
            }
        )
    except OSError:
        pass
    return result


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]).strip() or "哪个小时的订单取消率最高？"
    print(run_agent(q)["answer"])
