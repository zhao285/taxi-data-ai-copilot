"""Streamlit demo for the v0.6 multi-turn, RAG + LangGraph analytics Agent."""

from __future__ import annotations

import uuid

import streamlit as st

from graph_workflow import run_workflow
from session_store import get_session_turns


st.set_page_config(page_title="网约车运营分析 Agent v0.6", layout="wide")

EXAMPLES = [
    "帮我分析机场订单的时段、车型和取消率，找出一个最值得优化的方向。",
    "机场订单的取消率是多少？",
    "下雪天取消率是多少？",
    "昨天哪个时段订单最多？",
]


def _new_session() -> None:
    st.session_state["agent_session_id"] = "sess_" + uuid.uuid4().hex[:10]
    st.session_state["agent_messages"] = []
    st.session_state.pop("pending_question", None)


if "agent_session_id" not in st.session_state:
    _new_session()


def _event_text(event: dict) -> str:
    kind = event.get("type")
    if kind == "memory_loaded":
        turns = event.get("turns", 0)
        return f"🧠 加载会话记忆：{turns} 轮" + ("" if turns else "（新对话）")
    if kind == "knowledge_retrieved":
        return f"📚 向量检索 SOP：{event.get('count', 0)} 段（{event.get('backend') or '-'}）"
    if kind == "tool_start":
        tool = event.get("tool")
        if tool == "run_sql":
            return "🛠️ 正在执行只读 SQL…"
        return f"🛠️ 正在检索：{tool}"
    if kind == "tool_result":
        if event.get("tool") == "run_sql":
            if event.get("ok"):
                return f"✅ SQL 返回 {event.get('row_count', 0)} 行"
            return f"⚠️ SQL 被拒绝/报错：{(event.get('error') or '')[:80]}"
        return "✅ " + (event.get("summary") or "工具调用完成")
    if kind == "verify_completed":
        return f"🔎 数字核验：grounded={event.get('grounded')}；引用 {event.get('citations_used') or '-'}"
    if kind == "memory_saved":
        return "✓ 已写入会话记忆" if event.get("saved") else "— 本轮没有写入记忆"
    return ""


def _render_meta(result: dict) -> None:
    trace = result.get("trace") or []
    with st.expander(f"Agent 执行轨迹（{len(trace)} 次工具 / {result.get('steps', 0)} 轮模型）", expanded=False):
        st.caption(
            f"工作流：{' → '.join(result.get('workflow_trace', []))}　｜　"
            f"会话记忆：{result.get('memory_used', 0)} 轮　｜　"
            f"Engine：{result.get('engine', 'langgraph')}"
        )
        for item in trace:
            ok = "✅" if item.get("ok") else "❌"
            st.markdown(f"**{item.get('step')}. {item.get('tool')} {ok}**")
            if item.get("tool") == "run_sql":
                st.code(item.get("arguments", {}).get("sql", ""), language="sql")
                if item.get("ok"):
                    st.caption(f"返回 {item.get('row_count', 0)} 行，列：{item.get('columns', [])}")
                    if item.get("preview_rows"):
                        st.dataframe(item["preview_rows"], hide_index=True)
            elif item.get("tool") == "search_metric_guidance":
                st.caption(item.get("summary", ""))
            if item.get("error"):
                st.error(item["error"])

    knowledge = result.get("knowledge") or []
    if knowledge:
        used = set(result.get("citations_used") or [])
        with st.expander(
            f"知识库引用（{result.get('knowledge_backend') or 'retrieval'} · {len(knowledge)} 段，采用 {len(used)} 段）",
            expanded=False,
        ):
            for hit in knowledge:
                mark = "✅ 已引用" if hit.get("citation_id") in used else "备选"
                st.markdown(
                    f"**[{hit.get('citation_id')}] 《{hit.get('title')}》· {hit.get('heading')}** "
                    f"— {mark}，相似度 {hit.get('score', 0):.2f}"
                )
                st.caption(hit.get("text", "")[:420])

    retrieval = result.get("retrieval") or []
    if retrieval:
        with st.expander("本次检索到的指标卡（TF-IDF）", expanded=False):
            for hit in retrieval:
                st.markdown(
                    f"**{hit.get('title')}** `{hit.get('id')}` — 相似度 {hit.get('score', 0):.2f}  \n"
                    f"{hit.get('definition', '')}"
                )

    st.caption(
        f"模型：{result.get('model', '')}　｜　总耗时：{result.get('timings_ms', {}).get('workflow_ms', 0):.0f} ms"
        f"（含检索 {result.get('timings_ms', {}).get('knowledge_ms', 0):.0f} ms）　｜　"
        f"tokens：{(result.get('usage') or {}).get('total_tokens', 0)}"
    )


def _handle_question(question: str) -> None:
    question = question.strip()
    if not question:
        return
    st.session_state.setdefault("agent_messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Agent 正在加载记忆 → 检索 SOP → 调用工具…", expanded=True)

        def on_event(event: dict) -> None:
            line = _event_text(event)
            if line:
                status.write(line)

        try:
            result = run_workflow(
                question,
                session_id=st.session_state["agent_session_id"],
                on_event=on_event,
            )
        except Exception as exc:
            status.update(label="Agent 调用失败", state="error", expanded=False)
            st.error("Agent 调用失败，可以稍后再试。")
            st.caption(f"错误类型：{type(exc).__name__}")
            return

        if result.get("answer"):
            status.update(
                label=f"完成 · {result.get('steps', 0)} 轮模型 / {len(result.get('trace') or [])} 次工具",
                state="complete",
                expanded=False,
            )
            st.markdown(result["answer"])
        else:
            status.update(label="没有返回最终回答", state="error", expanded=False)
            st.warning(result.get("error") or "没有返回最终回答。")

        if result.get("grounded") is False:
            st.warning(
                "数字核验发现回答中包含未在工具结果/检索口径里出现的数字："
                + "、".join(str(v) for v in result.get("ungrounded_numbers", []))
                + "。请核对依据后再使用。"
            )
        _render_meta(result)

        st.session_state["agent_messages"].append(
            {
                "role": "assistant",
                "content": result.get("answer") or result.get("error") or "没有返回最终回答。",
                "meta": result,
            }
        )


with st.sidebar:
    st.markdown("### 多轮会话")
    st.caption("同一会话记住最近 3 轮；可以直接问“那快车呢？”")
    if st.button("＋ 新对话", width="stretch"):
        _new_session()
        st.rerun()
    st.caption(f"当前：`{st.session_state['agent_session_id']}`")
    try:
        stored = len(get_session_turns(st.session_state["agent_session_id"], limit=20))
        if stored:
            st.caption(f"已记住 {stored} 轮历史问答")
    except Exception:
        pass
    st.divider()
    st.markdown("### 示例问题")
    for index, example in enumerate(EXAMPLES):
        if st.button(example, width="stretch", key=f"agent_example_{index}"):
            st.session_state["pending_question"] = example
            st.rerun()
    st.divider()
    st.caption("v0.6：LangGraph 工作流 + 向量 SOP 知识库 + 指标卡检索 + 只读 SQL + 多轮记忆 + SSE API + MCP。")
    st.caption("数据为模拟数据，不代表真实城市或平台。")


st.title("网约车运营数据分析 Agent")
st.caption(
    "LangGraph 工作流：会话记忆 → 向量 SOP 检索 → Tool-calling Agent（指标卡 RAG + 只读 SQL）"
    " → 数字/引用核验 → 保存记忆"
)

if not st.session_state.get("agent_messages"):
    st.info(
        "这是一个可以连续追问的运营分析 Agent。先问一个指标，再试一句“那快车呢？”——"
        "它会读取上一轮记忆，重新查数，而不是复用旧数字。"
    )

for message in st.session_state.get("agent_messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("meta"):
            meta = message["meta"]
            if meta.get("grounded") is False:
                st.warning(
                    "数字核验提示："
                    + "、".join(str(v) for v in meta.get("ungrounded_numbers", []))
                    + " 未在工具结果/检索口径中出现。"
                )
            _render_meta(meta)

pending = st.session_state.pop("pending_question", None)
typed = st.chat_input("继续追问，例如：那快车呢？")
question = pending or typed
if question:
    _handle_question(question)
