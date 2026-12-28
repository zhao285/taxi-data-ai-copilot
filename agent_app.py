"""Streamlit demo for the v0.5 tool-calling analytics Agent."""

from __future__ import annotations

import streamlit as st

from agent import run_agent


st.set_page_config(page_title="网约车运营分析 Agent", layout="wide")

EXAMPLES = [
    "帮我分析机场订单的时段、车型和取消率，找出一个最值得优化的方向。",
    "下雪天取消率是多少？",
    "昨天哪个时段订单最多？",
]

if "agent_question" not in st.session_state:
    st.session_state["agent_question"] = EXAMPLES[0]

with st.sidebar:
    st.markdown("### 示例问题")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state["agent_question"] = example
    st.divider()
    st.caption("Agent 会先检索指标口径，再自主调用只读 SQL 取数，最后复核数字。")
    st.caption("数据为模拟数据，不代表任何真实城市或平台。")

st.title("网约车运营数据分析 Agent")
st.caption("工具调用循环：指标检索（RAG）→ 只读 SQL → 观察结果 → 最终回答 + 执行轨迹")

question = st.text_area("你想了解什么？", key="agent_question", height=80)
if st.button("让 Agent 分析", type="primary"):
    if not question.strip():
        st.warning("请先输入问题。")
    else:
        with st.spinner("Agent 正在检索口径、查数并复核数字……"):
            try:
                result = run_agent(question.strip(), max_steps=6)
            except Exception as exc:
                st.error("Agent 调用失败，可以稍后再试。")
                st.code(repr(exc))
            else:
                st.markdown("#### 回答")
                if result["answer"]:
                    st.markdown(result["answer"])
                else:
                    st.warning(result.get("error") or "没有返回最终回答。")

                if result["grounded"] is False:
                    st.warning(
                        "数字核验发现回答中包含未在工具结果里出现的数字："
                        + "、".join(str(v) for v in result["ungrounded_numbers"])
                        + "。请核对依据后再使用。"
                    )

                with st.expander(
                    f"Agent 执行轨迹（{len(result['trace'])} 次工具调用 / {result['steps']} 轮模型）",
                    expanded=True,
                ):
                    for item in result["trace"]:
                        ok = "✅" if item.get("ok") else "❌"
                        st.markdown(f"**{item['step']}. {item['tool']} {ok}**")
                        if item["tool"] == "run_sql":
                            st.code(item["arguments"].get("sql", ""), language="sql")
                            if item.get("ok"):
                                st.caption(f"返回 {item.get('row_count', 0)} 行，列：{item.get('columns', [])}")
                                if item.get("preview_rows"):
                                    st.dataframe(item["preview_rows"], hide_index=True)
                        elif item["tool"] == "search_metric_guidance":
                            st.caption(item.get("summary", ""))
                        if item.get("error"):
                            st.error(item["error"])

                if result["retrieval"]:
                    with st.expander("本次检索到的指标卡"):
                        for hit in result["retrieval"]:
                            st.markdown(
                                f"**{hit['title']}** `{hit['id']}` — 相似度 {hit['score']:.2f}  \n"
                                f"{hit.get('definition', '')}"
                            )

                st.caption(
                    f"模型：{result.get('model', '')}　｜　"
                    f"总耗时：{result.get('timings_ms', {}).get('total_ms', 0):.0f} ms　｜　"
                    f"tokens：{(result.get('usage') or {}).get('total_tokens', 0)}"
                )
