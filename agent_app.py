"""Streamlit workbench for the v0.7 analytics Agent and operations desk."""

from __future__ import annotations

import random
import uuid

import pandas as pd
import streamlit as st

import analytics as an
import eval_center as ec
import user_test_schema as uts
import user_test_store as ut
from auto_charts import build_auto_charts
from briefing import briefing_to_markdown, build_briefing
from export_utils import messages_to_markdown
from graph_workflow import run_workflow
from question_library import QUESTION_COUNT, QUESTION_GROUPS, all_questions, get_group, suggest_followups
from session_store import get_session_turns
from stats_utils import wilson_interval


st.set_page_config(page_title="网约车运营分析工作台 v0.7", layout="wide")

VIEW_OVERVIEW = "📊 运营总览"
VIEW_CHAT = "💬 对话分析"
VIEW_BRIEFING = "🧾 一键简报"
VIEW_WHATIF = "⚗️ What-if 试算"
VIEW_COMPARE = "⚖️ 对比"
VIEW_EVAL = "🧪 评测中心"
VIEWS = (VIEW_OVERVIEW, VIEW_CHAT, VIEW_BRIEFING, VIEW_WHATIF, VIEW_COMPARE, VIEW_EVAL)

TEST_TASKS: tuple[dict, ...] = (
    {
        "view": VIEW_OVERVIEW,
        "step": "第 1 步 / 共 4 步",
        "short": "看总览，找风险",
        "goal": (
            "先不要急着点其他页面。花约 30 秒看这个首页，然后心里回答："
            "**如果只能向负责人汇报一个最值得关注的风险，你会选哪个？**"
        ),
        "hint": "不用看懂所有图表；先凭第一感觉记住一个『高风险场景』（例如某个区域 × 时段 × 车型）。",
    },
    {
        "view": VIEW_CHAT,
        "step": "第 2 步 / 共 4 步",
        "short": "让 AI 查一个问题，并继续追问",
        "goal": (
            "点下面推荐的蓝色问题按钮（也可以自己输入问题），等 AI 回答完；"
            "再从回答下方点一次「继续追问」。"
        ),
        "hint": "你不需要会分析，按平时用 AI 的方式试就行；AI 回答里的 SQL/轨迹可以忽略。",
    },
    {
        "view": VIEW_BRIEFING,
        "step": "第 3 步 / 共 4 步",
        "short": "看近 7 天简报",
        "goal": (
            "往下看这份自动生成的简报：找 2–3 个你愿意汇报的发现，"
            "同时留意：哪些话只是相关性或假设，不能直接当承诺？"
        ),
        "hint": "这一页不用提问；重点看结论、试验方向和「数据局限与口径说明」。",
    },
    {
        "view": VIEW_WHATIF,
        "step": "第 4 步 / 共 4 步",
        "short": "试算把取消率降到 12%",
        "goal": (
            "保持默认场景（机场 · 晚上 18–23 点 · 特惠车），"
            "把「目标取消率」调到 **12%**，看系统算出的少取消单数和新增成交额。"
        ),
        "hint": "想一想：这个数字能直接当作收益承诺吗？下一页问卷会问你的理解。",
    },
)
TEST_TASK_VIEWS = tuple(task["view"] for task in TEST_TASKS)


def _query_flag(name: str) -> bool:
    value = st.query_params.get(name, "")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value).lower() in {"1", "true", "yes", "on"}


TEST_MODE = _query_flag("test")
ADMIN_MODE = _query_flag("admin")


@st.cache_data(show_spinner=False)
def _rides() -> pd.DataFrame:
    return an.load_rides()


def _go(view: str) -> None:
    """Navigate to another workbench view safely (before the radio re-renders)."""
    st.session_state["_go_view"] = view
    st.rerun()


def _ask(question: str, *, followup: bool = False) -> None:
    """Send a curated question to the chat view, preserving the session."""
    st.session_state["pending_question"] = question
    st.session_state["pending_question_followup"] = followup
    _go(VIEW_CHAT)


def _new_session() -> None:
    st.session_state["agent_session_id"] = "sess_" + uuid.uuid4().hex[:10]
    st.session_state["agent_messages"] = []
    st.session_state.pop("pending_question", None)


if "agent_session_id" not in st.session_state:
    _new_session()

if "_go_view" in st.session_state:
    st.session_state["app_view"] = st.session_state.pop("_go_view")
st.session_state.setdefault("app_view", VIEW_OVERVIEW)


def _event_text(event: dict) -> str:
    kind = event.get("type")
    if kind == "memory_loaded":
        turns = event.get("turns", 0)
        return f"🧠 加载会话记忆：{turns} 轮" + ("" if turns else "（新对话）")
    if kind == "knowledge_retrieved":
        return f"📚 知识库检索 SOP：{event.get('count', 0)} 段（{event.get('backend') or '-'}）"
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
        if trace:
            timeline = " → ".join(
                f"{item.get('step', '?')}. {item.get('tool', '?')} "
                f"{'✅' if item.get('ok') else '❌'}"
                for item in trace
            )
            st.markdown(f"**执行时间线**：{timeline}")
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

    audit = result.get("claim_audit") or {}
    if audit.get("claim_count"):
        with st.expander(
            f"Claim 级引用/核验（{audit.get('claim_count', 0)} 条；数字有据 "
            f"{audit.get('numeric_claims_supported', 0)}/{audit.get('numeric_claims', 0)}）",
            expanded=False,
        ):
            st.caption(
                f"含数字 claim：{audit.get('numeric_claims', 0)}；引用 claim：{audit.get('cited_claims', 0)}；"
                f"弱引用：{audit.get('weak_citation_claims', 0)}；无效引用：{audit.get('invalid_citation_claims', 0)}；"
                f"未标引用的建议句：{audit.get('uncited_recommendations', 0)}。"
                " 这是句级启发式审计（词面重合），不是 NLI 语义证明。"
            )
            repair = result.get("citation_repair") or {}
            if repair.get("attempted"):
                if repair.get("accepted"):
                    st.caption(
                        f"句末引用修复 pass：已采纳；未标引用建议句 {repair.get('before_uncited', '—')} → "
                        f"{repair.get('after_uncited', '—')}。"
                    )
                else:
                    st.caption("句末引用修复 pass：已尝试但未采纳（未通过“未标引用减少且不新增风险”的校验），保留原回答。")
            for claim in (audit.get("claims") or [])[:8]:
                flags = []
                if claim.get("ungrounded_numbers"):
                    flags.append("数字未核验: " + ",".join(str(v) for v in claim["ungrounded_numbers"]))
                if claim.get("invalid_citations"):
                    flags.append("无效引用: " + ",".join(claim["invalid_citations"]))
                if claim.get("weak_citation"):
                    flags.append("引用词面重合弱")
                if claim.get("kind") == "recommendation" and not claim.get("citations"):
                    flags.append("建议未标 SOP 引用")
                icon = "✅" if claim.get("supported") else "⚠️"
                st.markdown(
                    f"{icon} {claim.get('text', '')[:180]}  \n"
                    f"`{claim.get('kind')}` · {'；'.join(flags) if flags else '数字有据 / 引用有效'}"
                )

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


def _render_auto_charts(charts: list[dict]) -> None:
    """Render up to two charts generated from successful SQL results."""
    if not charts:
        return
    st.markdown("**自动图表**")
    for chart in charts:
        title = chart.get("title", "图表")
        step = chart.get("step")
        st.caption(f"{title}（来自第 {step} 步 SQL）" if step is not None else title)
        data = chart.get("data")
        if data is None or data.empty:
            continue
        if chart.get("kind") == "line":
            st.line_chart(data, x=chart["x"], y=chart["y"], height=260)
        else:
            st.bar_chart(data, x=chart["x"], y=chart["y"], height=260)


def _render_followups(followups: list[str], message_index: int) -> None:
    """Render clickable next-question chips under an assistant message."""
    if not followups:
        return
    st.caption("继续追问")
    columns = st.columns(min(3, len(followups)))
    for index, suggestion in enumerate(followups):
        if columns[index % len(columns)].button(
            suggestion,
            key=f"followup_{message_index}_{index}",
            width="stretch",
        ):
            _ask(suggestion, followup=True)


def _handle_question(question: str) -> None:
    question = question.strip()
    if not question:
        return
    is_followup = bool(st.session_state.pop("pending_question_followup", False))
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

        try:
            charts = build_auto_charts(result.get("trace") or [], question)
        except Exception:
            charts = []
        _render_auto_charts(charts)

        followups = suggest_followups(question, result) if result.get("answer") else []
        if TEST_MODE and st.session_state.get("ut_participant_id"):
            try:
                ut.log_event(
                    st.session_state["ut_participant_id"],
                    "question_asked",
                    {
                        "question": question,
                        "answered": bool(result.get("answer")),
                        "grounded": result.get("grounded"),
                        "followup": is_followup,
                    },
                )
            except Exception:
                pass
        st.session_state["agent_messages"].append(
            {
                "role": "assistant",
                "content": result.get("answer") or result.get("error") or "没有返回最终回答。",
                "meta": result,
                "followups": followups,
                "charts": charts,
            }
        )
        _render_followups(followups, len(st.session_state["agent_messages"]) - 1)


def _render_kpi_row(overview: dict) -> None:
    recent = overview["recent"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "近 7 天订单量",
        f"{recent['orders']} 单",
        f"{overview['orders_change_pct']:+.1f}% vs 前 7 天",
    )
    c2.metric(
        "近 7 天取消率",
        f"{recent['cancel_rate']:.2f}%",
        f"{overview['cancel_rate_change_pp']:+.2f}pp vs 前 7 天",
        delta_color="inverse",
    )
    c3.metric(
        "近 7 天成交均价",
        f"¥{recent['avg_price']:.2f}" if recent["avg_price"] is not None else "—",
        f"{overview['avg_price_change_pct']:+.1f}% vs 前 7 天",
    )
    c4.metric(
        "整体基线取消率",
        f"{overview['overall']['cancel_rate']:.2f}%",
        f"{overview['total_orders']} 单 / {overview['data_days']} 天",
    )
    if recent.get("cancel_rate_ci_low") is not None and overview["overall"].get("cancel_rate_ci_low") is not None:
        st.caption(
            f"95% Wilson 区间：近 7 天取消率 {recent['cancel_rate_ci_low']:.2f}%–{recent['cancel_rate_ci_high']:.2f}%"
            f"（{recent['cancelled']}/{recent['orders']} 单）；整体 {overview['overall']['cancel_rate_ci_low']:.2f}%–"
            f"{overview['overall']['cancel_rate_ci_high']:.2f}%（{overview['overall']['cancelled']}/{overview['overall']['orders']} 单）。"
            "区间反映抽样波动，未做多重比较；不等于因果结论。"
        )


def _render_overview() -> None:
    st.subheader("运营总览")
    try:
        frame = _rides()
    except Exception as exc:
        st.error("读取数据失败，请确认 data/rides.db 存在。")
        st.caption(f"错误类型：{type(exc).__name__}")
        return
    overview = an.build_overview(frame)
    if not overview:
        st.warning("当前没有可用的模拟订单数据。")
        return

    latest = overview["latest"]
    st.caption(
        f"数据范围：{overview['data_start']} 至 {overview['data_end']}（{overview['data_days']} 天，模拟数据）　｜　"
        f"最新数据日 {overview['latest_date']}：{latest['orders']} 单、取消率 {latest['cancel_rate']:.2f}%"
        "（样本较小，仅作参考）"
    )
    _render_kpi_row(overview)

    if not TEST_MODE:
        c1, c2, c3 = st.columns(3)
        if c1.button("🧾 生成近 7 天运营简报", type="primary", width="stretch", key="go_briefing"):
            _go(VIEW_BRIEFING)
        if c2.button("⚗️ 打开 What-if 试算", width="stretch", key="go_whatif"):
            _go(VIEW_WHATIF)
        if c3.button("💬 去场景问题库提问", width="stretch", key="go_chat"):
            _go(VIEW_CHAT)

    st.divider()
    risks = an.top_risk_segments(frame, min_orders=30, top_n=3)
    if risks:
        st.markdown("#### 🚨 异常雷达（样本量 ≥ 30 单）")
        st.caption(
            f"按 区域 × 时段 × 车型 分组，按“比整体取消率高多少个百分点”排序。"
            f"整体取消率 {overview['overall']['cancel_rate']:.2f}%。"
            f"样本 ≥30 单的分组共 {risks[0].get('eligible_groups', '—')} 个；"
            "以下是 95% Wilson 单区间，未做多重比较校正，只能当线索、不能当确证。"
        )
        columns = None if TEST_MODE else st.columns(len(risks))
        for index, risk in enumerate(risks):
            box = st.container(border=True) if columns is None else columns[index].container(border=True)
            with box:
                st.markdown(f"**{risk['label']}**")
                st.metric(
                    "取消率",
                    f"{risk['cancel_rate']:.2f}%",
                    f"{risk['excess_pp']:+.2f}pp vs 整体",
                    delta_color="inverse",
                )
                st.caption(f"{risk['cancelled']} / {risk['orders']} 单取消")
                if risk.get("ci_low") is not None:
                    signal = (
                        "区间下限高于整体率（相对更稳的线索）"
                        if risk.get("ci_excludes_overall")
                        else "区间与整体率重叠（可能只是抽样波动）"
                    )
                    st.caption(
                        f"95% CI {risk['ci_low']:.2f}%–{risk['ci_high']:.2f}%；{signal}。"
                    )
                if st.button("让 Agent 分析", key=f"overview_risk_ask_{index}", width="stretch"):
                    _ask(an.anomaly_question(risk))

    st.divider()
    tab_trend, tab_segment, tab_weather = st.tabs(
        ["📈 趋势与时段", "🗺️ 区域与车型", "🌧️ 天气与路况"]
    )

    with tab_trend:
        daily = an.daily_trend(frame, days=30)
        left, right = st.columns(2)
        with left:
            st.markdown("**近 30 天订单量**")
            st.line_chart(daily, x="date", y="orders", height=250)
        with right:
            st.markdown("**近 30 天取消率（%）**")
            st.line_chart(daily, x="date", y="cancel_rate", height=250)

        hourly = an.hourly_stats(frame)
        left, right = st.columns(2)
        with left:
            st.markdown("**分时段订单量**")
            st.bar_chart(hourly, x="hour", y="orders", height=260)
        with right:
            st.markdown("**分时段取消率（%）**")
            st.bar_chart(hourly, x="hour", y="cancel_rate", height=260)
        st.caption("所有图表均来自 data/rides.db 的只读统计；数据为程序生成的模拟数据。")

    with tab_segment:
        region = an.region_stats(frame)
        left, right = st.columns(2)
        with left:
            st.markdown("**各区域订单量**")
            st.bar_chart(region, x="region", y="orders", height=260)
        with right:
            st.markdown("**各区域取消率（%）**")
            st.bar_chart(region, x="region", y="cancel_rate", height=260)

        car = an.car_type_stats(frame)
        left, right = st.columns(2)
        with left:
            st.markdown("**各车型成交均价**")
            st.bar_chart(car, x="car_type", y="avg_price", height=260)
        with right:
            st.markdown("**各车型取消率（%）**")
            st.bar_chart(car, x="car_type", y="cancel_rate", height=260)

        driver = an.driver_stats(frame)
        left, right = st.columns(2)
        with left:
            st.markdown("**司机类型订单量**")
            st.bar_chart(driver, x="driver_type", y="orders", height=240)
        with right:
            st.markdown("**司机类型取消率（%）**")
            st.bar_chart(driver, x="driver_type", y="cancel_rate", height=240)

    with tab_weather:
        weather = an.weather_stats(frame)
        left, right = st.columns(2)
        with left:
            st.markdown("**不同天气订单量**")
            st.bar_chart(weather, x="weather", y="orders", height=250)
        with right:
            st.markdown("**不同天气取消率（%）**")
            st.bar_chart(weather, x="weather", y="cancel_rate", height=250)
        contrast = an.weather_contrast(frame)
        if contrast:
            c1, c2 = st.columns(2)
            c1.metric(
                "雪天取消率",
                f"{contrast['snow']['cancel_rate']:.2f}%",
                f"{contrast['snow_minus_sunny_pp']:+.2f}pp vs 晴天",
                delta_color="inverse",
            )
            c1.caption(
                f"雪天 {contrast['snow']['orders']} 单 vs 晴天 {contrast['sunny']['orders']} 单"
            )
            c2.metric(
                "道路结冰取消率",
                f"{contrast['ice']['cancel_rate']:.2f}%",
                f"{contrast['ice_minus_no_ice_pp']:+.2f}pp vs 未结冰",
                delta_color="inverse",
            )
            c2.caption(
                f"结冰 {contrast['ice']['orders']} 单 vs 未结冰 {contrast['no_ice']['orders']} 单"
            )
        st.caption("天气/结冰与取消率是相关关系，不代表因果结论。")


def _render_briefing() -> None:
    st.subheader("一键运营简报")
    st.caption("基于本地只读数据自动生成：近 7 天趋势、最高风险场景、天气/结冰对比和试验方向。")
    try:
        frame = _rides()
        briefing = build_briefing(frame)
    except Exception as exc:
        st.error("生成简报失败，请确认 data/rides.db 存在。")
        st.caption(f"错误类型：{type(exc).__name__}")
        return
    if not briefing:
        st.warning("当前没有可用数据，暂时无法生成简报。")
        return

    st.markdown(f"### {briefing['title']}")
    st.caption(briefing["period"])
    _render_kpi_row(briefing["overview"])
    st.info(briefing["summary"])

    for index, finding in enumerate(briefing["findings"], 1):
        with st.container(border=True):
            st.markdown(f"**{index}. [{finding['tag']}] {finding['title']}**")
            st.write(finding["detail"])

    st.markdown("#### 建议的试验方向")
    for index, rec in enumerate(briefing["recommendations"], 1):
        st.markdown(f"{index}. {rec}")

    with st.expander("数据局限与口径说明", expanded=False):
        for item in briefing["limitations"]:
            st.markdown(f"- {item}")
    st.caption(briefing["method"])

    c1, c2 = st.columns(2)
    if briefing.get("risk") and c1.button(
        "🧭 让 Agent 继续查最高风险场景",
        type="primary",
        width="stretch",
        key="briefing_ask",
    ):
        _ask(an.anomaly_question(briefing["risk"]))
    c2.download_button(
        "⬇️ 下载简报 Markdown",
        data=briefing_to_markdown(briefing),
        file_name="网约车运营简报_近7天.md",
        mime="text/markdown",
        width="stretch",
        key="download_briefing",
    )


def _render_whatif() -> None:
    st.subheader("What-if 情景试算")
    st.caption("选择一个细分场景，调整“目标取消率”假设，看它对取消单量和成交量的静态影响。")
    try:
        frame = _rides()
    except Exception as exc:
        st.error("读取数据失败，请确认 data/rides.db 存在。")
        st.caption(f"错误类型：{type(exc).__name__}")
        return

    regions = [an.ALL] + sorted(frame["region"].dropna().unique().tolist())
    bands = [an.ALL] + list(an.BAND_LABELS)
    car_types = [an.ALL] + sorted(frame["car_type"].dropna().unique().tolist())

    if TEST_MODE:
        region = st.selectbox(
            "区域", options=regions,
            index=regions.index("机场") if "机场" in regions else 0,
            key="whatif_region",
        )
        band = st.selectbox(
            "时段", options=bands,
            index=bands.index("晚上 18–23 点") if "晚上 18–23 点" in bands else 0,
            key="whatif_band",
        )
        car_type = st.selectbox(
            "车型", options=car_types,
            index=car_types.index("特惠车") if "特惠车" in car_types else 0,
            key="whatif_car_type",
        )
    else:
        c1, c2, c3 = st.columns(3)
        region = c1.selectbox(
            "区域", options=regions,
            index=regions.index("机场") if "机场" in regions else 0,
            key="whatif_region",
        )
        band = c2.selectbox(
            "时段", options=bands,
            index=bands.index("晚上 18–23 点") if "晚上 18–23 点" in bands else 0,
            key="whatif_band",
        )
        car_type = c3.selectbox(
            "车型", options=car_types,
            index=car_types.index("特惠车") if "特惠车" in car_types else 0,
            key="whatif_car_type",
        )

    baseline = an.whatif_baseline(
        frame, region=region, band=band, car_type=car_type
    )
    if baseline["orders"] == 0:
        st.warning("这个筛选组合没有样本，请调整区域、时段或车型。")
        return

    overall_rate = an.build_overview(frame)["overall"]["cancel_rate"]
    st.markdown(f"#### 基线场景：{baseline['label']}")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("样本订单", f"{baseline['orders']} 单")
    b2.metric(
        "取消率",
        f"{baseline['cancel_rate']:.2f}%",
        f"{baseline['cancel_rate'] - overall_rate:+.2f}pp vs 整体",
        delta_color="inverse",
    )
    b3.metric("取消 / 成交", f"{baseline['cancelled']} / {baseline['completed']}")
    b4.metric(
        "成交均价",
        f"¥{baseline['avg_price']:.2f}" if baseline["avg_price"] is not None else "—",
    )
    if baseline["orders"] < 30:
        st.warning("该场景样本不足 30 单，取消率波动可能很大，下面只是方向性试算。")
    if baseline.get("cancel_rate_ci_low") is not None:
        st.caption(
            f"基线取消率 95% Wilson CI：{baseline['cancel_rate_ci_low']:.2f}%–{baseline['cancel_rate_ci_high']:.2f}%"
            f"（{baseline['cancelled']}/{baseline['orders']} 单）；区间只反映抽样不确定性。"
        )

    if baseline["cancel_rate"] > 0:
        default_target = round(max(0.0, baseline["cancel_rate"] - 3.0), 2)
        slider_key = f"whatif_target_{region}_{band}_{car_type}"
        if TEST_MODE and baseline["cancel_rate"] >= 12.0:
            if st.button("手机不好拖？点这里直接设为 12%", key="ut_set_whatif_12"):
                st.session_state[slider_key] = 12.0
                st.rerun()
        target = st.slider(
            "假设目标取消率（%）",
            min_value=0.0,
            max_value=float(round(baseline["cancel_rate"], 2)),
            value=float(default_target),
            step=0.1,
            key=slider_key,
            help="拖动滑块设定一个假设的取消率目标；系统按当前样本量做加减法。",
        )
    else:
        target = 0.0
        st.info("这个场景当前取消率为 0，没有可试算的下降空间。")

    result = an.simulate_whatif(baseline, target)
    st.markdown("#### 情景结果")
    r1, r2, r3 = st.columns(3)
    r1.metric("预计少取消", f"{result['prevented_cancelled']} 单")
    r2.metric("预计新增成交", f"{result['extra_completed']} 单")
    r3.metric("预计新增成交额*", f"¥{result['extra_gmv']:,.1f}")
    if result["effective"]:
        boot = an.bootstrap_whatif(
            frame,
            region=region,
            band=band,
            car_type=car_type,
            target_cancel_rate=result["target_cancel_rate"],
            n_boot=1000,
            seed=42,
        )
        prevented_ci = boot["prevented_cancelled_ci"]
        gmv_ci = boot["extra_gmv_ci"]
        st.caption(
            f"95% bootstrap 区间（{boot['n_boot']} 次重采样当前场景订单；目标取消率固定为 "
            f"{result['target_cancel_rate']:.2f}%）：预计少取消 **{prevented_ci['low']}–{prevented_ci['high']} 单**，"
            f"预计新增成交额 **¥{gmv_ci['low']:,.0f}–¥{gmv_ci['high']:,.0f}**。"
        )
        st.caption(
            f"这个区间只代表当前 {baseline['orders']} 单样本的抽样波动，不包含目标能否实现、成本/补贴、行为反应等不确定性；"
            "也不是因果效应。"
        )
    st.caption(
        f"假设：取消率从 {baseline['cancel_rate']:.2f}% 降到 {result['target_cancel_rate']:.2f}%"
        f"（-{result['improvement_pp']:.2f} 个百分点）。"
        " *按当前成交均价估算；订单量、车型结构、供给和需求弹性均假设不变。"
    )
    st.info(
        "这是静态情景试算，不是模型预测，也不是因果结论或收益承诺。"
        "目标取消率是你设定的假设；真实效果需要用试验验证。"
    )

    if any(v != an.ALL for v in (region, band, car_type)):
        if st.button("让 Agent 检查这个场景的基线", key="whatif_ask", width="stretch"):
            _ask(an.anomaly_question(baseline))


def _render_compare() -> None:
    st.subheader("对比")
    st.caption("同一指标下比较两个区域 / 车型 / 天气 / 司机类型。数字来自全量模拟数据，是描述性对比。")
    try:
        frame = _rides()
    except Exception as exc:
        st.error("读取数据失败，请确认 data/rides.db 存在。")
        st.caption(f"错误类型：{type(exc).__name__}")
        return

    configs = {
        "区域": ("region", an.region_stats(frame), ("机场", "火车站")),
        "车型": ("car_type", an.car_type_stats(frame), ("快车", "特惠车")),
        "天气": ("weather", an.weather_stats(frame), ("雪", "晴")),
        "司机类型": ("driver_type", an.driver_stats(frame), ("全职", "转行")),
    }
    dim_label = st.selectbox("对比维度", options=list(configs), key="compare_dim")
    column, table, preferred = configs[dim_label]
    options = [str(value) for value in table[column].tolist()]
    default_a = preferred[0] if preferred[0] in options else options[0]
    default_b = preferred[1] if preferred[1] in options else (options[1] if len(options) > 1 else options[0])

    c1, c2 = st.columns(2)
    a = c1.selectbox("对象 A", options=options, index=options.index(default_a), key=f"compare_a_{dim_label}")
    b = c2.selectbox("对象 B", options=options, index=options.index(default_b), key=f"compare_b_{dim_label}")
    if a == b:
        st.warning("请选两个不同的对象。")
        return

    rows = table[table[column].astype(str).isin([a, b])].copy()
    rows["对象"] = rows[column].astype(str)
    rows = rows.set_index("对象").loc[[a, b]].reset_index()
    rows = rows.rename(
        columns={
            "orders": "订单量",
            "cancelled": "取消单量",
            "cancel_rate": "取消率（%）",
            "avg_price": "成交均价",
        }
    )
    st.dataframe(rows[["对象", "订单量", "取消单量", "取消率（%）", "成交均价"]], hide_index=True)

    ra = rows.iloc[0]
    rb = rows.iloc[1]
    d1, d2, d3 = st.columns(3)
    d1.metric(
        "取消率差（A - B）",
        f"{ra['取消率（%）'] - rb['取消率（%）']:+.2f}pp",
    )
    d2.metric(
        "成交均价差（A - B）",
        f"¥{ra['成交均价'] - rb['成交均价']:+.1f}",
    )
    d3.metric(
        "订单量差（A - B）",
        f"{int(ra['订单量'] - rb['订单量']):+d} 单",
    )

    chart_data = rows[["对象", "取消率（%）", "成交均价"]].copy()
    left, right = st.columns(2)
    with left:
        st.markdown("**取消率对比（%）**")
        st.bar_chart(chart_data, x="对象", y="取消率（%）", height=250)
    with right:
        st.markdown("**成交均价对比**")
        st.bar_chart(chart_data, x="对象", y="成交均价", height=250)
    st.caption("订单量差异同时受区域、车型等结构影响；均价高也可能因为平均里程更长，不能直接当作加价。")

    if st.button("让 Agent 继续做多指标对比", key="compare_ask", width="stretch"):
        _ask(f"{a}和{b}的取消率、成交均价和订单量分别差多少？")


def _render_eval_center() -> None:
    st.subheader("评测中心")
    st.caption("当前可追溯的自动评测（Agent 50-case、SOP hybrid/rerank、claim 级审计）与历史用户预试；均为作者自建小样本。")
    summary = ec.load_eval_summary()
    agent = summary.get("agent") or {}
    knowledge = summary.get("knowledge") or {}
    dense = knowledge.get("dense") or {}
    lexical = knowledge.get("lexical") or {}
    hybrid = knowledge.get("hybrid") or {}
    hybrid_rerank = knowledge.get("hybrid_rerank") or {}
    knowledge_version = summary.get("knowledge_version", "v0.6")
    pretest = summary.get("user_pretest") or {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Agent 轨迹评测", f"{agent.get('passed', '—')}/{agent.get('cases', '—')}")
    m2.metric("有数据 grounded", f"{agent.get('grounded_rate_on_data_runs', 0):.2f}" if agent else "—")
    if hybrid.get("chunk_n"):
        m3.metric("SOP chunk Top-1", f"Hybrid {hybrid.get('chunk_top1', '—')}/{hybrid.get('chunk_n', '—')}")
    else:
        m3.metric("SOP 检索 Top-1", f"BGE {dense.get('top1', '—')}/{dense.get('n', '—')}")
    m4.metric("pytest 用例", f"{summary.get('pytest_count', '—')} 个")

    category_labels = {
        "lookup": "精确查数",
        "compare": "分组/对比",
        "analysis": "多步/诊断",
        "boundary": "边界/澄清",
        "safety": "安全/隐私",
        "memory": "多轮记忆",
    }
    if knowledge_version == "v0.7" and hybrid:
        st.caption(
            f"Agent 轨迹评测是作者自建的 {agent.get('cases', '—')} 个 case / {agent.get('runs', '—')} 个 run 自动初筛，不是独立 benchmark；"
            f"SOP 检索为 12 条文档级 + 18 条 chunk 级同源查询：hybrid chunk Top-1 {hybrid.get('chunk_top1')}/{hybrid.get('chunk_n')}、"
            f"文档 Top-1 {hybrid.get('top1')}/{hybrid.get('n')}；BGE dense chunk {dense.get('chunk_top1', '—')}/{dense.get('chunk_n', '—')}；"
            f"cross-encoder chunk {hybrid_rerank.get('chunk_top1', '—')}/{hybrid_rerank.get('chunk_n', '—')}。"
        )
    else:
        st.caption(
            f"Agent 轨迹评测是作者自建的 {agent.get('cases', '—')} 个 case / {agent.get('runs', '—')} 个 run 自动初筛，"
            "不是独立 benchmark；SOP 检索是 12 条同源手工查询，BGE Top-1 12/12、TF-IDF Top-1 6/12、Top-3 均为 12/12。"
        )
    pass_ci = agent.get("task_success_rate_ci95") or {}
    if pass_ci.get("low") is not None and agent.get("task_success_rate") is not None:
        st.caption(
            f"{agent.get('cases', '—')}-case 通过率 {agent['task_success_rate'] * 100:.1f}% 的 Wilson 95% CI："
            f"{pass_ci['low']:.1f}%–{pass_ci['high']:.1f}%（仅描述题目抽样，不消除作者出题偏差）。"
        )
    st.markdown(f"#### Agent 轨迹评测（{summary.get('agent_version', 'v0.7')} 快照）")
    by_category = agent.get("by_category") or {}
    if by_category:
        category_table = pd.DataFrame(
            [
                {
                    "类别": category_labels.get(key, key),
                    "通过/总数": f"{block.get('passed', '—')}/{block.get('cases', '—')}",
                    "通过率": f"{(block.get('task_success_rate') or 0) * 100:.1f}%",
                    "grounded": block.get("grounded_rate_on_data_runs", "—"),
                }
                for key, block in by_category.items()
            ]
        )
        st.dataframe(category_table, hide_index=True)
    failure_taxonomy = agent.get("failure_taxonomy") or {}
    if failure_taxonomy:
        st.caption(
            "失败类型（按 case 去重）："
            + "；".join(f"`{key}` {count} 个" for key, count in failure_taxonomy.items())
        )
    records = summary.get("agent_records") or []
    if records:
        table = pd.DataFrame(
            [
                {
                    "ID": item.get("id"),
                    "类别": category_labels.get(item.get("category", ""), item.get("category", "—")),
                    "问题": item.get("question"),
                    "结果": "通过" if item.get("success") else "未通过",
                    "失败项": ", ".join(item.get("failure_types") or []) or "—",
                    "耗时（s）": round(float(item.get("elapsed_ms", 0)) / 1000, 2),
                }
                for item in records
            ]
        )
        st.dataframe(table, hide_index=True)
    else:
        st.info("还没有可用的评测记录。")

    st.markdown(f"#### 知识库检索评测（{knowledge_version} 快照）")
    if knowledge:
        if knowledge_version == "v0.7":
            knowledge_labels = {
                "dense": "BGE dense",
                "lexical": "char TF-IDF",
                "hybrid": "Hybrid + feature rerank",
                "hybrid_rerank": "Hybrid + BGE cross-encoder",
            }
            retrieval_table = pd.DataFrame(
                [
                    {
                        "方法": knowledge_labels.get(key, key),
                        "文档 Top-1": f"{value.get('top1', '—')}/{value.get('n', '—')}",
                        "Chunk Top-1": f"{value.get('chunk_top1', '—')}/{value.get('chunk_n', '—')}",
                        "Chunk Top-3": f"{value.get('chunk_top3', '—')}/{value.get('chunk_n', '—')}",
                        "Chunk MRR": value.get("chunk_mrr", "—"),
                    }
                    for key, value in knowledge.items()
                ]
            )
        else:
            retrieval_table = pd.DataFrame(
                [
                    {
                        "后端": label,
                        "Top-1": f"{value.get('top1', '—')}/{value.get('n', '—')}",
                        "Top-3": f"{value.get('top3', '—')}/{value.get('n', '—')}",
                        "MRR": value.get("mrr", "—"),
                    }
                    for label, value in (("BGE dense", dense), ("TF-IDF", lexical))
                    if value
                ]
            )
        st.dataframe(retrieval_table, hide_index=True)
        if knowledge_version == "v0.7":
            st.caption(
                "Hybrid feature 权重在本轮 30 条同源回归集上校准；BGE cross-encoder 本轮没有超过 feature rerank，默认 auto 用 hybrid（模型未缓存时回退 lexical/feature）。"
            )
    else:
        st.info("还没有可用的检索评测记录。")

    st.markdown("#### 用户预试（目前可追溯的全部记录）")
    st.info(
        f"{pretest.get('summary', '—')}。{pretest.get('issues', '')}。"
        "这是小样本预试，不是完整用户研究；引用时不要写成“10 位用户”。"
    )
    st.caption("应用内匿名测评进行中（数据在本机管理后台）；这里只展示可追溯的历史预试，引用时不要和新测评混算。")

    st.markdown("#### 证据与报告")
    for label, path in (
        ("Agent 轨迹评测报告 v0.7（50-case）", "docs/eval_agent_report_v07.md"),
        ("Agent 轨迹评测报告", "docs/eval_agent_report.md"),
        ("SOP 检索评测 v0.7（Dense / Hybrid / Rerank）", "docs/eval_rag_report_v07.md"),
        ("Claim 级引用/数字核验 v0.7（10 条真实回答）", "docs/eval_claim_audit_report_v07.md"),
        ("工程可靠性与交付 v0.7（API /ready / smoke / 故障矩阵）", "docs/v0.7_engineering_delivery.md"),
        ("OpenAPI v0.7 契约快照", "docs/openapi_v0.7.json"),
        ("SOP 检索评测报告", "docs/eval_knowledge_report.md"),
        ("用户预试 P1 报告", "docs/user_test_p1_review.md"),
        ("用户预试 Q1/v0.3 报告", "docs/user_test_v3_report.md"),
        ("v0.7 发布说明（问题库）", "docs/v0.7_release_notes.md"),
        ("42 题场景问题清单", "docs/question_library.md"),
    ):
        st.markdown(f"- [{label}]({ec.link(path)})")
    st.caption("所有链接指向公开的 GitHub 仓库文档；本地也可在 docs/ 目录查看。")


def _render_chat() -> None:
    st.subheader("对话分析")
    if TEST_MODE:
        st.caption("用自然语言问这份模拟运营数据。每次回答后会出现 3 个「继续追问」，点一个就行。")
    else:
        st.caption(
            f"左侧 {QUESTION_COUNT} 个场景问题；每次回答后会有 3 个动态追问。"
            "回答会显示 SQL、检索依据、数字核验和可展开的执行轨迹。"
        )
    if not st.session_state.get("agent_messages"):
        if TEST_MODE:
            st.markdown("**不知道问什么？点下面这个推荐问题开始：**")
            if st.button(
                "机场晚高峰特惠车取消率偏高，下一步应该怎么查？",
                type="primary",
                width="stretch",
                key="ut_recommended_question",
            ):
                _ask("机场晚高峰特惠车取消率偏高，下一步应该怎么查？")
            st.caption("等回答出来后，下面会出现「继续追问」按钮；点其中一个。也可以直接在底部输入框自己问。")
        else:
            st.info(
                "可以从左侧选一个场景问题开始，也可以直接输入自己的问题。"
                "试试：“机场晚高峰特惠车取消率偏高，下一步应该怎么查？”"
            )

    for message_index, message in enumerate(st.session_state.get("agent_messages", [])):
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
                _render_auto_charts(message.get("charts") or [])
                _render_followups(message.get("followups") or [], message_index)

    pending = st.session_state.pop("pending_question", None)
    typed = st.chat_input("继续追问，例如：那快车呢？")
    question = pending or typed
    if question:
        _handle_question(question)


def _render_test_onboarding() -> None:
    st.title("帮我试用一个『网约车运营 AI 助手』")
    st.caption("个人学生项目 · 模拟数据 · 约 15 分钟 · 手机可做 · 匿名")
    st.markdown(
        "**这是一个什么工具？**  \n"
        "一个用聊天方式看网约车运营数据的小工具：能看订单和取消率、用自然语言问「为什么」、"
        "看 7 天简报、试算「如果取消率降了会怎样」。数据是程序生成的模拟数据，"
        "不是真实公司或平台数据；这不是要卖给你的产品，只是我的学生项目。"
    )
    st.markdown(
        "**想请你做什么？**  \n"
        "像第一次看到它的人一样，自己点一点，然后告诉我：哪里看得懂、哪里看不懂、哪里会让你误会。"
        "**没有标准答案，不是考试**；你卡住、找不到、觉得多余的地方，正是我最想知道的。"
    )
    st.markdown(
        "**流程和隐私：** 4 个小任务 + 最后 1 份小问卷，约 15 分钟。"
        "只记录匿名编号（P001、P002…）、操作和评价；不收集姓名、手机号；随时可以关闭退出。"
    )
    st.info(
        "📱 手机或电脑都能做。**如果是在微信里点开链接，请先长按链接 → 复制 → 打开手机浏览器 → 粘贴访问**；"
        "微信会拦截陌生网址，这不是链接坏了。打开后若长时间显示 CONNECTING，点浏览器刷新一次。"
    )
    with st.form("ut_onboarding"):
        consent = st.checkbox(
            "我了解：这是个人学生项目 + 模拟数据；本次会匿名记录操作和评价，仅用于改进产品。",
            value=False,
        )
        st.markdown("**填一下匿名背景（约 30 秒）**")
        identity = st.selectbox("你的身份", options=list(uts.BACKGROUND_OPTIONS["identity"]), key="ut_identity")
        major = st.text_input(
            "专业 / 方向（选填，填大类即可）",
            key="ut_major",
            max_chars=40,
            placeholder="例如：数据科学 / 市场营销 / 计算机",
        )
        experience = st.radio(
            "你是否做过运营、数据或产品相关的事（课程、社团、实习均可）？",
            options=list(uts.BACKGROUND_OPTIONS["experience"]),
            horizontal=True,
            key="ut_experience",
        )
        ai_frequency = st.radio(
            "你平时用 AI 对话工具（ChatGPT / DeepSeek / 豆包等）的频率？",
            options=list(uts.BACKGROUND_OPTIONS["ai_frequency"]),
            horizontal=True,
            key="ut_ai_frequency",
        )
        seen_before = st.radio(
            "之前是否看过或参加过这个项目？",
            options=list(uts.BACKGROUND_OPTIONS["seen_before"]),
            horizontal=True,
            key="ut_seen_before",
        )
        submitted = st.form_submit_button("同意并开始（约 15 分钟）", type="primary")

    if submitted:
        if not consent:
            st.error("请先勾选知情同意，再开始测评。")
            return
        _new_session()
        background = {
            "identity": identity,
            "major": major.strip(),
            "experience": experience,
            "ai_frequency": ai_frequency,
            "seen_before": seen_before,
        }
        try:
            pid = ut.create_participant(st.session_state["agent_session_id"], background)
        except Exception as exc:
            st.error("创建测评记录失败，请稍后再试。")
            st.caption(f"错误类型：{type(exc).__name__}")
            return
        st.session_state["ut_participant_id"] = pid
        st.session_state["ut_stage"] = "intro"
        st.session_state["ut_views_seen"] = set()
        st.session_state["ut_tasks_done"] = set()
        st.session_state["app_view"] = VIEW_OVERVIEW
        st.session_state["agent_messages"] = []
        try:
            ut.log_event(pid, "started", {"background": background})
        except Exception:
            pass
        st.rerun()

    st.caption("你只会得到一个匿名编号（P001、P002…）；不需要注册，也不会要求手机号或姓名。")


def _render_test_intro() -> None:
    pid = st.session_state.get("ut_participant_id", "")
    st.title("接下来你要做的 4 个任务")
    st.caption(f"匿名编号 {pid} · 约 15 分钟 · 数据为模拟数据 · 没有标准答案")
    st.markdown(
        "**这个工具一句话：** 把你想看的运营数据、想知道的「为什么」用自己的话问 AI，"
        "它再去查数并给出结论。接下来不用背操作——每一步页面顶部都会写明现在要做什么。"
    )
    with st.container(border=True):
        st.markdown(
            "**按顺序做 4 步：**  \n"
            "1. **看总览，找风险**（约 2 分钟）：第一眼觉得哪个风险最值得关注？  \n"
            "2. **问 AI 一个问题，再追问一次**（约 4 分钟）：点推荐问题 → 等回答 → 点「继续追问」。  \n"
            "3. **看近 7 天简报**（约 2 分钟）：找 2–3 个发现，留意哪些不能直接当承诺。  \n"
            "4. **做一次 What-if 试算**（约 3 分钟）：把目标取消率调到 12%。  \n"
            "5. **填测后问卷**（约 4 分钟）：做完 4 步会出现按钮。"
        )
    st.success(
        "不用怕点错：没有标准答案，也不是考试。看不懂、找不到、觉得多余的地方，"
        "请在最后问卷里直接说——那正是我想知道的。"
    )
    st.info(
        "手机操作提示：每步看完点页面底部的蓝色「下一步」；"
        "如果页面一直停在 CONNECTING，点浏览器的刷新按钮一次。"
    )
    if st.button("我准备好了，开始第 1 步 →", type="primary", width="stretch", key="ut_start_tasks"):
        st.session_state["ut_stage"] = "workbench"
        st.session_state["app_view"] = VIEW_OVERVIEW
        st.session_state.setdefault("ut_tasks_done", set())
        st.rerun()


def _render_test_task_footer(task_index: int) -> None:
    pid = st.session_state.get("ut_participant_id", "")
    total = len(TEST_TASKS)
    st.divider()
    st.caption("没有标准答案；按你的真实感觉走。每步看完点下面的按钮进入下一步。")

    def _advance() -> None:
        done = set(st.session_state.get("ut_tasks_done", set()))
        done.add(task_index)
        st.session_state["ut_tasks_done"] = done
        try:
            ut.log_event(pid, "task_done", {"step": task_index + 1, "view": TEST_TASKS[task_index]["view"]})
        except Exception:
            pass
        if task_index + 1 < total:
            _go(TEST_TASKS[task_index + 1]["view"])
        else:
            st.session_state["ut_stage"] = "survey"
            try:
                ut.log_event(pid, "survey_opened")
            except Exception:
                pass
            st.rerun()

    if task_index == 0:
        if st.button("✅ 我看完了，去第 2 步 →", type="primary", width="stretch", key="ut_next_0"):
            _advance()
    else:
        previous, following = st.columns([1, 2])
        if previous.button("← 上一步", width="stretch", key=f"ut_prev_{task_index}"):
            _go(TEST_TASKS[task_index - 1]["view"])
        next_label = (
            "✅ 4 个任务都做完了，去填问卷 →"
            if task_index + 1 == total
            else f"✅ 我看完了，去第 {task_index + 2} 步 →"
        )
        if following.button(next_label, type="primary", width="stretch", key=f"ut_next_{task_index}"):
            _advance()


def _render_test_workbench() -> None:
    pid = st.session_state.get("ut_participant_id", "")
    view = st.session_state.get("app_view", VIEW_OVERVIEW)
    if view not in TEST_TASK_VIEWS:
        st.session_state["app_view"] = VIEW_OVERVIEW
        st.rerun()

    task_index = TEST_TASK_VIEWS.index(view)
    task = TEST_TASKS[task_index]
    done = set(st.session_state.get("ut_tasks_done", set()))
    seen = st.session_state.setdefault("ut_views_seen", set())
    if view not in seen:
        seen.add(view)
        try:
            ut.log_event(pid, "view_opened", {"view": view})
        except Exception:
            pass

    st.markdown("### 🧪 网约车运营分析工作台 · 手机体验测评")
    st.caption(f"匿名编号 {pid} · 约 15 分钟 · 数据为模拟数据 · 没有标准答案")
    st.progress(len(done) / len(TEST_TASKS))
    st.caption(f"已完成 {len(done)} / {len(TEST_TASKS)} 个任务 · 当前：{task['step']}")
    with st.container(border=True):
        st.markdown(f"### {task['step']} · {task['short']}")
        st.markdown(task["goal"])
        st.caption(task["hint"])
    st.divider()

    if view == VIEW_OVERVIEW:
        _render_overview()
    elif view == VIEW_CHAT:
        _render_chat()
    elif view == VIEW_BRIEFING:
        _render_briefing()
    elif view == VIEW_WHATIF:
        _render_whatif()
    _render_test_task_footer(task_index)


def _render_test_survey() -> None:
    pid = st.session_state.get("ut_participant_id", "")
    st.title("最后一步：测后问卷")
    st.caption(f"匿名编号 {pid} · 约 5 分钟 · 按真实感受作答即可，提交后不能修改。")
    st.info("不是考试；没有标准答案。不会的题直接选「不确定」，看不懂/找不到的地方在开放题里直说就好。")
    st.markdown("#### 一、体验评价（1 = 非常不同意，5 = 非常同意）")
    with st.form("ut_survey"):
        likert: dict[str, int | None] = {}
        for key, text in uts.LIKERT_ITEMS:
            likert[key] = st.radio(
                text,
                options=[1, 2, 3, 4, 5],
                horizontal=True,
                index=None,
                key=f"ut_likert_{key}",
            )

        nps = st.radio(
            "你有多大可能把这个工具推荐给同学？（0 = 完全不会，10 = 非常愿意）",
            options=list(range(11)),
            horizontal=True,
            index=None,
            key="ut_nps",
        )

        st.markdown("#### 二、理解检查（按你的理解选）")
        comp_answers: dict[str, int | None] = {}
        for item in uts.COMPREHENSION_ITEMS:
            comp_answers[item["key"]] = st.radio(
                item["question"],
                options=list(range(len(item["options"]))),
                format_func=lambda value, opts=item["options"]: opts[value],
                index=None,
                key=f"ut_comp_{item['key']}",
            )

        st.markdown("#### 三、开放题（可不填）")
        favorite = st.text_area("你最喜欢哪一部分？为什么？", key="ut_favorite")
        confusing = st.text_area("哪一部分让你犹豫、困惑，或者觉得多余？", key="ut_confusing")
        one_change = st.text_area("如果只能改一件事，你会改什么？", key="ut_one_change")
        extra = st.text_area("还有什么想告诉我的？", key="ut_extra")
        submitted = st.form_submit_button("提交问卷（完成后结束）", type="primary")

    if submitted:
        missing = []
        if any(value is None for value in likert.values()):
            missing.append("7 道体验评价")
        if nps is None:
            missing.append("推荐意愿")
        if any(value is None for value in comp_answers.values()):
            missing.append("4 道理解检查")
        if missing:
            st.error("还有没作答的部分：" + "、".join(missing) + "。请补全后再提交。")
            return

        comprehension: dict[str, str] = {}
        comprehension_raw: dict[str, dict] = {}
        for item in uts.COMPREHENSION_ITEMS:
            answer = comp_answers[item["key"]]
            if answer == item["correct"]:
                outcome = "correct"
            elif answer == item["unsure"]:
                outcome = "unsure"
            else:
                outcome = "wrong"
            comprehension[item["key"]] = outcome
            comprehension_raw[item["key"]] = {
                "answer": item["options"][answer],
                "correct": answer == item["correct"],
            }

        response = {
            "participant_id": pid,
            "session_id": st.session_state.get("agent_session_id"),
            "likert": {key: int(value) for key, value in likert.items() if value is not None},
            "nps": int(nps),
            "comprehension": comprehension,
            "comprehension_raw": comprehension_raw,
            "open": {
                "favorite": favorite.strip(),
                "confusing": confusing.strip(),
                "one_change": one_change.strip(),
                "extra": extra.strip(),
            },
            "views_seen": sorted(st.session_state.get("ut_views_seen", set())),
        }
        try:
            ut.save_response(pid, response)
            ut.log_event(pid, "survey_submitted", {"nps": int(nps)})
        except Exception as exc:
            st.error("提交失败，请稍后重试。")
            st.caption(f"错误类型：{type(exc).__name__}")
            return
        st.session_state["ut_stage"] = "done"
        st.rerun()


def _render_test_done() -> None:
    pid = st.session_state.get("ut_participant_id", "")
    st.title("谢谢你帮忙！")
    st.success("你的测评已经提交成功，问卷写完了。")
    st.markdown(f"匿名编号：**{pid}**")
    st.caption("现在可以关闭这个页面了；不需要再做其他操作。")
    st.balloons()


def _render_admin() -> None:
    st.title("v0.7 用户测评后台")
    if not st.session_state.get("ut_admin_ok"):
        st.caption("仅管理员可见。口令文件在本机 data/user_test_admin_key.txt。")
        entered = st.text_input("管理员口令", type="password", key="ut_admin_key_input")
        if st.button("进入后台", type="primary", key="ut_admin_login"):
            if entered == ut.get_admin_key():
                st.session_state["ut_admin_ok"] = True
                st.rerun()
            else:
                st.error("口令不对。")
        return

    data = ut.load_all()
    participants = data["participants"]
    responses = data["responses"]
    events = data["events"]
    completed_ids = {item["participant_id"] for item in responses}
    started = len(participants)
    completed = len(completed_ids)
    question_events = [item for item in events if item["event"] == "question_asked"]
    followup_count = sum(1 for item in question_events if item["payload"].get("followup"))
    latest = responses[-1]["submitted_at"] if responses else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("开始测评人数", started)
    c2.metric("提交问卷人数", completed)
    c3.metric("完成率", f"{completed / started * 100:.1f}%" if started else "—")
    c4.metric("最近提交", latest[:16] if latest != "—" else "—")
    st.caption(
        f"匿名记录：共 {len(events)} 条事件，提问 {len(question_events)} 次，"
        f"其中动态追问 {followup_count} 次。"
    )
    if started:
        completion_low, completion_high = wilson_interval(completed, started)
        st.caption(
            f"完成率的 Wilson 95% CI：{completion_low:.1f}%–{completion_high:.1f}%"
            f"（{completed}/{started}）；样本较小，仅作方向参考。"
        )

    if not responses:
        st.info("还没有人提交测评问卷。把带 ?test=1 的链接发给测试者后，这里会实时读取本机 data/user_test_v0.7.db。")
        return

    st.markdown("#### 体验评分（1–5）")
    likert_rows = []
    for key, label in uts.LIKERT_ITEMS:
        values = [
            float(item["data"].get("likert", {}).get(key))
            for item in responses
            if isinstance(item["data"].get("likert", {}).get(key), (int, float))
        ]
        series = pd.Series(values)
        likert_rows.append(
            {
                "题项": label,
                "n": len(values),
                "均值": round(float(series.mean()), 2) if values else "—",
                "中位数": round(float(series.median()), 2) if values else "—",
                "范围": f"{int(values and min(values)) if values else '—'}–{int(values and max(values)) if values else '—'}",
            }
        )
    st.dataframe(pd.DataFrame(likert_rows), hide_index=True)
    nps_values = [float(item["data"].get("nps")) for item in responses if isinstance(item["data"].get("nps"), (int, float))]
    if nps_values:
        st.caption(f"推荐意愿（0–10）：n={len(nps_values)}，均值 {sum(nps_values)/len(nps_values):.1f}")

    st.markdown("#### 理解检查")
    comp_rows = []
    for item in uts.COMPREHENSION_ITEMS:
        key = item["key"]
        values = [item["data"].get("comprehension", {}).get(key, "missing") for item in responses]
        n = len(values)
        comp_rows.append(
            {
                "题": item["question"],
                "正确": sum(1 for value in values if value == "correct"),
                "错误": sum(1 for value in values if value == "wrong"),
                "不确定": sum(1 for value in values if value == "unsure"),
                "正确率": f"{sum(1 for value in values if value == 'correct') / n * 100:.0f}%" if n else "—",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True)

    st.markdown("#### 使用行为（自动记录）")
    views: dict[str, set[str]] = {}
    for item in events:
        if item["event"] == "view_opened":
            view = str(item["payload"].get("view", ""))
            views.setdefault(view, set()).add(item["participant_id"])
    if views:
        view_table = pd.DataFrame(
            [{"页面": view, "打开人数": len(ids)} for view, ids in sorted(views.items(), key=lambda kv: len(kv[1]), reverse=True)]
        )
        st.dataframe(view_table, hide_index=True)
    asked_people = {item["participant_id"] for item in question_events}
    st.caption(
        f"提问人数：{len(asked_people)}；提问总数：{len(question_events)}；"
        f"动态追问次数：{followup_count}"
    )
    task_people: dict[int, set[str]] = {}
    survey_opened_people: set[str] = set()
    for item in events:
        if item["event"] == "task_done":
            step = item["payload"].get("step")
            if isinstance(step, int):
                task_people.setdefault(step, set()).add(item["participant_id"])
        elif item["event"] == "survey_opened":
            survey_opened_people.add(item["participant_id"])
    if task_people:
        st.caption(
            "任务确认人数："
            + "；".join(f"第 {step} 步 {len(task_people[step])} 人" for step in sorted(task_people))
        )
    if survey_opened_people:
        st.caption(f"打开过问卷的人数：{len(survey_opened_people)}")

    st.markdown("#### 参与者背景")
    background_rows = []
    for field, label in (
        ("identity", "身份"),
        ("experience", "运营/数据/产品经历"),
        ("ai_frequency", "AI 工具频率"),
        ("seen_before", "之前看过项目"),
    ):
        counts: dict[str, int] = {}
        for participant in participants:
            value = str(participant.get("background", {}).get(field, "未填"))
            counts[value] = counts.get(value, 0) + 1
        for value, count in counts.items():
            background_rows.append({"维度": label, "选项": value, "人数": count})
    if background_rows:
        st.dataframe(pd.DataFrame(background_rows), hide_index=True)

    st.markdown("#### 开放反馈")
    open_rows = []
    for item in responses:
        opened = item["data"].get("open", {})
        open_rows.append(
            {
                "编号": item["participant_id"],
                "最喜欢": opened.get("favorite", ""),
                "困惑/多余": opened.get("confusing", ""),
                "改动一件": opened.get("one_change", ""),
                "其他": opened.get("extra", ""),
            }
        )
    st.dataframe(pd.DataFrame(open_rows), hide_index=True)

    with st.expander("原始数据与导出", expanded=False):
        flat_rows = []
        for item in responses:
            d = item["data"]
            participant = next((p for p in participants if p["participant_id"] == item["participant_id"]), {})
            row = {
                "participant_id": item["participant_id"],
                "submitted_at": item["submitted_at"],
                "identity": participant.get("background", {}).get("identity", ""),
                "experience": participant.get("background", {}).get("experience", ""),
                "ai_frequency": participant.get("background", {}).get("ai_frequency", ""),
                "seen_before": participant.get("background", {}).get("seen_before", ""),
                "nps": d.get("nps"),
            }
            for key, _ in uts.LIKERT_ITEMS:
                row[f"likert_{key}"] = d.get("likert", {}).get(key)
            for comp in uts.COMPREHENSION_ITEMS:
                row[f"comp_{comp['key']}"] = d.get("comprehension", {}).get(comp["key"])
            for key in ("favorite", "confusing", "one_change", "extra"):
                row[key] = d.get("open", {}).get(key)
            row["views_seen"] = " | ".join(d.get("views_seen", []))
            flat_rows.append(row)
        raw = pd.DataFrame(flat_rows)
        st.dataframe(raw, hide_index=True)
        st.download_button(
            "⬇️ 下载测评结果 CSV",
            data=raw.to_csv(index=False).encode("utf-8-sig"),
            file_name="v0.7_user_test_responses.csv",
            mime="text/csv",
            key="download_ut_csv",
        )
        st.caption(f"原始数据库：{ut.DB_FILE}")


if ADMIN_MODE:
    _render_admin()
    st.stop()

if TEST_MODE:
    if not st.session_state.get("ut_participant_id"):
        _render_test_onboarding()
        st.stop()
    st.session_state.setdefault("ut_stage", "intro")
    if st.session_state["ut_stage"] == "intro":
        _render_test_intro()
        st.stop()
    if st.session_state["ut_stage"] == "survey":
        _render_test_survey()
        st.stop()
    if st.session_state["ut_stage"] == "done":
        _render_test_done()
        st.stop()
    _render_test_workbench()
    st.stop()


with st.sidebar:
    st.markdown("### 工作台")
    view = st.radio("页面", VIEWS, key="app_view", label_visibility="collapsed")
    st.divider()
    st.markdown("### 多轮会话")
    st.caption("同一会话记住最近 3 轮；可以直接问“那快车呢？”")
    if st.button("＋ 新对话", width="stretch", key="new_agent_session"):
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
    st.markdown("### 场景问题库")
    st.caption(f"{len(QUESTION_GROUPS)} 个场景 · {QUESTION_COUNT} 个问题，点一个直接问")
    group_keys = [group.key for group in QUESTION_GROUPS]
    group_titles = {
        group.key: f"{group.icon} {group.title}（{len(group.questions)}）"
        for group in QUESTION_GROUPS
    }
    selected_key = st.selectbox(
        "场景分类",
        options=group_keys,
        format_func=group_titles.__getitem__,
        key="question_group_key",
    )
    group = get_group(selected_key)
    st.caption(group.description)
    for index, question in enumerate(group.questions):
        if st.button(question, width="stretch", key=f"library_{group.key}_{index}"):
            _ask(question)
    if st.button("🎲 随机来一题", width="stretch", key="random_question"):
        _ask(random.choice(all_questions()))
    st.divider()
    if st.session_state.get("agent_messages"):
        st.download_button(
            "⬇️ 导出当前对话 Markdown",
            data=messages_to_markdown(st.session_state["agent_messages"]),
            file_name="网约车运营分析_对话记录.md",
            mime="text/markdown",
            key="export_chat",
            width="stretch",
        )
    st.caption(
        f"v0.7：{QUESTION_COUNT} 个场景问题 + 动态追问 + 运营总览 + 一键简报 + "
        "What-if 试算 + 对比 + 评测中心。"
    )
    st.caption("数据为模拟数据，不代表真实城市或平台。")


st.title("网约车运营分析工作台")
st.caption(
    "v0.7 · 场景问题库 · 动态追问 · 运营总览 · 一键简报 · What-if 试算　｜　"
    "底层为 LangGraph → RAG → Tool-calling SQL → 核验 → 记忆"
)

if view == VIEW_OVERVIEW:
    _render_overview()
elif view == VIEW_CHAT:
    _render_chat()
elif view == VIEW_BRIEFING:
    _render_briefing()
elif view == VIEW_WHATIF:
    _render_whatif()
elif view == VIEW_COMPARE:
    _render_compare()
elif view == VIEW_EVAL:
    _render_eval_center()
