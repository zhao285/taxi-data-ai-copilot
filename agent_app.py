"""Streamlit workbench for the v0.7 analytics Agent and operations desk."""

from __future__ import annotations

import random
import uuid

import pandas as pd
import streamlit as st

import analytics as an
import eval_center as ec
from auto_charts import build_auto_charts
from briefing import briefing_to_markdown, build_briefing
from export_utils import messages_to_markdown
from graph_workflow import run_workflow
from question_library import QUESTION_COUNT, QUESTION_GROUPS, all_questions, get_group, suggest_followups
from session_store import get_session_turns


st.set_page_config(page_title="网约车运营分析工作台 v0.7", layout="wide")

VIEW_OVERVIEW = "📊 运营总览"
VIEW_CHAT = "💬 对话分析"
VIEW_BRIEFING = "🧾 一键简报"
VIEW_WHATIF = "⚗️ What-if 试算"
VIEW_COMPARE = "⚖️ 对比"
VIEW_EVAL = "🧪 评测中心"
VIEWS = (VIEW_OVERVIEW, VIEW_CHAT, VIEW_BRIEFING, VIEW_WHATIF, VIEW_COMPARE, VIEW_EVAL)


@st.cache_data(show_spinner=False)
def _rides() -> pd.DataFrame:
    return an.load_rides()


def _go(view: str) -> None:
    """Navigate to another workbench view safely (before the radio re-renders)."""
    st.session_state["_go_view"] = view
    st.rerun()


def _ask(question: str) -> None:
    """Send a curated question to the chat view, preserving the session."""
    st.session_state["pending_question"] = question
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
            _ask(suggestion)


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

        try:
            charts = build_auto_charts(result.get("trace") or [], question)
        except Exception:
            charts = []
        _render_auto_charts(charts)

        followups = suggest_followups(question, result) if result.get("answer") else []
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
        )
        columns = st.columns(len(risks))
        for index, (column, risk) in enumerate(zip(columns, risks)):
            with column.container(border=True):
                st.markdown(f"**{risk['label']}**")
                st.metric(
                    "取消率",
                    f"{risk['cancel_rate']:.2f}%",
                    f"{risk['excess_pp']:+.2f}pp vs 整体",
                    delta_color="inverse",
                )
                st.caption(f"{risk['cancelled']} / {risk['orders']} 单取消")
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

    if baseline["cancel_rate"] > 0:
        default_target = round(max(0.0, baseline["cancel_rate"] - 3.0), 2)
        target = st.slider(
            "假设目标取消率（%）",
            min_value=0.0,
            max_value=float(round(baseline["cancel_rate"], 2)),
            value=float(default_target),
            step=0.1,
            key=f"whatif_target_{region}_{band}_{car_type}",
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
    st.caption("当前可追溯的自动评测与用户预试；新用户评测等全部功能稳定后再统一开始。")
    summary = ec.load_eval_summary()
    agent = summary.get("agent") or {}
    knowledge = summary.get("knowledge") or {}
    dense = knowledge.get("dense") or {}
    lexical = knowledge.get("lexical") or {}
    pretest = summary.get("user_pretest") or {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Agent 轨迹评测", f"{agent.get('passed', '—')}/{agent.get('cases', '—')}")
    m2.metric("有数据 grounded", f"{agent.get('grounded_rate_on_data_runs', 0):.2f}" if agent else "—")
    m3.metric("SOP 检索 Top-1", f"BGE {dense.get('top1', '—')}/{dense.get('n', '—')}")
    m4.metric("pytest 用例", f"{summary.get('pytest_count', '—')} 个")

    st.caption(
        "Agent 轨迹评测是作者自建的 7 个 case / 8 个 run 自动初筛，不是独立 benchmark；"
        "SOP 检索是 12 条同源手工查询，BGE Top-1 12/12、TF-IDF Top-1 6/12、Top-3 均为 12/12。"
    )
    st.markdown("#### Agent 轨迹评测（v0.6 快照）")
    records = summary.get("agent_records") or []
    if records:
        table = pd.DataFrame(
            [
                {
                    "ID": item.get("id"),
                    "问题": item.get("question"),
                    "结果": "通过" if item.get("success") else "未通过",
                    "耗时（s）": round(float(item.get("elapsed_ms", 0)) / 1000, 2),
                }
                for item in records
            ]
        )
        st.dataframe(table, hide_index=True)
    else:
        st.info("还没有可用的评测记录。")

    st.markdown("#### 知识库检索评测（v0.6 快照）")
    if dense or lexical:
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
    else:
        st.info("还没有可用的检索评测记录。")

    st.markdown("#### 用户预试（目前可追溯的全部记录）")
    st.info(
        f"{pretest.get('summary', '—')}。{pretest.get('issues', '')}。"
        "这是小样本预试，不是完整用户研究；引用时不要写成“10 位用户”。"
    )
    st.caption("等所有功能完成后再统一招募新一批测试者，并记录问题库/追问的实际使用情况。")

    st.markdown("#### 证据与报告")
    for label, path in (
        ("Agent 轨迹评测报告", "docs/eval_agent_report.md"),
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
    st.caption(
        f"左侧 {QUESTION_COUNT} 个场景问题；每次回答后会有 3 个动态追问。"
        "回答会显示 SQL、检索依据、数字核验和可展开的执行轨迹。"
    )
    if not st.session_state.get("agent_messages"):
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
