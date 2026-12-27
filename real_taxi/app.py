"""Streamlit page for the real Harbin taxi pilot (2015 aggregate data).

Run from the project root:
    streamlit run real_taxi/app.py --server.port 8502
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from answer_layer import generate_answer  # noqa: E402
from real_taxi.assistant import DB_FILE, ask_real_taxi, load_system_prompt, run_real_select  # noqa: E402


st.set_page_config(page_title="哈尔滨出租车运营数据分析（2015）", layout="wide")

EXAMPLES = [
    "这五天里，哪一天的出租车订单最多？",
    "五天加起来，哪个小时订单最多？",
    "晚高峰比早高峰多多少单？",
    "周末和工作日相比，平均每天的订单量分别是多少？",
    "2015年1月6日订单最多的是几点？",
    "哈尔滨现在的网约车订单哪个时段最多？",
]


def render_result(result: pd.DataFrame) -> None:
    if result.empty:
        st.info("查询返回了空结果，请检查问题或 SQL。")
        return

    categorical = [
        col for col in result.columns if not pd.api.types.is_numeric_dtype(result[col])
    ]
    numeric = [
        col
        for col in result.columns
        if pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col])
    ]

    if len(result) == 1 and numeric:
        row = result.iloc[0]
        prefix = f"{row[categorical[0]]}｜" if categorical else ""
        for col in numeric[:3]:
            st.metric(prefix + str(col), str(row[col]))
        if not numeric:
            for col in result.columns[:3]:
                st.metric(str(col), str(row[col]))
        return

    st.dataframe(result, hide_index=True, width="stretch")
    if not categorical or not numeric or len(result) > 30 or not result[categorical[0]].is_unique:
        return

    st.markdown("#### 结果图")
    st.bar_chart(
        result[[categorical[0], numeric[0]]],
        x=categorical[0],
        y=numeric[0],
        sort=False,
        width="stretch",
    )


def real_taxi_schema_text() -> str:
    prompt = load_system_prompt()
    start = prompt.index("【数据表（SQLite）】")
    end = prompt.index("【口径规则】")
    return prompt[start:end].strip()


if not DB_FILE.exists():
    st.error("未找到真实出租车试点数据库。请先在项目根目录运行：python real_taxi\\load_real_taxi.py")
    st.stop()

if "question" not in st.session_state:
    st.session_state["question"] = EXAMPLES[0]

with st.sidebar:
    st.markdown("### 示例问题")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state["question"] = example
    st.divider()
    st.caption("数据：2015-01-03 至 2015-01-07，共 5 天。")
    st.caption("哈尔滨巡游出租车 GPS 衍生聚合数据；不是网约车，也不是当前实时数据。")

st.title("哈尔滨出租车运营数据分析助手（2015）")
st.caption("真实公开数据试点 · 5 天巡游出租车聚合数据 · 可查询、缺信息会先澄清")

st.warning(
    "这是独立的真实数据试点：巡游出租车，不是网约车；时间为 2015-01-03 至 2015-01-07。"
    "数据来自第三方公开科研衍生聚合表，并非官方实时统计。原来的模拟网约车页面保持不变。"
)

overview = run_real_select(
    "SELECT COUNT(*) AS days, SUM(total_trip_cnt) AS total_trips, "
    "ROUND(SUM(total_distance_km), 0) AS total_distance_km FROM daily_overview"
)
if not overview.empty:
    row = overview.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("覆盖天数", f"{int(row['days'])} 天")
    c2.metric("五天出租车订单", f"{int(row['total_trips']):,}")
    c3.metric("五天总里程（公里）", f"{int(row['total_distance_km']):,}")

question = st.text_input("用中文问一个关于这五天出租车运营的问题：", key="question")

if st.button("开始分析", type="primary"):
    if not question.strip():
        st.warning("请先输入一个问题。")
    else:
        with st.spinner("模型正在理解问题……"):
            try:
                response = ask_real_taxi(question)
            except Exception as exc:
                st.error("这次没有成功调用模型，可以稍后再试。")
                st.code(repr(exc))
            else:
                if response["type"] == "clarify":
                    st.info("需要先澄清，暂时不生成 SQL")
                    st.markdown(response["message"])
                    st.caption("提示：当前真实数据没有价格、天气、区域、平台、司机收入等字段。")
                elif response["type"] == "sql":
                    try:
                        result = run_real_select(response["sql"])
                    except Exception as exc:
                        st.error("模型生成了 SQL，但执行失败。")
                        st.code(response["sql"], language="sql")
                        st.code(repr(exc))
                    else:
                        try:
                            with st.spinner("正在把查询结果整理成答案……"):
                                answer = generate_answer(
                                    question,
                                    response["sql"],
                                    result,
                                    schema_text=real_taxi_schema_text(),
                                )
                        except Exception as exc:
                            st.warning("已经查到数据，但这次没有成功生成简洁答案；可以展开下方依据查看。")
                            st.code(repr(exc))
                            with st.expander("查看依据：模型生成的 SQL 与查询结果", expanded=True):
                                st.code(response["sql"], language="sql")
                                render_result(result)
                        else:
                            st.markdown("#### 回答")
                            st.markdown(f"### {answer['answer']}")
                            if not answer["grounded"]:
                                st.warning(
                                    "回答里出现了查询结果中没有的数字，请先展开下方依据核对："
                                    + "、".join(str(v) for v in answer["ungrounded_numbers"])
                                )
                            with st.expander("查看依据：模型生成的 SQL 与查询结果"):
                                st.code(response["sql"], language="sql")
                                render_result(result)
                else:
                    st.error("模型回复格式无法解析，暂时没有执行任何 SQL。")
                    st.code(response.get("raw", ""))

with st.expander("查看真实数据表说明与限制"):
    st.markdown(
        """
- 数据范围：**2015-01-03 至 2015-01-07**，共 5 天，哈尔滨巡游出租车。
- 表：`daily_overview`（5 行）、`hourly_trend`（120 行）、`time_period_summary`（25 行）、`trip_structure`（180 行）、`peak_windows`（15 行）。
- `trip_cnt` / `total_trip_cnt` 是出租车行程数（订单量），不是乘客数。
- 没有价格、天气、区域、平台、司机个人、乘客信息；问这些会先澄清，不会硬答。
- 这是第三方公开科研数据衍生聚合表，不是官方实时统计，许可不明确；数据只在本地使用，不提交 GitHub。
"""
    )

with st.expander("查看每天的真实汇总数据"):
    st.dataframe(
        run_real_select(
            "SELECT stat_date, total_trip_cnt, active_vehicle_cnt, "
            "ROUND(avg_vehicle_speed_kmh, 2) AS avg_vehicle_speed_kmh, "
            "hourly_peak_hour, hourly_peak_trip_cnt FROM daily_overview ORDER BY stat_date"
        ),
        hide_index=True,
        width="stretch",
    )
