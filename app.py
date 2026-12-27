"""Streamlit demo: ask a Chinese question, let the LLM write SQL, run it, show the result."""

from pathlib import Path

import pandas as pd
import streamlit as st

from generate_sql import SCHEMA, extract_sql, make_client, run_select


ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="网约车运营数据 AI 分析助手", layout="wide")

EXAMPLES = [
    "各车型的平均成交价分别是多少？",
    "各区域的成交订单量前 5 名是哪些？",
    "不同天气的订单取消率分别是多少？",
    "哪种车型的平均成交价最高？",
    "哪个小时的订单量最高？",
    "雪天的取消率是多少（百分比，保留两位小数）？",
]


@st.cache_resource(show_spinner=False)
def get_client():
    return make_client()


@st.cache_data
def preview_data():
    df = pd.read_csv(ROOT / "data" / "rides.csv")
    return df.head(5)


def render_result(result: pd.DataFrame) -> None:
    """Show one-row answers as metrics, larger result sets as table (+ bar chart)."""
    if result.empty:
        st.info("查询返回了空结果，请检查问题或 SQL。")
        return

    category_hints = {"hour", "is_weekend", "is_holiday", "road_ice"}
    categorical = [
        col
        for col in result.columns
        if not pd.api.types.is_numeric_dtype(result[col])
        or (col in category_hints and result[col].nunique() <= 30)
    ]
    numeric = [
        col
        for col in result.columns
        if pd.api.types.is_numeric_dtype(result[col])
        and not pd.api.types.is_bool_dtype(result[col])
        and col not in categorical
    ]

    # 单行结果通常是“最高/最低/是多少”的答案，用指标卡比一根柱子的图更清楚。
    if len(result) == 1:
        row = result.iloc[0]
        prefix = f"{row[categorical[0]]}｜" if categorical else ""
        for col in numeric[:3]:
            st.metric(prefix + str(col), str(row[col]))
        if not numeric:
            for col in result.columns[:3]:
                st.metric(str(col), str(row[col]))
        return

    st.dataframe(result, hide_index=True, width="stretch")
    if len(result) > 30:
        return

    if not categorical or not numeric or not result[categorical[0]].is_unique:
        return

    category_col = categorical[0]
    if len(numeric) == 1:
        metric_col = numeric[0]
    else:
        metric_col = st.selectbox(
            "选择图表要展示的数值指标",
            numeric,
            key="chart_metric_" + "_".join(numeric),
        )

    st.markdown("#### 结果图")
    st.bar_chart(
        result[[category_col, metric_col]],
        x=category_col,
        y=metric_col,
        sort=False,
        width="stretch",
    )
    st.caption("图表仅根据本次查询结果自动生成；请先确认 SQL 的含义和口径。")


if "question" not in st.session_state:
    st.session_state["question"] = EXAMPLES[0]

with st.sidebar:
    st.markdown("### 示例问题")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state["question"] = example
    st.divider()
    st.caption("数据为 Python 程序生成的模拟数据，不代表任何真实城市或平台。")

st.title("网约车运营数据 AI 分析助手")
st.caption("输入中文问题 → LLM 生成 SQL → 只读查询 SQLite → 显示结果表")

question = st.text_input("你想了解什么？", key="question")

if st.button("开始分析", type="primary"):
    if not question.strip():
        st.warning("请先输入一个问题。")
    else:
        with st.spinner("模型正在生成 SQL 并查询数据……"):
            try:
                client, model = get_client()
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "你是一个严谨的 SQLite 数据分析助手。请只输出一条 SQLite SELECT 语句，"
                                "不要解释，不要 markdown 代码块。只使用下面给出的字段，不要编造表或字段。\n"
                                + SCHEMA
                            ),
                        },
                        {"role": "user", "content": question},
                    ],
                )
                raw_sql = response.choices[0].message.content or ""
                sql = extract_sql(raw_sql)
                result = run_select(sql)
            except Exception as exc:
                st.error("这次没有成功生成/执行 SQL，可以换个问法再试。")
                st.code(repr(exc))
            else:
                st.markdown("#### 模型生成的 SQL")
                st.code(sql, language="sql")
                st.markdown("#### 查询结果")
                render_result(result)
                st.caption(f"模型：{model}　｜　自动检查仅表示 SQL 已通过只读校验，结果仍需人工核对。")

with st.expander("查看数据表结构与口径"):
    st.code(SCHEMA)

with st.expander("查看数据前 5 行"):
    st.dataframe(preview_data(), hide_index=True, width="stretch")
