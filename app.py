"""Streamlit demo: ask a Chinese question, let the LLM write SQL, run it, show the result."""

from pathlib import Path

import pandas as pd
import streamlit as st

from assistant_v2 import ask_v2
from answer_layer import generate_answer
from generate_sql import SCHEMA, run_select


ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="网约车运营数据 AI 分析助手", layout="wide")

EXAMPLES = [
    "各车型的平均成交价分别是多少？",
    "各区域的成交订单量前 5 名是哪些？",
    "不同天气的订单取消率分别是多少？",
    "哪种车型的平均成交价最高？",
    "哪个小时的订单量最高？",
    "雪天的取消率是多少（百分比，保留两位小数）？",
    "最近订单是不是变少了？",
]


@st.cache_data
def preview_data():
    df = pd.read_csv(ROOT / "data" / "rides.csv")
    return df.head(5)


def render_retrieval(hits: list[dict]) -> None:
    """Show which metric cards were retrieved for this question."""
    if not hits:
        return
    with st.expander("本次检索到的指标口径（TF-IDF Top-3）"):
        for hit in hits:
            st.markdown(
                f"**{hit['title']}**　`{hit['id']}`　相似度 {hit['score']:.2f}  \n"
                f"{hit.get('definition', '')}"
            )
        st.caption(
            "检索器只提供指标定义与边界提醒，不包含查询结果；"
            "模型仍要生成 SQL 并由程序只读执行。"
        )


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
st.caption("口语化提问 → LLM 查询并直接给出答案；信息不足时先澄清；SQL 和明细可展开核对")

question = st.text_input("你想了解什么？", key="question")

if st.button("开始分析", type="primary"):
    if not question.strip():
        st.warning("请先输入一个问题。")
    else:
        with st.spinner("模型正在理解问题……"):
            try:
                response = ask_v2(question)
            except Exception as exc:
                st.error("这次没有成功调用模型，可以稍后再试。")
                st.code(repr(exc))
            else:
                model = response.get("model", "")
                if response["type"] == "clarify":
                    st.info("需要先澄清，暂时不生成 SQL")
                    st.markdown(response["message"])
                    st.caption(
                        "提示：补充时间范围、指标口径或分析目的后再试。"
                        "信息不足时先澄清，是为了避免给出看似精确但实际不可靠的结果。"
                    )
                elif response["type"] == "sql":
                    try:
                        result = run_select(response["sql"])
                    except Exception as exc:
                        st.error("模型生成了 SQL，但执行失败。可以在下面看到 SQL 细节。")
                        st.code(response["sql"], language="sql")
                        st.code(repr(exc))
                    else:
                        try:
                            with st.spinner("正在把查询结果整理成答案……"):
                                answer = generate_answer(question, response["sql"], result)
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
                            st.caption("回答由模型根据查询结果生成，数字已做自动核对；完整依据可展开查看。")
                else:
                    st.error("模型回复格式无法解析，暂时没有执行任何 SQL。")
                    st.code(response.get("raw", ""))
                render_retrieval(response.get("retrieval", []))
                if response["type"] != "invalid":
                    st.caption(f"模型：{model}　｜　v0.3 回答模式（SQL + 结论）")

with st.expander("查看数据表结构与口径"):
    st.code(SCHEMA)

with st.expander("查看数据前 5 行"):
    st.dataframe(preview_data(), hide_index=True, width="stretch")
