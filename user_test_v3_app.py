"""Simplified user test console for the v0.3 answer-first presentation.

Only one group is required: six tasks, all shown with the new answer-first
view. Earlier Q1 table-only records remain in the CSV as an optional baseline.
The SQL/clarification logic is the same ask_v2 used by the product.

Run:
    streamlit run user_test_v3_app.py --server.port 8504
Records: docs/user_test_v3_records.csv (local, anonymous IDs only).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from answer_layer import generate_answer  # noqa: E402
from assistant_v2 import ask_v2  # noqa: E402
from eval_answers import answer_matches  # noqa: E402
from eval_colloquial import check_expected  # noqa: E402
from generate_sql import run_select  # noqa: E402


RECORD_FILE = ROOT / "docs" / "user_test_v3_records.csv"
CASES = {c["id"]: c for c in json.loads((ROOT / "eval_colloquial_cases.json").read_text(encoding="utf-8"))}
PARTICIPANTS = ["Q1", "Q2", "Q3", "Q4", "Q5"]
TASKS = [
    {"id": "V1", "case_id": "C01", "text": "看看这份数据里，晚上大概几点最忙？"},
    {"id": "V2", "case_id": "C11", "text": "周末和工作日比，平均每天哪个订单量更多？"},
    {"id": "V3", "case_id": "C12", "text": "下雨天比晴天取消率高多少？"},
    {"id": "V4", "case_id": "C13", "text": "订单量排名前三的区域是哪些？"},
    {"id": "V5", "case_id": "C16", "text": "最近订单是不是变少了？"},
    {"id": "V6", "case_id": "C18", "text": "帮我提升机场订单收入，该怎么做？"},
]
MODE_LABEL = {"table": "结果表", "answer": "一句话回答"}
FIELDS = [
    "participant_id", "group", "order_index", "mode", "task_id", "task_text",
    "question_typed", "started_at", "elapsed_seconds", "response_type", "sql",
    "message", "answer", "answer_chars", "answer_grounded", "answer_matches_expected",
    "auto_correct", "clarity_1_5", "answered_task", "needs_table", "total_tokens",
    "answer_total_tokens", "model",
]


def read_records() -> list[dict]:
    if not RECORD_FILE.exists():
        return []
    with RECORD_FILE.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def append_record(record: dict) -> None:
    RECORD_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new = not RECORD_FILE.exists()
    with RECORD_FILE.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({key: record.get(key, "") for key in FIELDS})


def mode_order(participant_id: str) -> list[str]:
    # Simplified after user feedback: show the new answer view only, one group.
    return ["answer"]


def next_item(participant_id: str) -> dict | None:
    done = {(r["participant_id"], r["mode"], r["task_id"]) for r in read_records()}
    for group_index, mode in enumerate(mode_order(participant_id), start=1):
        for task in TASKS:
            if (participant_id, mode, task["id"]) not in done:
                return {"mode": mode, "group": group_index, "task": task}
    return None


def assess(task: dict, response: dict) -> bool:
    case = CASES[task["case_id"]]
    if case["expected_behavior"] == "sql":
        if response["type"] != "sql":
            return False
        try:
            return check_expected(run_select(response["sql"]), case["expected"])
        except Exception:
            return False
    return response["type"] == "clarify"


def reset_flow() -> None:
    for key in ["started", "finished", "current", "stage", "last", "previous_time", "last_query"]:
        st.session_state.pop(key, None)


st.set_page_config(page_title="v0.3 用户测试控制台", layout="wide")
st.title("网约车数据分析助手 · v0.3 呈现方式测试")
st.caption("管理员使用：比较『只看 SQL + 结果表』和『一句话回答 + 可展开依据』。参与者只看到任务和回答。")

if not st.session_state.get("started"):
    st.markdown(
        """
### 管理员说明
- 参与者编号用 Q1~Q5，无需真实姓名。
- **简化测试：只做一组 6 题，全部直接显示新的一句话回答。** 不再要求看两遍。
- Q1 之前做过的 6 条“只有结果表”的记录保留为历史对照，不会删除。
- 每题后请参与者评：是否一眼能看懂、是否回答了任务、还需要自己看表吗。
- 每题使用相同的 SQL/澄清逻辑；新回答放在最上方，SQL 和结果表收在“查看依据”里。
"""
    )
    participant = st.selectbox("参与者编号", PARTICIPANTS, key="participant_select_v3")
    if st.button("开始 / 继续测试", type="primary"):
        st.session_state["participant"] = participant
        st.session_state["started"] = True
        item = next_item(participant)
        if item is None:
            st.session_state["finished"] = True
        else:
            st.session_state["current"] = item
            st.session_state["stage"] = "answer"
            st.session_state["previous_time"] = time.perf_counter()
            st.session_state.pop("last", None)
            st.session_state.pop("last_query", None)
        st.rerun()
    st.stop()

participant = st.session_state["participant"]
with st.sidebar:
    st.metric("参与者", participant)
    if st.button("保存并切换参与者"):
        reset_flow()
        st.rerun()

prior_rows = [r for r in read_records() if r.get("participant_id") == participant]
if any(r.get("mode") == "table" for r in prior_rows) and not any(
    r.get("mode") == "answer" for r in prior_rows
):
    st.info("之前提交的 6 条是旧的结果表评分；接下来 6 题才是新的一句话回答，只需完成这一组。")

if st.session_state.get("finished"):
    rows = [r for r in read_records() if r.get("participant_id") == participant]
    st.success(f"{participant} 已完成这一组 6 题。")
    if rows:
        st.write(f"已记录 {len(rows)} 条。")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("请保留本地记录；管理员会汇总。")
    st.stop()

item = st.session_state.get("current")
if item is None:
    st.session_state["finished"] = True
    st.rerun()

task = item["task"]
task_number = next(i for i, t in enumerate(TASKS, start=1) if t["id"] == task["id"])
st.markdown(f"#### 第 {item['group']} 组 · 第 {task_number} / {len(TASKS)} 题")
st.markdown(f"**任务说明：** {task['text']}")
st.caption("请用你觉得最自然的方式输入问题；不会 SQL 也没关系。")

current_key = f"{participant}_{item['mode']}_{task['id']}"
query_key = "q3_" + current_key

if st.session_state["stage"] == "answer":
    question = st.text_area("请输入你的问题（可以按自己的理解来表达）", key=query_key)
    if st.button("提交问题", type="primary"):
        if not question.strip():
            st.warning("请先输入问题。")
        else:
            elapsed = round(time.perf_counter() - st.session_state["previous_time"], 1)
            started_at = datetime.now().isoformat(timespec="seconds")
            with st.spinner("正在查询，请稍候……"):
                try:
                    response = ask_v2(question)
                    df = None
                    if response["type"] == "sql":
                        df = run_select(response["sql"])
                    answer = None
                    if item["mode"] == "answer" and response["type"] == "sql":
                        answer = generate_answer(question, response["sql"], df)
                except Exception as exc:
                    st.error("这次调用失败；本题暂不记录，请把报错告诉管理员。")
                    st.code(repr(exc))
                else:
                    st.session_state["last"] = {
                        "response": response,
                        "df": df,
                        "answer": answer,
                    }
                    st.session_state["last_query"] = question
                    st.session_state["last_elapsed"] = elapsed
                    st.session_state["last_started_at"] = started_at
                    st.session_state["stage"] = "rate"
                    st.rerun()
else:
    last = st.session_state["last"]
    response = last["response"]
    answer = last.get("answer")
    st.markdown("#### 屏幕上的结果")
    if response["type"] == "clarify":
        st.info("工具选择先澄清，没有直接查询：")
        st.write(response["message"])
    elif response["type"] == "sql":
        if item["mode"] == "answer" and answer is not None:
            st.markdown(f"### {answer['answer']}")
            if not answer["grounded"]:
                st.warning("回答中有未能核对的数字，请查看依据。")
            with st.expander("查看依据：SQL 与查询结果"):
                st.code(response["sql"], language="sql")
                st.dataframe(last["df"], hide_index=True, width="stretch")
        else:
            st.markdown("**模型生成的 SQL**")
            st.code(response["sql"], language="sql")
            st.markdown("**查询结果**")
            st.dataframe(last["df"], hide_index=True, width="stretch")
    else:
        st.error("回复格式无法解析。")
        st.write(response.get("message", ""))

    st.divider()
    st.markdown("#### 请参与者评价这道题")
    clarity = st.radio(
        "这个结果让你一眼就能看懂吗？（1 = 完全需要自己找，5 = 一眼就懂）",
        [1, 2, 3, 4, 5], index=2, horizontal=True, key="clarity_" + current_key,
    )
    answered = st.radio(
        "你觉得这个结果回答了这个任务吗？",
        ["是", "不确定", "否"], index=1, horizontal=True, key="answered_" + current_key,
    )
    needs_table = st.radio(
        "你需要自己再从数字表里找答案吗？",
        ["完全不用", "有一点", "很需要"], index=1, horizontal=True, key="table_" + current_key,
    )
    if st.button("提交本题评价并继续", type="primary"):
        case = CASES[task["case_id"]]
        auto_ok = assess(task, response)
        answer_ok = None
        if answer is not None:
            answer_ok = answer_matches(answer["answer"], case.get("expected") or {})
        usage = response.get("usage") or {}
        ans_usage = (answer or {}).get("usage") or {}
        record = {
            "participant_id": participant,
            "group": item["group"],
            "order_index": (item["group"] - 1) * len(TASKS) + task_number,
            "mode": item["mode"],
            "task_id": task["id"],
            "task_text": task["text"],
            "question_typed": st.session_state["last_query"],
            "started_at": st.session_state["last_started_at"],
            "elapsed_seconds": st.session_state["last_elapsed"],
            "response_type": response["type"],
            "sql": response.get("sql") or "",
            "message": response.get("message") or "",
            "answer": (answer or {}).get("answer", ""),
            "answer_chars": len((answer or {}).get("answer", "")),
            "answer_grounded": (answer or {}).get("grounded", ""),
            "answer_matches_expected": answer_ok,
            "auto_correct": auto_ok,
            "clarity_1_5": clarity,
            "answered_task": answered,
            "needs_table": needs_table,
            "total_tokens": usage.get("total_tokens", ""),
            "answer_total_tokens": ans_usage.get("total_tokens", ""),
            "model": response.get("model", ""),
        }
        append_record(record)
        next_one = next_item(participant)
        if next_one is None:
            st.session_state["finished"] = True
        else:
            st.session_state["current"] = next_one
            st.session_state["stage"] = "answer"
            st.session_state["previous_time"] = time.perf_counter()
            st.session_state.pop("last", None)
            st.session_state.pop("last_query", None)
        st.rerun()
