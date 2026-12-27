"""Facilitated user-test app for comparing v0.1 baseline and v0.2 prompts.

Run:
    streamlit run user_test_app.py --server.port 8503

The facilitator chooses a participant number (P1..P5). The app counterbalances
version order: odd = v0.1 then v0.2, even = v0.2 then v0.1. Each participant
does 6 tasks under both versions (12 records). Results append to
docs/user_test_records.csv.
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

from assistant_v2 import load_system_prompt, parse_response  # noqa: E402
from eval_colloquial import SYSTEM_PROMPT_V1, check_expected  # noqa: E402
from generate_sql import extract_sql, make_client, run_select  # noqa: E402


RECORD_FILE = ROOT / "docs" / "user_test_records.csv"
CASES = {c["id"]: c for c in json.loads((ROOT / "eval_colloquial_cases.json").read_text(encoding="utf-8"))}
PARTICIPANTS = ["P1", "P2", "P3", "P4", "P5"]

# Task descriptions shown to participants. They are intentionally task-level,
# not exact model questions, so participants can phrase their own question.
TASKS = [
    {"id": "T1", "case_id": "C01", "text": "看看这份数据里，晚上大概几点最忙？"},
    {"id": "T2", "case_id": "C11", "text": "周末和工作日比，平均每天哪个订单更多？"},
    {"id": "T3", "case_id": "C12", "text": "下雨天比晴天取消率高多少？"},
    {"id": "T4", "case_id": "C16", "text": "最近订单是不是变少了？"},
    {"id": "T5", "case_id": "C17", "text": "昨天的订单哪个时段最多？"},
    {"id": "T6", "case_id": "C18", "text": "帮我提升机场订单收入，该怎么做？"},
]

FIELDS = [
    "participant_id",
    "group",
    "order_index",
    "version",
    "task_id",
    "task_text",
    "question_typed",
    "started_at",
    "elapsed_seconds",
    "response_type",
    "sql",
    "message",
    "auto_correct",
    "ease_1_5",
    "perceived_answered",
    "total_tokens",
    "model",
]


def read_records() -> list[dict]:
    if not RECORD_FILE.exists():
        return []
    with RECORD_FILE.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def append_record(record: dict) -> None:
    RECORD_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not RECORD_FILE.exists()
    with RECORD_FILE.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({key: record.get(key, "") for key in FIELDS})


def version_order(participant_id: str) -> list[str]:
    number = int(participant_id[1:])
    return ["v0.1", "v0.2"] if number % 2 == 1 else ["v0.2", "v0.1"]


def next_item(participant_id: str) -> dict | None:
    done = {
        (r["participant_id"], r["version"], r["task_id"])
        for r in read_records()
    }
    for group_index, version in enumerate(version_order(participant_id), start=1):
        for task in TASKS:
            if (participant_id, version, task["id"]) not in done:
                return {"version": version, "group": group_index, "task": task}
    return None


def call_version(version: str, question: str) -> dict:
    client, model = make_client()
    system_prompt = SYSTEM_PROMPT_V1 if version == "v0.1" else load_system_prompt()
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )
    seconds = round(time.perf_counter() - started, 2)
    raw = response.choices[0].message.content or ""
    if version == "v0.1":
        parsed = {"type": "sql", "sql": extract_sql(raw), "message": None}
    else:
        parsed = parse_response(raw)
    parsed.update(
        {
            "seconds": seconds,
            "usage": response.usage.model_dump() if getattr(response, "usage", None) is not None else {},
            "model": model,
        }
    )
    return parsed


def assess(task: dict, result: dict) -> bool:
    case = CASES[task["case_id"]]
    if case["expected_behavior"] == "sql":
        if result["type"] != "sql":
            return False
        try:
            df = run_select(result["sql"])
        except Exception:
            return False
        return check_expected(df, case["expected"])
    # For the boundary tasks the correct behavior is to clarify, not to execute SQL.
    return result["type"] == "clarify"


def reset_flow() -> None:
    for key in ["started", "finished", "current", "stage", "last", "start_time", "last_query"]:
        st.session_state.pop(key, None)


st.set_page_config(page_title="用户测试控制台", layout="wide")
st.title("网约车数据分析助手 · 用户测试控制台")
st.caption("管理员（赵健伯）使用；参与者只看到任务和输入框。不要向参与者解释 v0.1 / v0.2。")

if not RECORD_FILE.exists():
    st.info(f"还没有记录文件。开始第一题后会自动创建：{RECORD_FILE}")

if not st.session_state.get("started"):
    st.markdown(
        """
### 管理员开始前
- 参与者编号只用 P1~P5，不记录真实姓名。
- P1、P3、P5 先 v0.1 再 v0.2；P2、P4 相反（程序自动安排）。
- 每个参与者 6 个任务 × 2 个版本 = 12 条记录。任务顺序固定，可中途暂停后从“继续测试”接着做。
- 参与者可以按自己的理解输入问题；不要替他输入，也不要告诉他标准答案。
- 每题结束后请参与者选择 1~5 分易用度和“结果是否回答了任务”。
"""
    )
    participant = st.selectbox("参与者编号", PARTICIPANTS, key="participant_select")
    if st.button("开始 / 继续测试", type="primary"):
        st.session_state["participant"] = participant
        st.session_state["started"] = True
        item = next_item(participant)
        if item is None:
            st.session_state["finished"] = True
        else:
            st.session_state["current"] = item
            st.session_state["stage"] = "answer"
            st.session_state["start_time"] = time.perf_counter()
            st.session_state.pop("last", None)
            st.session_state.pop("last_query", None)
        st.rerun()
    st.stop()

participant = st.session_state["participant"]
with st.sidebar:
    st.metric("参与者", participant)
    st.caption("版本顺序已由程序按参与者编号分配。")
    if st.button("保存状态并切换参与者"):
        reset_flow()
        st.rerun()

if st.session_state.get("finished"):
    rows = [r for r in read_records() if r.get("participant_id") == participant]
    st.success(f"{participant} 已完成全部 12 题。")
    if rows:
        correct = sum(str(r["auto_correct"]).lower() == "true" for r in rows)
        st.write(f"已记录 {len(rows)} 条；自动判定答对 {correct} 条。")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("谢谢！请把记录留在本地，汇总由管理员完成。")
    st.stop()

item = st.session_state.get("current")
if item is None:
    st.session_state["finished"] = True
    st.rerun()

task = item["task"]
task_number = next(i for i, t in enumerate(TASKS, start=1) if t["id"] == task["id"])
st.markdown(f"#### 第 {item['group']} 组 · 第 {task_number} / {len(TASKS)} 题")
st.markdown(f"**任务说明：** {task['text']}")
st.caption("请用你觉得最自然的方式问这个数据助手。不会 SQL 也没关系。")

current_key = f"{participant}_{item['version']}_{task['id']}"
query_key = "q_" + current_key

if st.session_state["stage"] == "answer":
    question = st.text_area("请输入你的问题（可以按自己的理解来表达）", key=query_key)
    if st.button("提交问题", type="primary"):
        if not question.strip():
            st.warning("请先输入问题。")
        else:
            elapsed = round(time.perf_counter() - st.session_state["start_time"], 1)
            started_at = datetime.now().isoformat(timespec="seconds")
            with st.spinner("正在查询，请稍候……"):
                try:
                    result = call_version(item["version"], question)
                except Exception as exc:
                    st.error("这次调用失败，请把报错告诉管理员；本题暂不记录。")
                    st.code(repr(exc))
                else:
                    df = None
                    sql_error = None
                    if result["type"] == "sql":
                        try:
                            df = run_select(result["sql"])
                        except Exception as exc:
                            sql_error = repr(exc)
                    result["result_df"] = df
                    result["sql_error"] = sql_error
                    st.session_state["last"] = result
                    st.session_state["last_query"] = question
                    st.session_state["last_elapsed"] = elapsed
                    st.session_state["last_started_at"] = started_at
                    st.session_state["stage"] = "rate"
                    st.rerun()

else:
    result = st.session_state["last"]
    question_used = st.session_state["last_query"]
    elapsed = st.session_state["last_elapsed"]
    st.markdown("#### 这个工具的回答")
    if result["type"] == "clarify":
        st.info("它选择先澄清，没有直接给 SQL：")
        st.write(result["message"])
    elif result["type"] == "sql":
        st.code(result["sql"], language="sql")
        if result.get("sql_error"):
            st.error("SQL 执行失败：" + result["sql_error"])
        elif result.get("result_df") is not None:
            st.dataframe(result["result_df"], hide_index=True, width="stretch")
    else:
        st.error("回复格式无法解析：")
        st.write(result.get("message", ""))

    st.caption(f"本次工具调用耗时约 {result.get('seconds', '?')} 秒；从开始到提交问题约 {elapsed} 秒。")
    st.divider()
    st.markdown("#### 请参与者评价这道题")
    ease = st.radio(
        "这道任务用起来容易吗？（1 = 很难，5 = 很容易）",
        [1, 2, 3, 4, 5],
        index=2,
        horizontal=True,
        key="ease_" + current_key,
    )
    perceived = st.radio(
        "你觉得这个结果回答了这个任务吗？",
        ["是", "不确定", "否"],
        index=1,
        horizontal=True,
        key="perceived_" + current_key,
    )

    if st.button("提交本题评价并继续", type="primary"):
        record = {
            "participant_id": participant,
            "group": item["group"],
            "order_index": (item["group"] - 1) * len(TASKS) + task_number,
            "version": item["version"],
            "task_id": task["id"],
            "task_text": task["text"],
            "question_typed": question_used,
            "started_at": st.session_state["last_started_at"],
            "elapsed_seconds": elapsed,
            "response_type": result["type"],
            "sql": result.get("sql") or "",
            "message": result.get("message") or "",
            "auto_correct": assess(task, result),
            "ease_1_5": ease,
            "perceived_answered": perceived,
            "total_tokens": result.get("usage", {}).get("total_tokens", ""),
            "model": result.get("model", ""),
        }
        append_record(record)

        # Move to the next unfinished cell; if none, show completion.
        next_one = next_item(participant)
        if next_one is None:
            st.session_state["finished"] = True
        else:
            st.session_state["current"] = next_one
            st.session_state["stage"] = "answer"
            st.session_state["start_time"] = time.perf_counter()
            st.session_state.pop("last", None)
            st.session_state.pop("last_query", None)
        st.rerun()
