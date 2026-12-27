"""Summarize real user-test records collected by user_test_app.py.

Usage:
    python analyze_user_test.py
The script only reports data that actually exists in docs/user_test_records.csv.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RECORD_FILE = ROOT / "docs" / "user_test_records.csv"
SUMMARY_FILE = ROOT / "docs" / "user_test_summary.md"
SUMMARY_JSON = ROOT / "docs" / "user_test_summary.json"

ANSWERABLE_TASKS = {"T1", "T2", "T3"}
BOUNDARY_TASKS = {"T4", "T5", "T6"}


def as_bool(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def summarize(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"records": 0}
    correct = sub["auto_correct"].map(as_bool)
    answerable = sub[sub["task_id"].isin(ANSWERABLE_TASKS)]
    boundary = sub[sub["task_id"].isin(BOUNDARY_TASKS)]
    # elapsed includes wall-clock time; a very large value means the page was
    # left open while the participant was away. Exclude it only from timing.
    timed = sub[sub["elapsed_seconds"] <= 600]
    return {
        "records": int(len(sub)),
        "success": round(float(correct.mean()) * 100, 1),
        "answerable_success": round(float(answerable["auto_correct"].map(as_bool).mean()) * 100, 1) if len(answerable) else None,
        "boundary_success": round(float(boundary["auto_correct"].map(as_bool).mean()) * 100, 1) if len(boundary) else None,
        "boundary_sql_executed": int((boundary["response_type"] == "sql").sum()),
        "timed_records": int(len(timed)),
        "excluded_long_records": int((sub["elapsed_seconds"] > 600).sum()),
        "mean_seconds": round(float(timed["elapsed_seconds"].mean()), 1) if len(timed) else None,
        "median_seconds": round(float(timed["elapsed_seconds"].median()), 1) if len(timed) else None,
        "mean_ease": round(float(sub["ease_1_5"].mean()), 2),
        "perceived_yes_pct": round(float((sub["perceived_answered"] == "是").mean()) * 100, 1),
    }


def build_report(df: pd.DataFrame) -> tuple[str, dict]:
    df = df.copy()
    df["auto_correct"] = df["auto_correct"].map(as_bool)
    for col in ["elapsed_seconds", "ease_1_5", "total_tokens", "order_index"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    participants = sorted(df["participant_id"].dropna().unique())
    participant_counts = df.groupby("participant_id").size().to_dict()
    complete = [p for p in participants if int(participant_counts.get(p, 0)) == 12]
    versions = ["v0.1", "v0.2"]
    summaries = {v: summarize(df[df["version"] == v]) for v in versions}

    lines = [
        "# 用户任务测试结果汇总（真实记录）",
        "",
        f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"记录文件：`docs/user_test_records.csv`（本地匿名编号，不包含真实姓名）",
        "",
        "## 样本",
        "",
        f"- 记录总数：{len(df)}",
        f"- 参与者（匿名编号）：{', '.join(participants)}",
        f"- 完成全部 12 条的参与者：{', '.join(complete) if complete else '暂无'}",
        "",
        "| 参与者 | 记录数 | 是否完成 12 条 |",
        "|---|---:|---|",
    ]
    for p in participants:
        lines.append(f"| {p} | {participant_counts.get(p, 0)} | {'是' if p in complete else '否'} |")
    lines += [
        "",
        "## v0.1 与 v0.2 对比（真实记录）",
        "",
        "| 指标 | v0.1 | v0.2 |",
        "|---|---:|---:|",
        f"| 记录数 | {summaries['v0.1'].get('records', 0)} | {summaries['v0.2'].get('records', 0)} |",
        f"| 自动判定正确率（全部题） | {summaries['v0.1'].get('success', '—')}% | {summaries['v0.2'].get('success', '—')}% |",
        f"| 可回答题正确率（T1~T3） | {summaries['v0.1'].get('answerable_success', '—')}% | {summaries['v0.2'].get('answerable_success', '—')}% |",
        f"| 边界题正确处理率（T4~T6） | {summaries['v0.1'].get('boundary_success', '—')}% | {summaries['v0.2'].get('boundary_success', '—')}% |",
        f"| 边界题实际执行 SQL 的条数 | {summaries['v0.1'].get('boundary_sql_executed', '—')} | {summaries['v0.2'].get('boundary_sql_executed', '—')} |",
        f"| 被剔除的 >600 秒记录数（疑似中途暂停） | {summaries['v0.1'].get('excluded_long_records', '—')} | {summaries['v0.2'].get('excluded_long_records', '—')} |",
        f"| 平均每题用时（秒，去掉 >600 秒停顿，含输入和分析） | {summaries['v0.1'].get('mean_seconds', '—')} | {summaries['v0.2'].get('mean_seconds', '—')} |",
        f"| 每题用时中位数（秒，去掉 >600 秒停顿） | {summaries['v0.1'].get('median_seconds', '—')} | {summaries['v0.2'].get('median_seconds', '—')} |",
        f"| 平均易用度（1~5） | {summaries['v0.1'].get('mean_ease', '—')} | {summaries['v0.2'].get('mean_ease', '—')} |",
        f"| 主观认为“结果回答了任务”的比例 | {summaries['v0.1'].get('perceived_yes_pct', '—')}% | {summaries['v0.2'].get('perceived_yes_pct', '—')}% |",
        "",
        "## 按题分析",
        "",
        "| 题号 | v0.1 正确率 | v0.2 正确率 | 备注 |",
        "|---|---:|---:|---|",
    ]
    notes = {"T1": "晚上几点最忙（可回答）", "T2": "周末 vs 工作日日均（可回答·多步）", "T3": "雨天 vs 晴天取消率差（可回答）", "T4": "最近是否变少（应澄清）", "T5": "昨天哪小时（超出范围）", "T6": "提升机场收入（数据不足）"}
    for task in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        rates = []
        for version in versions:
            part = df[(df["version"] == version) & (df["task_id"] == task)]
            rates.append(f"{part['auto_correct'].mean() * 100:.1f}%" if len(part) else "—")
        lines.append(f"| {task} | {rates[0]} | {rates[1]} | {notes[task]} |")

    lines += [
        "",
        "## 口径与限制",
        "",
        "- 以上数字只来自本次真实用户测试记录；在记录为空时不能写任何结果。",
        "- 正确性来自程序初筛：T1~T3 检查期望值是否出现在查询结果；T4~T6 检查是否输出澄清而非执行 SQL。仍需人工复看 SQL 和澄清内容。",
        "- 用时为从页面展示任务到提交问题的整段时间（含参与者阅读、输入和模型等待），不是纯模型耗时。",
        "- 超过 600 秒的用时视为页面长时间停留后继续，只从平均/中位用时中剔除，不改变该题的正确性记录；在记录数少的测试中这一剔除规则影响很大，原始值仍保留在 CSV 中。",
        "- 样本很小、非随机，只适合描述本次测试；不做统计显著性宣称。",
        "- 主观回答取自参与者当场的“是否回答了任务”和易用度 1~5 分。",
        "",
    ]
    report = "\n".join(lines)
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": len(df),
        "participants": participants,
        "complete_participants": complete,
        "by_version": summaries,
    }
    return report, data


def main() -> None:
    if not RECORD_FILE.exists():
        raise SystemExit(f"还没有真实测试记录：{RECORD_FILE}\n请先用 user_test_app.py 收集数据。")
    df = pd.read_csv(RECORD_FILE, encoding="utf-8-sig")
    if df.empty:
        raise SystemExit("测试记录文件为空。")
    report, data = build_report(df)
    SUMMARY_FILE.write_text(report + "\n", encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print("已写入：", SUMMARY_FILE)
    print("已写入：", SUMMARY_JSON)


if __name__ == "__main__":
    main()
