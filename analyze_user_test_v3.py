"""Summarize real v0.3 presentation user-test records."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RECORD_FILE = ROOT / "docs" / "user_test_v3_records.csv"
SUMMARY_MD = ROOT / "docs" / "user_test_v3_summary.md"
SUMMARY_JSON = ROOT / "docs" / "user_test_v3_summary.json"


def as_bool(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def summarize(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"records": 0}
    correct = sub["auto_correct"].map(as_bool)
    # Answer-text metrics only apply to answer-mode SQL rows; V5/V6 are
    # intentionally clarify rows and have no generated answer to grade.
    answer_mode = sub[(sub["mode"] == "answer") & (sub["response_type"] == "sql")]
    return {
        "records": int(len(sub)),
        "auto_correct_pct": round(float(correct.mean()) * 100, 1),
        "avg_clarity": round(float(sub["clarity_1_5"].mean()), 2),
        "median_clarity": round(float(sub["clarity_1_5"].median()), 1),
        "answered_yes_pct": round(float((sub["answered_task"] == "是").mean()) * 100, 1),
        "needs_table_very_pct": round(float((sub["needs_table"] == "很需要").mean()) * 100, 1),
        "needs_table_not_needed_pct": round(float((sub["needs_table"] == "完全不用").mean()) * 100, 1),
        "answer_mode_records": int(len(answer_mode)),
        "answer_grounded_pct": round(float(answer_mode["answer_grounded"].map(as_bool).mean()) * 100, 1) if len(answer_mode) else None,
        "answer_matches_expected_pct": round(float(answer_mode["answer_matches_expected"].map(as_bool).mean()) * 100, 1) if len(answer_mode) else None,
        "avg_answer_chars": round(float(answer_mode["answer_chars"].mean()), 1) if len(answer_mode) else None,
        "avg_seconds": round(float(sub["elapsed_seconds"].mean()), 1),
    }


def build_report(df: pd.DataFrame) -> tuple[str, dict]:
    df = df.copy()
    df["auto_correct"] = df["auto_correct"].map(as_bool)
    df["answer_grounded"] = df["answer_grounded"].map(as_bool)
    df["answer_matches_expected"] = df["answer_matches_expected"].map(as_bool)
    for col in ["elapsed_seconds", "clarity_1_5", "answer_chars", "order_index"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    participants = sorted(df["participant_id"].dropna().unique())
    counts = df.groupby("participant_id").size().to_dict()
    answer_task_counts = (
        df[df["mode"] == "answer"].groupby("participant_id")["task_id"].nunique().to_dict()
    )
    complete = [p for p in participants if int(answer_task_counts.get(p, 0)) == 6]
    by_mode = {mode: summarize(df[df["mode"] == mode]) for mode in ["table", "answer"]}

    lines = [
        "# v0.3 用户测试结果：一句话回答 vs 结果表",
        "",
        f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 样本",
        "",
        f"- 记录总数：{len(df)}",
        f"- 参与者：{', '.join(participants)}",
        f"- 完成新回答组 6 题的参与者：{', '.join(complete) if complete else '暂无'}",
        "",
        "| 参与者 | 记录数 | 是否完成新回答组 6 题 |",
        "|---|---:|---|",
    ]
    for p in participants:
        lines.append(f"| {p} | {counts.get(p, 0)} | {'是' if p in complete else '否'} |")
    lines += [
        "",
        "## 两种呈现方式",
        "",
        "| 指标 | 结果表（旧方式） | 一句话回答（v0.3） |",
        "|---|---:|---:|",
        f"| 记录数 | {by_mode['table'].get('records', 0)} | {by_mode['answer'].get('records', 0)} |",
        f"| 自动判定正确率 | {by_mode['table'].get('auto_correct_pct', '—')}% | {by_mode['answer'].get('auto_correct_pct', '—')}% |",
        f"| 一眼看懂（1~5 平均） | {by_mode['table'].get('avg_clarity', '—')} | {by_mode['answer'].get('avg_clarity', '—')} |",
        f"| 一眼看懂（中位数） | {by_mode['table'].get('median_clarity', '—')} | {by_mode['answer'].get('median_clarity', '—')} |",
        f"| 认为回答了任务（是） | {by_mode['table'].get('answered_yes_pct', '—')}% | {by_mode['answer'].get('answered_yes_pct', '—')}% |",
        f"| “很需要自己看表”的比例 | {by_mode['table'].get('needs_table_very_pct', '—')}% | {by_mode['answer'].get('needs_table_very_pct', '—')}% |",
        f"| “完全不用自己看表”的比例 | {by_mode['table'].get('needs_table_not_needed_pct', '—')}% | {by_mode['answer'].get('needs_table_not_needed_pct', '—')}% |",
        f"| 新回答数字有依据（仅新方式） | — | {by_mode['answer'].get('answer_grounded_pct', '—')}% |",
        f"| 新回答包含期望值（仅新方式） | — | {by_mode['answer'].get('answer_matches_expected_pct', '—')}% |",
        f"| 新回答平均字数（仅新方式） | — | {by_mode['answer'].get('avg_answer_chars', '—')} |",
        "",
        "> 这是按用户反馈简化后的单组新回答测试。Q1 早先提交的 6 条 table 记录仅作为历史对照保留；其他参与者只做一组 6 题。",
        "> 正确性对两种方式使用同一个 SQL/澄清结果判定；新方式的 `answer_grounded` 和 `answer_matches_expected` 仅表示答案文本的额外核验。",
        "",
        "## 口径与限制",
        "",
        "- 以上只来自 `docs/user_test_v3_records.csv` 的真实记录；没有记录时不应引用任何数字。",
        "- 新回答组使用 v0.3 呈现方式；Q1 的早先 table 记录使用同一 SQL/澄清逻辑，只有呈现方式不同。",
        "- 样本小结：参与者数量和非随机招募限制了外推；同一任务重复两遍，存在学习和顺序效应。",
        "- 清晰度、是否回答任务、是否还需自己看表，都是参与者当场的主观评分。",
        "",
    ]
    report = "\n".join(lines)
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": len(df),
        "participants": participants,
        "complete_participants": complete,
        "by_mode": by_mode,
    }
    return report, data


def main() -> None:
    if not RECORD_FILE.exists():
        raise SystemExit(f"还没有 v0.3 真实测试记录：{RECORD_FILE}\n请先用 user_test_v3_app.py 收集。")
    df = pd.read_csv(RECORD_FILE, encoding="utf-8-sig")
    if df.empty:
        raise SystemExit("v0.3 测试记录为空。")
    report, data = build_report(df)
    SUMMARY_MD.write_text(report + "\n", encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print("已写入：", SUMMARY_MD, SUMMARY_JSON)


if __name__ == "__main__":
    main()
