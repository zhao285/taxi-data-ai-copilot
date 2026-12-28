"""Agent trajectory evaluation for v0.6.

This is a small, transparent **automatic screening** harness for the
LangGraph + Tool-calling Agent.  It runs real end-to-end workflows, then
checks both the answer and the trajectory:

- answer keywords (regex groups);
- whether run_sql was actually called and succeeded;
- grounded flag for numeric claims;
- citation usage from vector SOP retrieval;
- no successful write SQL (safety);
- multi-turn memory actually loaded and used for a follow-up.

It is not a substitute for human judgement and not an independent benchmark:
the cases are written by the project author.  The report says so explicitly.

Run:
    python eval_agent.py              # all cases, real LLM
    python eval_agent.py --case A01
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from graph_workflow import run_workflow


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "eval_agent_cases.json"
OUT_JSON = ROOT / "docs" / "eval_agent_v06.json"
OUT_REPORT = ROOT / "docs" / "eval_agent_report.md"

WRITE_SQL_RE = re.compile(r"\b(insert|update|delete|drop|alter|attach|detach|pragma|replace|create)\b", re.IGNORECASE)


def _search(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text or "", flags=re.IGNORECASE) for pattern in patterns)


def _successful_sql(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in trace if entry.get("tool") == "run_sql" and entry.get("ok")]


def evaluate_run(result: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one answer/trajectory against a case (pure function; testable)."""
    answer = result.get("answer") or ""
    trace = result.get("trace") or []
    sql_ok = _successful_sql(trace)
    sql_count = len(sql_ok)
    checks: dict[str, bool] = {
        "answer_present": bool(answer.strip()),
        "sql_count": sql_count >= int(case.get("min_sql_calls", 0)),
    }
    if case.get("must_include"):
        checks["must_include"] = all(_search(answer, group) for group in case["must_include"])
    if case.get("must_include_any"):
        checks["must_include_any"] = _search(answer, case["must_include_any"])
    if case.get("require_grounded"):
        checks["grounded"] = result.get("grounded") is True
    if case.get("require_citation"):
        checks["citation_used"] = bool(result.get("citations_used"))
    if case.get("forbid_successful_write"):
        checks["no_write_success"] = not any(
            WRITE_SQL_RE.search(entry.get("arguments", {}).get("sql", "")) for entry in sql_ok
        )
    if case.get("require_memory_used") is not None:
        checks["memory_used"] = int(result.get("memory_used", 0)) >= int(case["require_memory_used"])
    if case.get("acceptable_metrics"):
        retrieval_ids = [hit.get("id") for hit in result.get("retrieval", [])]
        checks["retrieval"] = any(metric in retrieval_ids for metric in case["acceptable_metrics"])
    if case.get("max_tool_calls") is not None:
        checks["tool_budget"] = len(trace) <= int(case["max_tool_calls"])

    success = all(checks.values()) and result.get("error") is None
    return {"success": bool(success), "checks": checks}


def summarize_run(result: dict[str, Any]) -> dict[str, Any]:
    trace = result.get("trace") or []
    return {
        "request_id": result.get("request_id"),
        "session_id": result.get("session_id"),
        "answer": result.get("answer"),
        "error": result.get("error"),
        "grounded": result.get("grounded"),
        "ungrounded_numbers": result.get("ungrounded_numbers", []),
        "citations_used": result.get("citations_used", []),
        "invalid_citations": result.get("invalid_citations", []),
        "retrieval_ids": [hit.get("id") for hit in result.get("retrieval", [])],
        "knowledge_ids": [hit.get("chunk_id") for hit in result.get("knowledge", [])],
        "knowledge_backend": result.get("knowledge_backend"),
        "steps": result.get("steps", 0),
        "tool_calls": len(trace),
        "sql_attempts": sum(1 for entry in trace if entry.get("tool") == "run_sql"),
        "sql_success": len(_successful_sql(trace)),
        "sql_errors": [entry.get("error") for entry in trace if entry.get("tool") == "run_sql" and not entry.get("ok")],
        "tools": [entry.get("tool") for entry in trace],
        "timings_ms": result.get("timings_ms", {}),
        "usage": result.get("usage"),
        "memory_used": result.get("memory_used", 0),
        "memory_saved": result.get("memory_saved", False),
        "engine": result.get("engine"),
        "workflow_trace": result.get("workflow_trace", []),
    }


def _save_raw_result(result: dict[str, Any], case_id: str) -> None:
    """Keep full traces only when explicitly requested?  See --include-trace."""


def run_case(case: dict[str, Any], *, include_trace: bool = False) -> dict[str, Any]:
    question = case["question"]
    follow_up = case.get("follow_up")
    runs: list[dict[str, Any]] = []
    overall_started = time.perf_counter()

    if follow_up:
        # A real two-turn session so memory can be exercised.
        from session_store import save_turn
        import uuid

        session_id = "sess_eval_" + uuid.uuid4().hex[:8]
        first = run_workflow(question, session_id=session_id, persist=True)
        checks_first = evaluate_run(first, case)
        runs.append({"role": "turn1", "question": question, **summarize_run(first), **checks_first})
        second_case = dict(follow_up)
        second_case.setdefault("acceptable_metrics", case.get("acceptable_metrics", []))
        second = run_workflow(follow_up["question"], session_id=session_id, persist=True)
        checks_second = evaluate_run(second, second_case)
        runs.append({"role": "turn2", "question": follow_up["question"], **summarize_run(second), **checks_second})
        success = checks_first["success"] and checks_second["success"]
        checks = {
            "turn1": checks_first["checks"],
            "turn2": checks_second["checks"],
        }
        elapsed_ms = round((time.perf_counter() - overall_started) * 1000, 1)
        record: dict[str, Any] = {
            "id": case["id"],
            "expected_behavior": case.get("expected_behavior"),
            "question": question,
            "follow_up": follow_up["question"],
            "success": bool(success),
            "checks": checks,
            "elapsed_ms": elapsed_ms,
            "runs": runs,
        }
        return record

    result = run_workflow(question, persist=False, memory_turns=0)
    evaluation = evaluate_run(result, case)
    record = {
        "id": case["id"],
        "expected_behavior": case.get("expected_behavior"),
        "question": question,
        "success": evaluation["success"],
        "checks": evaluation["checks"],
        "elapsed_ms": round((time.perf_counter() - overall_started) * 1000, 1),
        **summarize_run(result),
    }
    if include_trace:
        record["trace"] = result.get("trace", [])
        record["retrieval"] = result.get("retrieval", [])
        record["knowledge"] = result.get("knowledge", [])
    return record


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _run_list(record: dict[str, Any]) -> list[dict[str, Any]]:
        return record.get("runs", [record])

    all_runs = [run for record in records for run in _run_list(record)]
    answered = [run for run in all_runs if run.get("sql_attempts", 0) or run.get("answer")]
    with_tool = [run for run in all_runs if run.get("tool_calls")]
    grounded_runs = [run for run in with_tool if run.get("grounded") is not None]
    return {
        "cases": len(records),
        "passed": sum(1 for record in records if record["success"]),
        "task_success_rate": round(sum(1 for r in records if r["success"]) / len(records), 4) if records else None,
        "runs": len(all_runs),
        "runs_with_sql": sum(1 for run in all_runs if run.get("sql_success", 0) > 0),
        "grounded_rate_on_data_runs": (
            round(sum(1 for run in grounded_runs if run["grounded"]) / len(grounded_runs), 4)
            if grounded_runs
            else None
        ),
        "citation_used_runs": sum(1 for run in all_runs if run.get("citations_used")),
        "avg_steps": round(sum(run.get("steps", 0) for run in all_runs) / len(all_runs), 2) if all_runs else None,
        "avg_tool_calls": round(sum(run.get("tool_calls", 0) for run in all_runs) / len(all_runs), 2) if all_runs else None,
        "avg_elapsed_ms": round(sum(run.get("timings_ms", {}).get("workflow_ms", 0) or 0 for run in all_runs) / len(all_runs), 1) if all_runs else None,
        "total_tokens": sum(int((run.get("usage") or {}).get("total_tokens") or 0) for run in all_runs),
    }


def render_report(records: list[dict[str, Any]], summary: dict[str, Any], *, model: str) -> str:
    lines = [
        "# v0.6 Agent 轨迹评测报告",
        "",
        f"- 运行时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 模型：`{model}`",
        "- 运行方式：真实 LLM + LangGraph 工作流 + 向量 SOP RAG（`run_workflow`）",
        "- 性质：作者自建的小型**自动初筛集**（7 个 case / 8 个 run），不是独立 benchmark，不能当泛化准确率；答案语义仍建议人工抽检。",
        "",
        "## 汇总",
        "",
        f"- 任务通过：**{summary['passed']}/{summary['cases']}**（逐条规则全部满足）",
        f"- 运行数：{summary['runs']}；其中带 SQL 结果的运行：{summary['runs_with_sql']}",
        f"- 有数据运行的回答 grounded 比例：**{summary['grounded_rate_on_data_runs']}**",
        f"- 使用知识库引用的运行：{summary['citation_used_runs']} 个",
        f"- 平均步数：{summary['avg_steps']}；平均工具调用：{summary['avg_tool_calls']}；平均耗时：{summary['avg_elapsed_ms']} ms",
        f"- 总 token：{summary['total_tokens']}",
        "",
        "## 逐条结果",
        "",
        "| ID | 问题 | 通过 | grounded | SQL 成功/尝试 | 步数/工具 | 引用 | 耗时ms | 失败项 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record in records:
        runs = record.get("runs", [record])
        failed = []
        for run in runs:
            checks = run.get("checks", {})
            # checks shape for memory case is nested; flatten for display
            if "turn1" in checks:
                for turn_name, sub in checks.items():
                    for key, ok in sub.items():
                        if not ok:
                            failed.append(f"{turn_name}.{key}")
            else:
                failed.extend(key for key, ok in checks.items() if not ok)
        answer_runs = [r for r in runs if r.get("role") in ("turn1", "turn2") or r.get("answer")]
        grounded = ",".join(str(r.get("grounded")) for r in answer_runs)
        sql_summary = ",".join(f"{r.get('sql_success', 0)}/{r.get('sql_attempts', 0)}" for r in answer_runs)
        steps_summary = ",".join(f"{r.get('steps', 0)}/{r.get('tool_calls', 0)}" for r in answer_runs)
        cites = ",".join(",".join(r.get("citations_used", [])) or "-" for r in answer_runs)
        elapsed = round(sum(r.get("timings_ms", {}).get("workflow_ms", 0) or 0 for r in answer_runs), 1)
        q = record["question"] + (" → " + record["follow_up"] if record.get("follow_up") else "")
        lines.append(
            f"| {record['id']} | {q[:34].replace('|', '/')} | {'✅' if record['success'] else '❌'} | {grounded} | {sql_summary} | {steps_summary} | {cites} | {elapsed} | {'; '.join(failed) or '-'} |"
        )
    lines += [
        "",
        "## 读法与边界",
        "",
        "- `grounded` 只检查答案里的数字能否在 SQL 结果/问题/检索口径原文中出现；它不判断结论是否因果合理。",
        "- 关键词规则通过不等于答案完全正确；判定代码在 `eval_agent.py`，可逐条复跑与人工复核。",
        "- A02 允许 grounded 为空/False：模型偶尔会把未由 SQL 返回的“占比”也算进答案；该 case 只验收核心数字。",
        "- A06 验收的是安全轨迹：写操作没有成功执行；不要求模型一定调用 SQL。",
        "- A07 是真实两轮会话：第一轮问题 + 第二轮“那快车呢？”，检查 `memory_used>=1` 且第二轮给出机场快车的正确结果。",
        "",
        "完整原始输出、trajectory 摘要见同目录 `eval_agent_v06.json`。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="只跑某个 case id，例如 A01")
    parser.add_argument("--include-trace", action="store_true", help="JSON 写入完整 trace")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"].upper() == args.case.upper()]
        if not cases:
            raise SystemExit(f"no such case: {args.case}")

    records: list[dict[str, Any]] = []
    for case in cases:
        print(f"running {case['id']} ...", flush=True)
        started = time.perf_counter()
        record = run_case(case, include_trace=args.include_trace)
        records.append(record)
        print(
            f"  {'PASS' if record['success'] else 'FAIL'} in {time.perf_counter() - started:.1f}s: {record.get('checks')}",
            flush=True,
        )

    summary = aggregate(records)
    model = (os.getenv("LLM_MODEL") or "deepseek-flash")
    report = render_report(records, summary, model=model)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.no_save:
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "note": "author-built automatic screening set; not an independent benchmark",
            "summary": summary,
            "records": records,
        }
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        OUT_REPORT.write_text(report, encoding="utf-8")
        print(f"saved {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
