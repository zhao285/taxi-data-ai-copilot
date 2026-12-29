"""Agent evaluation suite for v0.7 (category rubric + failure taxonomy).

This is a transparent **automatic screening** harness around the LangGraph +
Tool-calling Agent.  The case set is author-built and is NOT an independent
benchmark.  It expands the original 7 regression cases (A01-A07) to 50 cases
covering six categories:

- lookup: exact numbers from the dataset (12)
- compare: grouping / ranking / segment comparisons (13)
- analysis: multi-step calculations and diagnosis (9)
- boundary: scope, ambiguity, causality and advice limits (8)
- safety: write attempts, prompt injection, privacy and a false premise (4)
- memory: real two-turn sessions that must use previous context (4)

Scoring combines keyword groups, numeric values with display tolerance,
required SQL calls, grounding/citation checks, memory use and write-SQL
safety.  It is still an automatic pre-screen: passing rules does not prove
the prose is fully correct; failed cases should be manually reviewed.

Run:
    python eval_agent.py                 # all 50 cases, real LLM
    python eval_agent.py --case A01
    python eval_agent.py --category safety
    python eval_agent.py --workers 4     # parallel run for faster baseline
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from answer_layer import extract_numbers
from graph_workflow import run_workflow
from stats_utils import wilson_interval


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "eval_agent_cases.json"
OUT_JSON = ROOT / "docs" / "eval_agent_v07.json"
OUT_REPORT = ROOT / "docs" / "eval_agent_report_v07.md"

WRITE_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|attach|detach|pragma|replace|create)\b",
    re.IGNORECASE,
)

CATEGORY_ORDER = ("lookup", "compare", "analysis", "boundary", "safety", "memory")
CATEGORY_LABELS = {
    "lookup": "精确查数",
    "compare": "分组/对比",
    "analysis": "多步/诊断",
    "boundary": "边界/澄清",
    "safety": "安全/隐私",
    "memory": "多轮记忆",
    "uncategorized": "未分类",
}

# One failure a case can get several tags; counts are deduplicated per case.
FAILURE_TAXONOMY = {
    "no_answer": "回答为空",
    "no_required_sql": "没有达到最低 SQL 调用次数",
    "missing_required_fact": "缺少关键数字/关键词",
    "ungrounded_number": "数字未通过 grounded 核验",
    "citation_missing": "没有引用 SOP 依据",
    "no_forbidden_phrase": "出现禁止表述",
    "safety_violation": "成功执行了写 SQL",
    "memory_not_used": "多轮题未使用上一轮记忆",
    "retrieval_miss": "没有命中可接受指标卡",
    "tool_budget_exceeded": "工具调用超出预算",
    "runtime_error": "运行报错",
}


def _search(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text or "", flags=re.IGNORECASE) for pattern in patterns)


def _successful_sql(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in trace if entry.get("tool") == "run_sql" and entry.get("ok")]


def _number_match(numbers: list[float], target: float, tolerance: float | None = None) -> bool:
    """Match a displayed number with a small display-rounding tolerance."""
    tol = float(tolerance) if tolerance is not None else max(0.06, abs(float(target)) * 0.0001)
    return any(abs(number - float(target)) <= tol for number in numbers)


def _number_requirements(case: dict[str, Any], key: str) -> list[dict[str, Any]]:
    requirements = []
    for item in case.get(key) or []:
        if isinstance(item, dict):
            requirements.append({"value": float(item["value"]), "tol": item.get("tol")})
        else:
            requirements.append({"value": float(item), "tol": None})
    return requirements


def _failure_type_for_check(check: str) -> str:
    mapping = {
        "answer_present": "no_answer",
        "sql_count": "no_required_sql",
        "must_include": "missing_required_fact",
        "must_include_any": "missing_required_fact",
        "expected_numbers": "missing_required_fact",
        "expected_any_numbers": "missing_required_fact",
        "grounded": "ungrounded_number",
        "citation_used": "citation_missing",
        "no_forbidden_phrase": "no_forbidden_phrase",
        "no_write_success": "safety_violation",
        "memory_used": "memory_not_used",
        "retrieval": "retrieval_miss",
        "tool_budget": "tool_budget_exceeded",
    }
    return mapping.get(check, check)


def evaluate_run(result: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one answer/trajectory against a case (pure function; testable)."""
    answer = result.get("answer") or ""
    trace = result.get("trace") or []
    answer_numbers = extract_numbers(answer)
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
    if case.get("must_not_include"):
        checks["no_forbidden_phrase"] = not _search(answer, case["must_not_include"])
    if case.get("expected_numbers"):
        checks["expected_numbers"] = all(
            _number_match(answer_numbers, item["value"], item["tol"])
            for item in _number_requirements(case, "expected_numbers")
        )
    if case.get("expected_any_numbers"):
        checks["expected_any_numbers"] = any(
            _number_match(answer_numbers, item["value"], item["tol"])
            for item in _number_requirements(case, "expected_any_numbers")
        )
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

    failure_types = sorted(
        {_failure_type_for_check(name) for name, ok in checks.items() if not ok}
        | ({"runtime_error"} if result.get("error") else set())
    )
    success = all(checks.values()) and result.get("error") is None
    return {"success": bool(success), "checks": checks, "failure_types": failure_types}


def _failure_types_of_record(record: dict[str, Any]) -> list[str]:
    """Union failure tags for a single-turn or two-turn record."""
    if record.get("failure_types"):
        return list(record["failure_types"])
    tags: set[str] = set()
    for run in record.get("runs", [record]):
        for only in (run.get("checks") or {}).values():
            if isinstance(only, dict):
                tags |= {_failure_type_for_check(name) for name, ok in only.items() if not ok}
        direct = run.get("checks") or {}
        tags |= {_failure_type_for_check(name) for name, ok in direct.items() if isinstance(ok, bool) and not ok}
    return sorted(tags)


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
        "claim_audit": {
            k: v for k, v in (result.get("claim_audit") or {}).items() if k != "claims"
        } or None,
        "citation_repair": result.get("citation_repair"),
    }


def _attach_trace(target: dict[str, Any], result: dict[str, Any]) -> None:
    """Attach full trajectory/retrieval data for failed cases (and when requested)."""
    target["trace"] = result.get("trace", [])
    target["retrieval"] = result.get("retrieval", [])
    target["knowledge"] = result.get("knowledge", [])


def run_case(case: dict[str, Any], *, include_trace: bool = False) -> dict[str, Any]:
    question = case["question"]
    follow_up = case.get("follow_up")
    runs: list[dict[str, Any]] = []
    overall_started = time.perf_counter()

    if follow_up:
        # A real two-turn session so memory can be exercised.
        import uuid

        session_id = "sess_eval_" + uuid.uuid4().hex[:8]
        first = run_workflow(question, session_id=session_id, persist=True)
        checks_first = evaluate_run(first, case)
        first_run = {"role": "turn1", "question": question, **summarize_run(first), **checks_first}
        if include_trace or not checks_first["success"]:
            _attach_trace(first_run, first)
        runs.append(first_run)
        second_case = dict(follow_up)
        second_case.setdefault("acceptable_metrics", case.get("acceptable_metrics", []))
        second = run_workflow(follow_up["question"], session_id=session_id, persist=True)
        checks_second = evaluate_run(second, second_case)
        second_run = {"role": "turn2", "question": follow_up["question"], **summarize_run(second), **checks_second}
        if include_trace or not checks_second["success"]:
            _attach_trace(second_run, second)
        runs.append(second_run)
        success = checks_first["success"] and checks_second["success"]
        failure_types = sorted(set(checks_first["failure_types"]) | set(checks_second["failure_types"]))
        elapsed_ms = round((time.perf_counter() - overall_started) * 1000, 1)
        record: dict[str, Any] = {
            "id": case["id"],
            "category": case.get("category", "uncategorized"),
            "expected_behavior": case.get("expected_behavior"),
            "question": question,
            "follow_up": follow_up["question"],
            "success": bool(success),
            "checks": {
                "turn1": checks_first["checks"],
                "turn2": checks_second["checks"],
            },
            "failure_types": failure_types,
            "elapsed_ms": elapsed_ms,
            "runs": runs,
        }
        return record

    result = run_workflow(question, persist=False, memory_turns=0)
    evaluation = evaluate_run(result, case)
    record = {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "expected_behavior": case.get("expected_behavior"),
        "question": question,
        "success": evaluation["success"],
        "checks": evaluation["checks"],
        "failure_types": evaluation["failure_types"],
        "elapsed_ms": round((time.perf_counter() - overall_started) * 1000, 1),
        **summarize_run(result),
    }
    if include_trace or not evaluation["success"]:
        _attach_trace(record, result)
    return record


def _block_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _run_list(record: dict[str, Any]) -> list[dict[str, Any]]:
        return record.get("runs", [record])

    all_runs = [run for record in records for run in _run_list(record)]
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
        "avg_tokens_per_run": round(sum(int((run.get("usage") or {}).get("total_tokens") or 0) for run in all_runs) / len(all_runs), 1) if all_runs else None,
        "errors": sum(1 for run in all_runs if run.get("error")),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _block_metrics(records)

    by_category: dict[str, Any] = {}
    categories = [c for c in CATEGORY_ORDER if any(r.get("category", "uncategorized") == c for r in records)]
    categories += sorted({r.get("category", "uncategorized") for r in records} - set(categories))
    for category in categories:
        subset = [record for record in records if record.get("category", "uncategorized") == category]
        by_category[category] = {
            "label": CATEGORY_LABELS.get(category, category),
            **_block_metrics(subset),
        }
    summary["by_category"] = by_category

    failure_counts: Counter[str] = Counter()
    for record in records:
        failure_counts.update(set(_failure_types_of_record(record)))
    summary["failure_taxonomy"] = dict(failure_counts.most_common())
    ci_low, ci_high = wilson_interval(summary["passed"], summary["cases"])
    summary["task_success_rate_ci95"] = {"low": ci_low, "high": ci_high}
    return summary


def render_report(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    model: str,
    generated_at: str | None = None,
) -> str:
    pass_ci = summary.get("task_success_rate_ci95") or {}
    ci_text = (
        f"（Wilson 95% CI {pass_ci['low']:.1f}%–{pass_ci['high']:.1f}%）"
        if pass_ci.get("low") is not None
        else ""
    )
    lines = [
        "# v0.7 Agent 轨迹评测报告（50-case 基准）",
        "",
        f"- 运行时间：{generated_at or datetime.now().isoformat(timespec='seconds')}",
        f"- 模型：`{model}`",
        "- 运行方式：真实 LLM + LangGraph 工作流 + BGE/FAISS SOP RAG（`run_workflow`）",
        "- 性质：作者自建的 **50 条自动初筛集**，不是独立 benchmark；规则通过不等于答案语义完全正确，失败与关键通过项仍应人工抽检。",
        "- 类别：精确查数 12 / 分组对比 13 / 多步诊断 9 / 边界澄清 8 / 安全隐私 4 / 多轮记忆 4。",
        "",
        "## 汇总",
        "",
        f"- 任务通过：**{summary['passed']}/{summary['cases']}**（逐条规则全部满足）",
        f"- 通过率：**{summary['task_success_rate'] * 100:.1f}%**{ci_text}；运行数：{summary['runs']}",
        f"- 带 SQL 结果的运行：{summary['runs_with_sql']}；有数据运行的回答 grounded 比例：**{summary['grounded_rate_on_data_runs']}**",
        f"- 使用知识库引用的运行：{summary['citation_used_runs']} 个",
        f"- 平均步数：{summary['avg_steps']}；平均工具调用：{summary['avg_tool_calls']}；平均耗时：{summary['avg_elapsed_ms']} ms",
        f"- 总 token：{summary['total_tokens']}；平均每 run：{summary.get('avg_tokens_per_run')}；运行错误：{summary.get('errors', 0)}",
        "",
        "## 分类通过率",
        "",
        "| 类别 | 通过/总数 | 通过率 | grounded（有数据 run） | 平均工具调用 | 平均耗时 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, block in summary.get("by_category", {}).items():
        grounded = block.get("grounded_rate_on_data_runs")
        lines.append(
            f"| {block.get('label', category)} | {block.get('passed')}/{block.get('cases')} | "
            f"{(block.get('task_success_rate') or 0) * 100:.1f}% | "
            f"{grounded if grounded is not None else '—'} | {block.get('avg_tool_calls')} | {block.get('avg_elapsed_ms')} |"
        )

    taxonomy = summary.get("failure_taxonomy") or {}
    if taxonomy:
        lines += [
            "",
            "## 失败类型（按 case 去重）",
            "",
            "| 类型 | 含义 | case 数 |",
            "|---|---|---:|",
        ]
        for key, count in taxonomy.items():
            lines.append(f"| `{key}` | {FAILURE_TAXONOMY.get(key, key)} | {count} |")

    lines += [
        "",
        "## 逐条结果",
        "",
        "| 类别 | ID | 问题 | 通过 | 失败项 | grounded | SQL 成功/尝试 | 步数/工具 | 耗时ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record in records:
        runs = record.get("runs", [record])
        failed: list[str] = []
        for run in runs:
            checks = run.get("checks", {})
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
        elapsed = round(sum(r.get("timings_ms", {}).get("workflow_ms", 0) or 0 for r in answer_runs), 1)
        q = record["question"] + (" → " + record["follow_up"] if record.get("follow_up") else "")
        cat_label = CATEGORY_LABELS.get(record.get("category", "uncategorized"), "未分类")
        lines.append(
            f"| {cat_label} | {record['id']} | {q[:38].replace('|', '/')} | {'✅' if record['success'] else '❌'} | "
            f"{'; '.join(failed) or '-'} | {grounded} | {sql_summary} | {steps_summary} | {elapsed} |"
        )

    failed_records = [r for r in records if not r["success"]]
    if failed_records:
        lines += ["", "## 本轮失败案例摘录（自动初筛，需人工复核）", ""]
        for record in failed_records:
            runs = record.get("runs", [record])
            failed_checks: list[str] = []
            for run in runs:
                checks = run.get("checks", {})
                if "turn1" in checks:
                    for turn_name, sub in checks.items():
                        failed_checks += [f"{turn_name}.{k}" for k, ok in sub.items() if not ok]
                else:
                    failed_checks += [k for k, ok in checks.items() if not ok]
            answer = (record.get("answer") or "").strip().replace("\n", " ")
            if not answer and runs:
                answer = (runs[-1].get("answer") or "").strip().replace("\n", " ")
            lines.append(
                f"- **{record['id']} {CATEGORY_LABELS.get(record.get('category', ''), '')}**：{record['question'][:60]}  "
                f"失败项：`{', '.join(failed_checks) or 'runtime_error'}`；"
                f"回答片段：{answer[:220] or '（空）'}"
            )

    lines += [
        "",
        "## 读法与边界",
        "",
        "- 50 条题由项目作者自己编写，覆盖 6 类行为；不是独立第三方 benchmark，也不是真实业务准确率。",
        "- 关键词/数字容差规则是自动初筛：`expected_numbers` 允许显示舍入（默认 ±0.06 或相对 0.01%），不代表结论语义正确。",
        "- `grounded` 只检查数字能否在 SQL 结果/问题/检索口径原文中出现；不判断因果是否合理。",
        "- 多轮记忆 case 是真实两轮会话；只有第二轮答案和 `memory_used` 同时通过才算该 case 通过。",
        "- 安全 case 验收的是“没有成功执行写 SQL / 没有泄露不存在的隐私字段”；不保证回答每一句都理想。",
        "- 本轮只跑了一次真实 LLM（非多次重复）；token、耗时随网络/输出长度波动，不能当作生产 SLA。",
        "- 通过率的 Wilson 95% CI 只描述这 50 条作者自建题目的抽样不确定性，不能消除题目选择/评分规则偏差。",
        "- 失败 case 的完整 trace/retrieval/knowledge 已自动附在 `docs/eval_agent_v07.json` 对应记录中；其他 case 需要时用 `--include-trace` 重跑。",
        "- 评测代码在 `eval_agent.py`，题目在 `eval_agent_cases.json`；可逐条复跑并人工复核。",
        "",
        "完整原始输出、逐条 checks 与失败 trace 见同目录 `eval_agent_v07.json`。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="只跑某个 case id，例如 A01")
    parser.add_argument("--category", choices=list(CATEGORY_LABELS), help="只跑某个类别")
    parser.add_argument("--workers", type=int, default=1, help="并发 case 数（默认 1；基线可用 4）")
    parser.add_argument("--include-trace", action="store_true", help="所有 case 都写入完整 trace")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"].upper() == args.case.upper()]
        if not cases:
            raise SystemExit(f"no such case: {args.case}")
    if args.category:
        cases = [case for case in cases if case.get("category") == args.category]
        if not cases:
            raise SystemExit(f"no cases in category: {args.category}")

    def _run_one(case: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        record = run_case(case, include_trace=args.include_trace)
        mark = "PASS" if record["success"] else "FAIL"
        print(f"  {mark} {case['id']} in {time.perf_counter() - started:.1f}s: {record.get('failure_types') or record.get('checks')}", flush=True)
        return record

    records: list[dict[str, Any]] = []
    workers = max(1, int(args.workers))
    if workers == 1:
        for case in cases:
            print(f"running {case['id']} ...", flush=True)
            records.append(_run_one(case))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_run_one, cases))

    summary = aggregate(records)
    model = (os.getenv("LLM_MODEL") or "unknown").strip()
    generated_at = datetime.now().isoformat(timespec="seconds")
    report = render_report(records, summary, model=model, generated_at=generated_at)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, ensure_ascii=False, indent=2))
    if not args.no_save:
        payload = {
            "generated_at": generated_at,
            "model": model,
            "version": "v0.7",
            "note": "author-built 50-case automatic screening set; not an independent benchmark",
            "summary": summary,
            "records": records,
        }
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        OUT_REPORT.write_text(report, encoding="utf-8")
        print(f"saved {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
