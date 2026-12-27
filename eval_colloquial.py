"""Evaluate the v0.1 baseline on colloquial / multi-step / ambiguous questions.

This measures the *existing* v0.1 prompt. The improved v0.2 prompt will be
evaluated on the exact same cases later.

Usage:
    python eval_colloquial.py
    python eval_colloquial.py --only C01,C16
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from generate_sql import SCHEMA, extract_sql, make_client, run_select


ROOT = Path(__file__).resolve().parent
CASES_FILE = ROOT / "eval_colloquial_cases.json"
RESULT_FILE = ROOT / "docs" / "eval_colloquial_baseline.json"

SYSTEM_PROMPT_V1 = (
    "你是一个严谨的 SQLite 数据分析助手。请只输出一条 SQLite SELECT 语句，"
    "不要解释，不要 markdown 代码块。只使用下面给出的字段，不要编造表或字段。\n"
    + SCHEMA
)


def as_number(value):
    """Return a float for numeric cells (including numpy ints), else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def check_expected(result, expected) -> bool:
    if result.empty or expected is None:
        return False

    values = list(result.to_numpy().ravel())
    kind = expected["kind"]
    tolerance = expected.get("tolerance", 0.011)

    def has_number(target: float) -> bool:
        for value in values:
            number = as_number(value)
            if number is not None and abs(number - float(target)) <= tolerance:
                return True
        return False

    def has_text(target: str) -> bool:
        return any(str(value).strip() == str(target) for value in values)

    if kind == "any_cell":
        target = expected["value"]
        numeric_target = as_number(target)
        return has_number(numeric_target) if numeric_target is not None else has_text(target)
    if kind == "all_numbers":
        return all(has_number(target) for target in expected["values"])
    if kind == "any_acceptable_number":
        return any(has_number(target) for target in expected["values"])
    if kind == "all_strings":
        return all(has_text(target) for target in expected["values"])
    raise ValueError(f"unknown expected kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="逗号分隔的题目 ID，例如 C01,C16")
    parser.add_argument("--output", default=str(RESULT_FILE))
    args = parser.parse_args()

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]

    client, model = make_client()
    records = []

    print(f"评测模式：v0.1 基线 Prompt（原样）  模型：{model}\n")

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']}｜{case['category']}｜{case['question']}")
        record = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_behavior": case["expected_behavior"],
            "rubric": case.get("rubric"),
            "raw": None,
            "sql": None,
            "result": None,
            "error": None,
            "seconds": None,
            "usage": None,
            "auto_pass": None,
        }
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_V1},
                    {"role": "user", "content": case["question"]},
                ],
            )
            elapsed = time.perf_counter() - started
            raw = response.choices[0].message.content or ""
            record["raw"] = raw
            record["seconds"] = round(elapsed, 2)
            if getattr(response, "usage", None) is not None:
                record["usage"] = response.usage.model_dump()
            sql = extract_sql(raw)
            record["sql"] = sql
            result = run_select(sql)
            record["result"] = result.to_dict(orient="records")

            if case["expected_behavior"] == "sql":
                passed = check_expected(result, case.get("expected"))
                record["auto_pass"] = passed
                verdict = "通过自动初筛" if passed else "未通过自动初筛"
            else:
                # Baseline v0.1 always generates SQL; it was not designed to clarify.
                record["auto_pass"] = False
                verdict = f"基线未处理澄清（预期：{case['expected_behavior']}）"

            print("SQL:", sql.replace("\n", " "))
            print("结果:", result.to_dict(orient="records"))
            print("判定:", verdict)
        except Exception as exc:
            record["seconds"] = round(time.perf_counter() - started, 2)
            record["error"] = repr(exc)
            print("执行失败:", repr(exc))
        records.append(record)
        time.sleep(0.5)

    sql_cases = [r for r in records if r["expected_behavior"] == "sql"]
    clarify_cases = [r for r in records if r["expected_behavior"] != "sql"]
    auto_passed = sum(bool(r["auto_pass"]) for r in sql_cases)
    executed = sum(r["sql"] is not None for r in records)
    times = [r["seconds"] for r in records if r["seconds"] is not None]

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "prompt": "v0.1 baseline (system prompt from generate_sql.py)",
        "total": len(records),
        "sql_expected": len(sql_cases),
        "sql_auto_passed": auto_passed,
        "clarify_expected": len(clarify_cases),
        "clarify_handled": 0,
        "executed": executed,
        "avg_seconds": round(sum(times) / len(times), 2) if times else None,
        "records": records,
        "note": "自动初筛只判断期望值是否出现在返回表中；多步分析与歧义题仍需人工复核。基线 v0.1 不会输出澄清问题。",
    }
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n====================")
    print(f"题目总数：{len(records)}  可执行：{executed}/{len(records)}")
    print(f"应直接回答的题：{len(sql_cases)}  自动初筛通过：{auto_passed}/{len(sql_cases)}")
    print(f"应澄清/不应猜的题：{len(clarify_cases)}  基线正确处理：0/{len(clarify_cases)}（v0.1 无澄清分支）")
    print(f"平均响应耗时：{summary['avg_seconds']} 秒")
    print("详细结果：", args.output)


if __name__ == "__main__":
    main()
