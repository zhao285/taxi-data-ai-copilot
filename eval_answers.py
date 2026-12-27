"""Evaluate the v0.3 answer layer on the 15 answerable colloquial cases.

It reuses the SQL/result already produced for v0.2 so we test only the new
"turn a result table into a clear Chinese answer" layer.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from datetime import date
from pathlib import Path

import pandas as pd

from answer_layer import extract_numbers, generate_answer


ROOT = Path(__file__).resolve().parent
CASES = {c["id"]: c for c in json.loads((ROOT / "eval_colloquial_cases.json").read_text(encoding="utf-8"))}
SOURCE = ROOT / "docs" / "eval_colloquial_v2.json"
OUTPUT = ROOT / "docs" / "eval_answers_v1.json"


def answer_matches(answer: str, expected: dict) -> bool:
    text = answer.strip()
    numbers = extract_numbers(text)
    tolerance = expected.get("tolerance", 0.011)
    kind = expected["kind"]

    def has_num(target):
        return any(abs(n - float(target)) <= max(tolerance, 0.06) for n in numbers)

    def has_text(target) -> bool:
        target = str(target)
        variants = [target]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", target):
            day = date.fromisoformat(target)
            variants += [
                f"{day.year}年{day.month}月{day.day}日",
                f"{day.year}年{day.month:02d}月{day.day:02d}日",
            ]
        return any(variant in text for variant in variants)

    if kind == "any_cell":
        target = expected["value"]
        if isinstance(target, (int, float)) and not isinstance(target, bool):
            return has_num(target)
        return has_text(target)
    if kind == "all_numbers":
        return all(has_num(t) for t in expected["values"])
    if kind == "any_acceptable_number":
        return any(has_num(t) for t in expected["values"])
    if kind == "all_strings":
        return all(has_text(t) for t in expected["values"])
    raise ValueError(kind)


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    sql_records = [r for r in source["records"] if r["response_type"] == "sql"]

    records = []
    passed = 0
    grounded_count = 0
    for i, record in enumerate(sql_records, start=1):
        case = CASES[record["id"]]
        result = pd.DataFrame(record["result"])
        out = generate_answer(record["question"], record["sql"], result)
        ok = answer_matches(out["answer"], case["expected"])
        passed += int(ok)
        grounded_count += int(out["grounded"])
        records.append(
            {
                "id": record["id"],
                "question": record["question"],
                "sql": record["sql"],
                "result": record["result"],
                "expected": case["expected"],
                "answer": out["answer"],
                "chars": len(out["answer"]),
                "grounded": out["grounded"],
                "ungrounded_numbers": out["ungrounded_numbers"],
                "answer_matches_expected": ok,
                "seconds": out["seconds"],
                "usage": out["usage"],
                "raw": out["raw"],
                "error": None,
            }
        )
        print(f"[{i}/{len(sql_records)}] {record['id']}｜{record['question']}")
        print("  答案:", out["answer"])
        print("  包含期望答案:", ok, "｜数字有依据:", out["grounded"], "｜字数:", len(out["answer"]))

    lengths = [r["chars"] for r in records]
    seconds = [r["seconds"] for r in records]
    total_tokens = sum((r["usage"] or {}).get("total_tokens", 0) for r in records)
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "source": "docs/eval_colloquial_v2.json (SQL result reused)",
        "total_answerable": len(records),
        "answer_contains_expected": passed,
        "grounded_answers": grounded_count,
        "avg_chars": round(sum(lengths) / len(lengths), 1),
        "max_chars": max(lengths),
        "avg_answer_seconds": round(sum(seconds) / len(seconds), 2),
        "answer_total_tokens": total_tokens,
        "records": records,
        "note": "自动检查答案是否包含期望值和数字是否来自结果表；仍需人工复核自然度与是否直接。",
    }
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n====================")
    print(f"可回答题：{len(records)}  答案包含期望值：{passed}/{len(records)}  数字有依据：{grounded_count}/{len(records)}")
    print(f"平均字数：{summary['avg_chars']}  最长：{summary['max_chars']}  平均答案耗时：{summary['avg_answer_seconds']} 秒")
    print("输出：", OUTPUT)


if __name__ == "__main__":
    main()
