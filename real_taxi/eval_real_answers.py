"""Evaluate the v0.3 answer layer on the 15 answerable real-taxi questions.

Reuses the SQL/result records from real_taxi/eval_real_v1.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from answer_layer import generate_answer  # noqa: E402
from eval_answers import answer_matches  # noqa: E402
from real_taxi.assistant import load_schema_description  # noqa: E402


CASES = {c["id"]: c for c in json.loads((ROOT / "eval_cases.json").read_text(encoding="utf-8"))}
SOURCE = ROOT / "eval_real_v1.json"
OUTPUT = ROOT / "eval_real_answers_v1.json"


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    sql_records = [r for r in source["records"] if r["response_type"] == "sql"]
    records = []
    passed = 0
    grounded_count = 0

    for i, record in enumerate(sql_records, start=1):
        case = CASES[record["id"]]
        result = pd.DataFrame(record["result"])
        out = generate_answer(
            record["question"], record["sql"], result, schema_text=load_schema_description()
        )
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
            }
        )
        print(f"[{i}/{len(sql_records)}] {record['id']}｜{record['question']}")
        print("  答案:", out["answer"])
        print("  包含期望答案:", ok, "｜数字有依据:", out["grounded"], "｜字数:", len(out["answer"]))
        print("  raw:", out["ungrounded_numbers"])

    lengths = [r["chars"] for r in records]
    seconds = [r["seconds"] for r in records]
    total_tokens = sum((r["usage"] or {}).get("total_tokens", 0) for r in records)
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "source": "real_taxi/eval_real_v1.json (SQL result reused)",
        "total_answerable": len(records),
        "answer_contains_expected": passed,
        "grounded_answers": grounded_count,
        "avg_chars": round(sum(lengths) / len(lengths), 1),
        "max_chars": max(lengths),
        "avg_answer_seconds": round(sum(seconds) / len(seconds), 2),
        "answer_total_tokens": total_tokens,
        "records": records,
        "note": "真实出租车数据（2015，非网约车），仅用于试点；自动检查后还需人工复核。",
    }
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n====================")
    print(f"可回答题：{len(records)}  答案包含期望值：{passed}/{len(records)}  数字有依据：{grounded_count}/{len(records)}")
    print(f"平均字数：{summary['avg_chars']}  最长：{summary['max_chars']}  平均答案耗时：{summary['avg_answer_seconds']} 秒")
    print("输出：", OUTPUT)


if __name__ == "__main__":
    main()
