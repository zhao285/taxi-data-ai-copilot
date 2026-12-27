"""Run a small Text-to-SQL evaluation set against the configured LLM.

This is a rough automatic smoke check:
- it checks whether the expected value appears anywhere in the returned table;
- a pass still needs a quick manual look at the SQL for semantic correctness.

Usage: python eval_sql.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from generate_sql import SCHEMA, extract_sql, make_client, run_select


ROOT = Path(__file__).resolve().parent
CASES_FILE = ROOT / "eval_cases.json"
RESULT_FILE = ROOT / "docs" / "eval_results_latest.json"


def matches(result, expected) -> bool:
    if result.empty:
        return False
    for value in result.to_numpy().ravel():
        if isinstance(expected, (int, float)) and not isinstance(value, bool):
            try:
                if abs(float(value) - float(expected)) <= 0.011:
                    return True
            except (TypeError, ValueError):
                pass
        if str(value).strip() == str(expected):
            return True
    return False


def main() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    client, model = make_client()

    system_prompt = (
        "你是一个严谨的 SQLite 数据分析助手。请只输出一条 SQLite SELECT 语句，"
        "不要解释，不要 markdown 代码块。只使用下面给出的字段，不要编造表或字段。\n"
        + SCHEMA
    )

    records = []
    passed = 0
    executed = 0

    for i, case in enumerate(cases, start=1):
        question = case["question"]
        expected = case["expected"]
        print(f"\n[{i}/{len(cases)}] {case['id']} {question}")

        record = {
            "id": case["id"],
            "question": question,
            "expected": expected,
            "raw": None,
            "sql": None,
            "result": None,
            "passed": False,
            "error": None,
        }

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
            )
            raw = response.choices[0].message.content or ""
            record["raw"] = raw
            sql = extract_sql(raw)
            record["sql"] = sql
            result = run_select(sql)
            record["result"] = result.to_dict(orient="records")
            executed += 1

            is_match = matches(result, expected)
            record["passed"] = is_match
            passed += int(is_match)
            print("SQL:", sql.replace("\n", " "))
            print(result.to_string(index=False))
            print("结果：", "通过自动初筛" if is_match else f"未通过；期望值包含：{expected}")
        except Exception as exc:
            record["error"] = repr(exc)
            print("失败：", repr(exc))

        records.append(record)
        time.sleep(0.5)

    summary = {
        "model": model,
        "total": len(cases),
        "executed": executed,
        "auto_passed": passed,
        "note": "自动检查只判断期望值是否出现在返回表中；仍需人工检查 SQL 是否语义正确。",
        "records": records,
    }
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n====================")
    print(f"总计：{len(cases)}  可执行：{executed}  自动初筛通过：{passed}")
    print(f"详细结果已保存：{RESULT_FILE}")


if __name__ == "__main__":
    main()
