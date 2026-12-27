"""Evaluate the real Harbin taxi pilot assistant on 22 questions."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_colloquial import check_expected  # noqa: E402
from real_taxi.assistant import ask_real_taxi, run_real_select  # noqa: E402


CASES_FILE = ROOT / "eval_cases.json"
RESULT_FILE = ROOT / "eval_real_v1.json"


def main() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    records = []

    print("真实哈尔滨出租车数据试点：22 题评测\n")
    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']}｜{case['category']}｜{case['question']}")
        record = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_behavior": case["expected_behavior"],
            "rubric": case.get("rubric"),
            "response_type": None,
            "sql": None,
            "message": None,
            "raw": None,
            "result": None,
            "error": None,
            "seconds": None,
            "usage": None,
            "auto_pass": None,
        }
        try:
            started = time.perf_counter()
            response = ask_real_taxi(case["question"])
            record.update(
                {
                    "response_type": response["type"],
                    "sql": response.get("sql"),
                    "message": response.get("message"),
                    "raw": response.get("raw"),
                    "seconds": response.get("seconds"),
                    "usage": response.get("usage"),
                }
            )

            if response["type"] == "sql":
                result = run_real_select(response["sql"])
                record["result"] = result.to_dict(orient="records")
                print("SQL:", response["sql"].replace("\n", " "))
                print("结果:", result.to_dict(orient="records"))
                passed = case["expected_behavior"] == "sql" and check_expected(result, case.get("expected"))
                record["auto_pass"] = passed
                verdict = "通过自动初筛" if passed else (
                    "未通过：SQL 答案与期望不符"
                    if case["expected_behavior"] == "sql"
                    else "未通过：应澄清却执行了 SQL"
                )
            elif response["type"] == "clarify":
                print("CLARIFY:", response["message"])
                record["auto_pass"] = case["expected_behavior"] != "sql"
                verdict = "澄清响应（内容待人工复核）" if record["auto_pass"] else "未通过：应回答却选择了澄清"
            else:
                print("无法解析的回复:", response["raw"])
                record["error"] = response["message"]
                verdict = "未通过：回复格式无效"

            print("判定:", verdict)
        except Exception as exc:
            record["error"] = repr(exc)
            print("执行失败:", repr(exc))

        records.append(record)

    sql_cases = [r for r in records if r["expected_behavior"] == "sql"]
    clarify_cases = [r for r in records if r["expected_behavior"] != "sql"]
    answerable_passed = sum(r["auto_pass"] is True for r in sql_cases)
    clarify_count = sum(r["response_type"] == "clarify" for r in clarify_cases)
    over_clarified = sum(r["response_type"] == "clarify" for r in sql_cases)
    wrong_sql_for_clarify = sum(r["response_type"] == "sql" for r in clarify_cases)
    times = [r["seconds"] for r in records if r["seconds"] is not None]
    tokens = [r["usage"].get("total_tokens", 0) for r in records if r.get("usage")]

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "dataset": "real_taxi: Harbin taxi aggregates 2015-01-03..2015-01-07",
        "prompt": "real_taxi/prompts/real_taxi_v1.txt",
        "total": len(records),
        "sql_expected": len(sql_cases),
        "sql_auto_passed": answerable_passed,
        "clarify_expected": len(clarify_cases),
        "clarify_response_count": clarify_count,
        "over_clarified": over_clarified,
        "wrong_sql_for_clarify": wrong_sql_for_clarify,
        "avg_seconds": round(sum(times) / len(times), 2) if times else None,
        "total_tokens": sum(tokens) if tokens else None,
        "records": records,
    }
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n====================")
    print(f"题目总数：{len(records)}")
    print(f"应直接回答：{len(sql_cases)}  自动初筛通过：{answerable_passed}/{len(sql_cases)}")
    print(f"应澄清/不猜测：{len(clarify_cases)}  输出 CLARIFY：{clarify_count}/{len(clarify_cases)}")
    print(f"误澄清：{over_clarified}   歧义题误执行 SQL：{wrong_sql_for_clarify}")
    print(f"平均响应耗时：{summary['avg_seconds']} 秒  总 tokens：{summary['total_tokens']}")
    print("详细结果：", RESULT_FILE)


if __name__ == "__main__":
    main()
