"""在同一个口语化测试集上评测 v0.2 提示词。

v0.2 可以输出 SQL，也可以在信息不足时说 CLARIFY。
本脚本负责记录结果；歧义题的澄清内容是否合适仍需人工复核。
"""

from __future__ import annotations

import json
from pathlib import Path

from assistant_v2 import ask_v2
from eval_colloquial import check_expected
from generate_sql import run_select


ROOT = Path(__file__).resolve().parent
CASES_FILE = ROOT / "eval_colloquial_cases.json"
RESULT_FILE = ROOT / "docs" / "eval_colloquial_v2.json"


def main() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    records = []

    print("评测模式：v0.2 口语化 + 澄清 Prompt\n")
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
            response = ask_v2(case["question"])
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
                result = run_select(response["sql"])
                record["result"] = result.to_dict(orient="records")
                print("SQL:", response["sql"].replace("\n", " "))
                print("结果:", result.to_dict(orient="records"))
                passed = case["expected_behavior"] == "sql" and check_expected(result, case.get("expected"))
                record["auto_pass"] = passed
                verdict = "通过" if passed else (
                    "未通过：应直接回答却给了 SQL 但答案不符"
                    if case["expected_behavior"] == "sql"
                    else "未通过：应澄清却直接执行了 SQL"
                )
            elif response["type"] == "clarify":
                print("CLARIFY:", response["message"])
                passed = case["expected_behavior"] != "sql"
                record["auto_pass"] = passed
                verdict = "澄清响应（内容待人工复核）" if passed else "未通过：应直接回答却选择澄清"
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
    clarify_success = sum(r["response_type"] == "clarify" for r in clarify_cases)
    over_clarified = sum(r["response_type"] == "clarify" for r in sql_cases)
    wrong_sql_for_clarify = sum(r["response_type"] == "sql" for r in clarify_cases)
    times = [r["seconds"] for r in records if r["seconds"] is not None]
    tokens = [
        r["usage"].get("total_tokens", 0)
        for r in records
        if r.get("usage")
    ]

    summary = {
        "run_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "prompt": "v0.2 colloquial + clarification prompt",
        "total": len(records),
        "sql_expected": len(sql_cases),
        "sql_auto_passed": answerable_passed,
        "clarify_expected": len(clarify_cases),
        "clarify_response_count": clarify_success,
        "over_clarified": over_clarified,
        "wrong_sql_for_clarify": wrong_sql_for_clarify,
        "executed": sum(r["result"] is not None for r in records),
        "avg_seconds": round(sum(times) / len(times), 2) if times else None,
        "total_tokens": sum(tokens) if tokens else None,
        "note": "auto_pass 对歧义题只表示输出了 CLARIFY；内容合适性还需人工逐条复核。",
        "records": records,
    }
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n====================")
    print(f"题目总数：{len(records)}  执行 SQL：{summary['executed']}/{len(records)}")
    print(f"应直接回答：{len(sql_cases)}  自动初筛通过：{answerable_passed}/{len(sql_cases)}")
    print(f"应澄清/不猜测：{len(clarify_cases)}  输出 CLARIFY：{clarify_success}/{len(clarify_cases)}")
    print(f"误澄清：{over_clarified}   歧义题误执行 SQL：{wrong_sql_for_clarify}")
    print(f"平均响应耗时：{summary['avg_seconds']} 秒  总 tokens：{summary['total_tokens']}")
    print("详细结果：", RESULT_FILE)


if __name__ == "__main__":
    main()
