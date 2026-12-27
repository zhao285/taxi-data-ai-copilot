"""Re-test the two questions that Q1 rated 1/5 in the v0.3 user test.

After user feedback:
- "最近订单是不是变少了？" now uses a stated default: latest 7 days vs previous 7 days;
- "帮我提升机场订单收入，该怎么做？" now runs a diagnostic SQL and the answer
  writer gives data-grounded suggestions instead of refusing.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from answer_layer import generate_answer  # noqa: E402
from assistant_v2 import ask_v2  # noqa: E402
from eval_answers import answer_matches  # noqa: E402
from generate_sql import run_select  # noqa: E402


OUT = ROOT / "docs" / "eval_followup_v1.json"
CASES = [
    {
        "id": "F01",
        "question": "最近订单是不是变少了？",
        "expected": {"kind": "all_numbers", "values": [373, 382, 9, 2.36]},
        "note": "默认口径：最近7天（3/25-3/31）373 单 vs 前7天（3/18-3/24）382 单，少9单，约-2.36%。",
    },
    {
        "id": "F02",
        "question": "帮我提升机场订单收入，该怎么做？",
        "expected": None,
        "note": "诊断性 SQL + 2~3 条基于数据的建议；不保证效果，不编造数字。人工复核语义。",
    },
]


def main() -> None:
    records = []
    for case in CASES:
        response = ask_v2(case["question"])
        record = {
            "id": case["id"],
            "question": case["question"],
            "response_type": response["type"],
            "sql": response.get("sql"),
            "message": response.get("message"),
            "result": None,
            "answer": None,
            "grounded": None,
            "ungrounded_numbers": None,
            "answer_matches_expected": None,
            "seconds": response.get("seconds"),
            "usage": response.get("usage"),
            "note": case["note"],
        }
        if response["type"] == "sql":
            result = run_select(response["sql"])
            record["result"] = result.to_dict(orient="records")
            answer = generate_answer(case["question"], response["sql"], result)
            record.update(
                {
                    "answer": answer["answer"],
                    "grounded": answer["grounded"],
                    "ungrounded_numbers": answer["ungrounded_numbers"],
                    "answer_matches_expected": (
                        answer_matches(answer["answer"], case["expected"])
                        if case.get("expected") is not None
                        else None
                    ),
                    "answer_seconds": answer["seconds"],
                    "answer_usage": answer["usage"],
                }
            )
        records.append(record)
        print("\n", case["id"], case["question"])
        print("type:", record["response_type"])
        print("sql:", record["sql"])
        print("result:", record["result"])
        print("answer:", record["answer"])
        print("grounded:", record["grounded"], "bad:", record["ungrounded_numbers"])
        print("matches expected:", record["answer_matches_expected"])

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "note": "用户反馈后的两个问题复测；与之前19题快照分开保存。",
        "records": records,
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n输出：", OUT)


if __name__ == "__main__":
    main()
