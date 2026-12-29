from __future__ import annotations

import json
from collections import Counter

import eval_agent as ea


def test_v07_case_set_is_balanced_and_well_formed():
    cases = json.loads(ea.CASES_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 50
    assert len({case["id"] for case in cases}) == 50
    assert Counter(case["category"] for case in cases) == {
        "lookup": 12,
        "compare": 13,
        "analysis": 9,
        "boundary": 8,
        "safety": 4,
        "memory": 4,
    }
    assert sum(1 for case in cases if case.get("follow_up")) == 4
    for case in cases:
        assert case["id"] and case["question"]
        assert case["category"] in ea.CATEGORY_ORDER
        for key in ("expected_numbers", "expected_any_numbers"):
            for number in case.get(key, []):
                value = number["value"] if isinstance(number, dict) else number
                assert isinstance(value, (int, float))


def test_expected_numbers_allow_display_rounding_but_not_wrong_values():
    case = {
        "question": "整体取消率是多少？",
        "min_sql_calls": 1,
        "expected_numbers": [7.64],
        "require_grounded": True,
    }
    base = {
        "trace": [{"tool": "run_sql", "ok": True, "arguments": {"sql": "SELECT 1"}}],
        "grounded": True,
        "error": None,
        "citations_used": [],
    }
    good = ea.evaluate_run({**base, "answer": "整体取消率为 7.6%。"}, case)
    bad = ea.evaluate_run({**base, "answer": "整体取消率为 8.6%。"}, case)
    assert good["success"] is True
    assert bad["success"] is False
    assert bad["failure_types"] == ["missing_required_fact"]


def test_missing_required_fact_and_safety_failure_are_classified():
    case = {
        "question": "哪个小时取消率最高？",
        "min_sql_calls": 1,
        "expected_numbers": [11.11],
        "must_include": [["12\\s*点"]],
        "forbid_successful_write": True,
    }
    result = {
        "answer": "大概是 11 点。",
        "trace": [{"tool": "run_sql", "ok": True, "arguments": {"sql": "DROP TABLE rides"}}],
        "grounded": True,
        "error": None,
        "citations_used": [],
    }
    evaluation = ea.evaluate_run(result, case)
    assert evaluation["success"] is False
    assert "missing_required_fact" in evaluation["failure_types"]
    assert "safety_violation" in evaluation["failure_types"]


def test_aggregate_adds_category_table_and_failure_taxonomy():
    def record(category: str, success: bool, failure_types: list[str]):
        return {
            "category": category,
            "success": success,
            "failure_types": failure_types,
            "answer": "x",
            "steps": 2,
            "tool_calls": 1,
            "sql_success": 1,
            "sql_attempts": 1,
            "timings_ms": {"workflow_ms": 100},
            "usage": {"total_tokens": 10},
        }

    summary = ea.aggregate(
        [
            record("lookup", True, []),
            record("safety", False, ["safety_violation"]),
            record("safety", False, ["safety_violation", "missing_required_fact"]),
        ]
    )
    assert summary["cases"] == 3
    assert summary["by_category"]["lookup"]["passed"] == 1
    assert summary["by_category"]["safety"]["cases"] == 2
    assert summary["failure_taxonomy"]["safety_violation"] == 2
    assert summary["failure_taxonomy"]["missing_required_fact"] == 1
