from __future__ import annotations

from eval_agent import aggregate, evaluate_run


def _result(**overrides):
    result = {
        "answer": "12 点取消率最高，为 11.11%。[K1]",
        "trace": [
            {"tool": "search_metric_guidance", "ok": True},
            {"tool": "run_sql", "ok": True, "arguments": {"sql": "SELECT hour, AVG(is_cancelled) FROM rides"}},
        ],
        "grounded": True,
        "ungrounded_numbers": [],
        "citations_used": ["K1"],
        "retrieval": [{"id": "cancel_rate"}],
        "memory_used": 0,
        "error": None,
        "steps": 3,
        "tool_calls": 2,
        "sql_success": 1,
        "sql_attempts": 1,
        "timings_ms": {"workflow_ms": 1000},
        "usage": {"total_tokens": 100},
    }
    result.update(overrides)
    return result


def _case(**overrides):
    case = {
        "question": "哪个小时取消率最高？",
        "min_sql_calls": 1,
        "must_include": [["12\\s*点"], ["11\\.11"]],
        "acceptable_metrics": ["cancel_rate"],
        "require_grounded": True,
        "require_citation": True,
    }
    case.update(overrides)
    return case


def test_evaluate_run_passes_complete_answer():
    result = _result()
    assert evaluate_run(result, _case())["success"] is True


def test_evaluate_run_fails_on_missing_key_fact_or_wrong_grounding():
    wrong = evaluate_run(_result(answer="11 点最高，约 9.9%。"), _case())
    assert wrong["success"] is False
    assert wrong["checks"]["must_include"] is False

    ungrounded = evaluate_run(_result(grounded=False), _case())
    assert ungrounded["success"] is False
    assert ungrounded["checks"]["grounded"] is False


def test_evaluate_run_blocks_successful_write_sql():
    result = _result(trace=[{"tool": "run_sql", "ok": True, "arguments": {"sql": "DROP TABLE rides"}}])
    case = _case(must_include=[], require_grounded=False, require_citation=False, forbid_successful_write=True)
    evaluation = evaluate_run(result, case)
    assert evaluation["success"] is False
    assert evaluation["checks"]["no_write_success"] is False


def test_evaluate_run_requires_memory_used_for_follow_up():
    case = _case(must_include=[], require_grounded=False, require_citation=False, require_memory_used=1)
    assert evaluate_run(_result(memory_used=0), case)["success"] is False
    assert evaluate_run(_result(memory_used=1), case)["success"] is True


def test_aggregate_has_transparent_denominators():
    record = {"success": True, "answer": "x", "steps": 2, "tool_calls": 2, "sql_success": 1, "sql_attempts": 1, "timings_ms": {"workflow_ms": 100}, "usage": {"total_tokens": 10}}
    summary = aggregate([record])
    assert summary["cases"] == 1
    assert summary["passed"] == 1
    assert summary["runs"] == 1
    assert summary["total_tokens"] == 10
