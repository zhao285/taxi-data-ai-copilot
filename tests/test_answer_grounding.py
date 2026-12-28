from __future__ import annotations

import pandas as pd

from answer_layer import find_ungrounded_numbers, find_ungrounded_numbers_many


def test_numbers_in_result_and_question_are_grounded():
    result = pd.DataFrame([{"hour": 18, "order_count": 447}])
    assert find_ungrounded_numbers("哪个小时订单最多？", result, "18 点最多，共 447 单。") == []


def test_invented_number_is_reported():
    result = pd.DataFrame([{"hour": 18, "order_count": 447}])
    bad = find_ungrounded_numbers("哪个小时订单最多？", result, "18 点最多，共 500 单。")
    assert bad == [500.0]


def test_calculated_difference_is_allowed():
    result = pd.DataFrame([{"a": 61.08, "b": 53.31}])
    assert find_ungrounded_numbers("差多少？", result, "相差 7.77 单。") == []


def test_many_results_allow_numbers_from_any_query():
    frames = [
        pd.DataFrame([{"weather": "雨", "cancel_rate_pct": 8.49}]),
        pd.DataFrame([{"weather": "晴", "cancel_rate_pct": 6.42}]),
    ]
    assert find_ungrounded_numbers_many("雨天和晴天取消率差多少？", frames, "相差 2.07 个百分点。") == []
    assert find_ungrounded_numbers_many("雨天和晴天取消率差多少？", frames, "相差 3.33 个百分点。") == [3.33]


def test_metric_formula_in_retrieval_text_is_not_a_data_claim():
    frames = [pd.DataFrame([{"cancel_rate_pct": 11.11}])]
    answer = "取消率 = AVG(is_cancelled) * 100，最高为 11.11%。"
    assert find_ungrounded_numbers_many("哪个小时取消率最高？", frames, answer) == [100.0]
    extra = ["取消率 = AVG(is_cancelled) * 100；比较时报告百分点差。"]
    assert find_ungrounded_numbers_many("哪个小时取消率最高？", frames, answer, extra_texts=extra) == []
