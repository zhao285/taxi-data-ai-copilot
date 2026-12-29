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


def test_dates_ratios_and_percentage_point_derivations_are_not_false_positives():
    frames = [
        pd.DataFrame(
            [
                {"region": "机场", "orders": 522, "cancelled": 47, "cancel_rate": 9.0},
                {"weather": "雨", "orders": 1048},
                {"weather": "雪", "orders": 217},
            ]
        )
    ]
    answer = (
        "机场取消率为 9.00%，数据覆盖 2026‑01‑01 至 2026‑03‑31（2026 年第一季度）；"
        "雨天 1048 单、雪天 217 单，相差约 4.8 倍；如果按 50% 算，会相差约 41 个百分点。"
    )
    assert find_ungrounded_numbers_many("机场取消率是 50% 吗？", frames, answer) == []
    assert find_ungrounded_numbers_many("机场取消率", frames, "机场取消率其实是 19.35%。") == [19.35]


def test_small_sums_and_rounded_thresholds_are_allowed():
    frames = [
        pd.DataFrame(
            [
                {"car": "特惠车", "orders": 130},
                {"car": "快车", "orders": 125},
                {"car": "专车", "orders": 50},
                {"orders": 210},
                {"orders": 229},
                {"orders": 62},
            ]
        )
    ]
    answer = "三个车型合计 305 单；两组订单量都在 200 单以上；每变动 1 单约对应 1.6 个百分点。"
    assert find_ungrounded_numbers_many("车型订单量和取消率", frames, answer) == []


def test_large_values_may_be_rounded_to_whole_numbers_but_not_fabricated():
    result = pd.DataFrame([{"avg_duration": 55.32, "orders": 522}])
    assert find_ungrounded_numbers("平均时长", result, "平均时长 55 分钟。") == []
    assert find_ungrounded_numbers("订单量", result, "订单量 600 单。") == [600.0]
