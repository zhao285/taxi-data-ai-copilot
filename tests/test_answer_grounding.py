from __future__ import annotations

import pandas as pd

from answer_layer import find_ungrounded_numbers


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
