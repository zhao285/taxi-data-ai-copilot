from __future__ import annotations

import pandas as pd

from auto_charts import build_auto_charts, choose_chart


def test_choose_chart_uses_question_to_pick_metric():
    frame = pd.DataFrame(
        {
            "hour": [8, 9, 10, 12],
            "cancel_rate_pct": [5.0, 6.0, 8.0, 11.1],
            "orders": [100, 120, 80, 60],
        }
    )
    chart = choose_chart(frame, "哪个小时的订单取消率最高？")
    assert chart is not None
    assert chart["x"] == "hour"
    assert chart["y"] == "cancel_rate_pct"
    assert chart["kind"] == "bar"

    price_frame = pd.DataFrame(
        {
            "car_type": ["专车", "快车", "特惠车"],
            "completed_orders": [700, 2000, 2100],
            "avg_price": [50, 36, 20],
        }
    )
    price_chart = choose_chart(price_frame, "各车型的平均成交价是多少？")
    assert price_chart is not None
    assert price_chart["y"] == "avg_price"


def test_choose_chart_handles_trend_and_rejects_unplottable():
    trend = pd.DataFrame(
        {
            "date": ["2026-03-25", "2026-03-26", "2026-03-27"],
            "orders": [50, 60, 55],
        }
    )
    chart = choose_chart(trend, "最近 7 天订单量趋势")
    assert chart is not None
    assert chart["kind"] == "line"
    assert chart["x"] == "date"

    assert choose_chart(pd.DataFrame({"orders": [5000]}), "整体订单量") is None
    assert choose_chart(pd.DataFrame({"region": ["机场"], "cancel_rate": [9.0]}), "取消率") is None


def test_build_auto_charts_only_uses_successful_sql_and_dedupes():
    frame = pd.DataFrame({"region": ["机场", "火车站"], "cancel_rate_pct": [9.0, 7.59]})
    calls: list[str] = []

    def runner(sql: str) -> pd.DataFrame:
        calls.append(sql)
        return frame

    trace = [
        {"step": 1, "tool": "search_metric_guidance", "ok": True},
        {"step": 2, "tool": "run_sql", "ok": False, "arguments": {"sql": "SELECT bad"}},
        {"step": 3, "tool": "run_sql", "ok": True, "arguments": {"sql": "SELECT region, cancel_rate_pct FROM rides"}},
        {"step": 4, "tool": "run_sql", "ok": True, "arguments": {"sql": "SELECT region, cancel_rate_pct FROM rides"}},
    ]
    charts = build_auto_charts(trace, "哪个区域的取消率最高？", sql_runner=runner)
    assert len(charts) == 1
    assert charts[0]["title"] == "按区域 · 取消率（%）"
    assert charts[0]["step"] == 3
    assert len(calls) == 2  # only the two successful SQL items are re-run

    assert build_auto_charts(trace, "哪个区域的取消率最高？", max_charts=0, sql_runner=runner) == []
