from __future__ import annotations

import pytest

import analytics as an
from stats_utils import wilson_interval


def test_wilson_interval_known_values_and_edge_cases():
    low, high = wilson_interval(13, 76)
    assert low == pytest.approx(10.28, abs=0.02)
    assert high == pytest.approx(27.10, abs=0.02)
    assert 0 < low < 13 / 76 * 100 < high < 100
    assert wilson_interval(0, 30)[0] == 0.0
    assert wilson_interval(30, 30)[1] == 100.0
    assert wilson_interval(0, 0) == (None, None)
    with pytest.raises(ValueError):
        wilson_interval(4, 3)


def test_overview_and_risk_cards_have_wilson_intervals():
    frame = an.load_rides()
    overview = an.build_overview(frame)
    recent = overview["recent"]
    assert recent["cancel_rate"] == 8.31
    assert recent["cancel_rate_ci_low"] <= 8.31 <= recent["cancel_rate_ci_high"]
    assert overview["overall"]["cancel_rate_ci_low"] <= 7.64 <= overview["overall"]["cancel_rate_ci_high"]

    risks = an.top_risk_segments(frame, min_orders=30, top_n=3)
    top = risks[0]
    assert top["ci_low"] == pytest.approx(10.28, abs=0.02)
    assert top["ci_high"] == pytest.approx(27.10, abs=0.02)
    assert top["ci_excludes_overall"] is True
    assert risks[1]["ci_excludes_overall"] is False  # 6/39: CI overlaps the 7.64% baseline
    assert top["eligible_groups"] >= 3

    baseline = an.whatif_baseline(
        frame, region="机场", band="晚上 18–23 点", car_type="特惠车"
    )
    assert baseline["cancel_rate_ci_low"] == pytest.approx(10.28, abs=0.02)
    assert baseline["cancel_rate_ci_high"] == pytest.approx(27.10, abs=0.02)


def test_bootstrap_whatif_is_seeded_and_bounded():
    frame = an.load_rides()
    kwargs = dict(
        region="机场",
        band="晚上 18–23 点",
        car_type="特惠车",
        target_cancel_rate=12.0,
        n_boot=300,
        seed=42,
    )
    first = an.bootstrap_whatif(frame, **kwargs)
    second = an.bootstrap_whatif(frame, **kwargs)
    assert first == second
    assert first["n_boot"] == 300
    assert first["target_cancel_rate"] == 12.0
    prevented = first["prevented_cancelled_ci"]
    gmv = first["extra_gmv_ci"]
    assert 0 <= prevented["low"] <= prevented["high"]
    assert 0 <= gmv["low"] <= gmv["high"]
    assert first["baseline_cancel_rate_ci"]["low"] <= 17.11 <= first["baseline_cancel_rate_ci"]["high"]


def test_bootstrap_whatif_handles_empty_segment():
    frame = an.load_rides()
    result = an.bootstrap_whatif(
        frame,
        region="不存在区域",
        band="全部",
        car_type="全部",
        target_cancel_rate=12.0,
        n_boot=10,
    )
    assert result["prevented_cancelled_ci"] == {"low": None, "high": None}
