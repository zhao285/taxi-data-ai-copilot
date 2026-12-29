from __future__ import annotations

from analytics import (
    ALL,
    BAND_LABELS,
    anomaly_question,
    build_overview,
    load_rides,
    simulate_whatif,
    top_risk_segments,
    weather_contrast,
    whatif_baseline,
)


def test_load_rides_and_overview_on_demo_data():
    frame = load_rides()
    assert len(frame) == 5000
    assert set(frame["band"].unique()) <= set(BAND_LABELS)

    overview = build_overview(frame)
    assert overview["data_start"] == "2026-01-01"
    assert overview["data_end"] == "2026-03-31"
    assert overview["data_days"] == 90
    assert overview["recent"]["orders"] == 373
    assert overview["previous"]["orders"] == 382
    assert overview["recent"]["cancel_rate"] == 8.31
    assert overview["overall"]["cancel_rate"] == 7.64
    assert overview["orders_change_pct"] < 0
    assert overview["latest"]["orders"] == 62


def test_risk_radar_and_weather_contrast_on_demo_data():
    frame = load_rides()
    risks = top_risk_segments(frame, min_orders=30, top_n=3)
    assert len(risks) == 3
    assert all(risk["orders"] >= 30 for risk in risks)
    assert all(risk["excess_pp"] > 0 for risk in risks)
    assert risks[0]["label"] == "机场 · 晚上 18–23 点 · 特惠车"
    assert risks[0]["orders"] == 76
    assert risks[0]["cancel_rate"] == 17.11

    contrast = weather_contrast(frame)
    assert contrast["snow"]["orders"] == 217
    assert contrast["snow"]["cancel_rate"] == 19.35
    assert contrast["ice"]["cancel_rate"] == 20.15
    assert contrast["snow_minus_sunny_pp"] == 12.93

    assert "机场" in anomaly_question(risks[0])
    assert anomaly_question({"region": ALL, "band": ALL, "car_type": ALL}).startswith("整体")


def test_whatif_baseline_and_static_calculation():
    frame = load_rides()
    baseline = whatif_baseline(
        frame, region="机场", band="晚上 18–23 点", car_type="特惠车"
    )
    assert baseline["orders"] == 76
    assert baseline["cancelled"] == 13
    assert baseline["cancel_rate"] == 17.11
    assert baseline["avg_price"] == 56.45

    # 100 orders, 10% cancel, changing to 8% should prevent 2 cancellations.
    toy = {
        "orders": 100,
        "cancelled": 10,
        "completed": 90,
        "cancel_rate": 10.0,
        "avg_price": 30.0,
    }
    result = simulate_whatif(toy, 8.0)
    assert result["prevented_cancelled"] == 2
    assert result["extra_completed"] == 2
    assert result["extra_gmv"] == 60.0
    assert result["effective"] is True

    # A target above the baseline does not create a fake improvement.
    capped = simulate_whatif(toy, 12.0)
    assert capped["prevented_cancelled"] == 0
    assert capped["effective"] is False
