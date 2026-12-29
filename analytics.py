"""Read-only analytics helpers for the v0.7 operations workbench.

Everything here is deterministic and derived from the local simulated
``data/rides.db``. The UI uses these helpers for the overview, anomaly radar,
one-click briefing, and What-if calculator.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stats_utils import wilson_interval


ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "data" / "rides.db"

HOUR_BANDS: tuple[tuple[str, int, int], ...] = (
    ("深夜 0–5 点", 0, 5),
    ("早上 6–11 点", 6, 11),
    ("下午 12–17 点", 12, 17),
    ("晚上 18–23 点", 18, 23),
)
BAND_LABELS: tuple[str, ...] = tuple(label for label, _, _ in HOUR_BANDS)
ALL = "全部"

METRIC_LABELS = {
    "orders": "订单量",
    "order_count": "订单量",
    "completed_orders": "成交订单量",
    "total_orders": "订单量",
    "cancel_rate": "取消率",
    "cancel_rate_pct": "取消率",
    "avg_price": "成交均价",
    "avg_distance_km": "平均里程",
    "avg_duration_min": "平均时长",
    "cancelled": "取消单量",
    "excess_pp": "高于整体",
}


def _band_for_hour(hour: int) -> str:
    for label, low, high in HOUR_BANDS:
        if low <= int(hour) <= high:
            return label
    return "其他"


def load_rides(db_file: Path | str | None = None) -> pd.DataFrame:
    """Load the simulated rides table through a read-only SQLite connection."""
    path = Path(db_file) if db_file is not None else DB_FILE
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        frame = pd.read_sql_query("SELECT * FROM rides", conn)

    frame["order_date"] = frame["order_time"].astype(str).str.slice(0, 10)
    frame["hour"] = frame["hour"].astype(int)
    frame["is_cancelled"] = frame["is_cancelled"].astype(int)
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame["band"] = frame["hour"].map(_band_for_hour)
    return frame


def _rate(cancelled: float, orders: float) -> float:
    return round(float(cancelled) / float(orders) * 100, 2) if orders else 0.0


def _avg_price(frame: pd.DataFrame) -> float | None:
    values = frame.loc[frame["is_cancelled"] == 0, "price"].dropna()
    return round(float(values.mean()), 2) if len(values) else None


def _period_stats(frame: pd.DataFrame) -> dict[str, Any]:
    orders = int(len(frame))
    cancelled = int(frame["is_cancelled"].sum())
    ci_low, ci_high = wilson_interval(cancelled, orders)
    return {
        "orders": orders,
        "cancelled": cancelled,
        "completed": orders - cancelled,
        "cancel_rate": _rate(cancelled, orders),
        "cancel_rate_ci_low": ci_low,
        "cancel_rate_ci_high": ci_high,
        "avg_price": _avg_price(frame),
    }


def build_overview(frame: pd.DataFrame) -> dict[str, Any]:
    """KPI summary: recent 7 days vs previous 7 days plus data coverage."""
    if frame.empty:
        return {}
    end = str(frame["order_date"].max())
    start = str(frame["order_date"].min())
    end_ts = pd.Timestamp(end)
    recent_start = (end_ts - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    previous_end = (end_ts - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    previous_start = (end_ts - pd.Timedelta(days=13)).strftime("%Y-%m-%d")

    recent = frame[(frame["order_date"] >= recent_start) & (frame["order_date"] <= end)]
    previous = frame[
        (frame["order_date"] >= previous_start) & (frame["order_date"] <= previous_end)
    ]
    latest = frame[frame["order_date"] == end]
    r = _period_stats(recent)
    p = _period_stats(previous)

    def pct_change(new: float | None, old: float | None) -> float | None:
        if new is None or old in (None, 0):
            return None
        return round((float(new) - float(old)) / float(old) * 100, 2)

    return {
        "data_start": start,
        "data_end": end,
        "data_days": int(frame["order_date"].nunique()),
        "total_orders": int(len(frame)),
        "overall": _period_stats(frame),
        "recent": r,
        "previous": p,
        "recent_start": recent_start,
        "recent_end": end,
        "previous_start": previous_start,
        "previous_end": previous_end,
        "latest_date": end,
        "latest": _period_stats(latest),
        "orders_change_pct": pct_change(r["orders"], p["orders"]),
        "cancel_rate_change_pp": round(r["cancel_rate"] - p["cancel_rate"], 2),
        "avg_price_change_pct": pct_change(r["avg_price"], p["avg_price"]),
    }


def daily_trend(frame: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """Daily orders / cancellation rate / average price for the last ``days``."""
    if frame.empty:
        return pd.DataFrame(columns=["date", "orders", "cancelled", "cancel_rate", "avg_price"])
    grouped = frame.groupby("order_date", as_index=False).agg(
        orders=("order_id", "count"),
        cancelled=("is_cancelled", "sum"),
    )
    grouped["cancel_rate"] = (
        grouped["cancelled"] / grouped["orders"] * 100
    ).round(2)
    completed = frame[frame["is_cancelled"] == 0].groupby("order_date")["price"].mean()
    grouped["avg_price"] = (
        grouped["order_date"].map(completed).round(2).fillna(0.0)
    )
    grouped = grouped.rename(columns={"order_date": "date"}).sort_values("date")
    return grouped.tail(days).reset_index(drop=True)


def hourly_stats(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("hour").agg(
        orders=("order_id", "count"),
        cancelled=("is_cancelled", "sum"),
    )
    grouped = grouped.reindex(range(24), fill_value=0)
    grouped["cancel_rate"] = (grouped["cancelled"] / grouped["orders"] * 100).round(2)
    grouped["cancel_rate"] = grouped["cancel_rate"].fillna(0.0)
    return grouped.reset_index()


def _group_stats(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = frame.groupby(column, as_index=False).agg(
        orders=("order_id", "count"),
        cancelled=("is_cancelled", "sum"),
    )
    grouped["cancel_rate"] = (
        grouped["cancelled"] / grouped["orders"] * 100
    ).round(2)
    completed = frame[frame["is_cancelled"] == 0].groupby(column)["price"].mean()
    grouped["avg_price"] = grouped[column].map(completed).round(2).fillna(0.0)
    return grouped


def region_stats(frame: pd.DataFrame) -> pd.DataFrame:
    return _group_stats(frame, "region").sort_values("orders", ascending=False).reset_index(drop=True)


def car_type_stats(frame: pd.DataFrame) -> pd.DataFrame:
    return _group_stats(frame, "car_type").sort_values("orders", ascending=False).reset_index(drop=True)


def weather_stats(frame: pd.DataFrame) -> pd.DataFrame:
    return _group_stats(frame, "weather").sort_values("cancel_rate", ascending=False).reset_index(drop=True)


def driver_stats(frame: pd.DataFrame) -> pd.DataFrame:
    return _group_stats(frame, "driver_type").sort_values("cancel_rate", ascending=False).reset_index(drop=True)


def top_risk_segments(
    frame: pd.DataFrame,
    *,
    min_orders: int = 30,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """High-cancellation segments, using a sample-size guard and excess vs overall."""
    if frame.empty:
        return []
    base_rate = float(frame["is_cancelled"].mean() * 100)
    grouped = frame.groupby(["region", "band", "car_type"], as_index=False).agg(
        orders=("order_id", "count"),
        cancelled=("is_cancelled", "sum"),
    )
    grouped = grouped[grouped["orders"] >= min_orders].copy()
    if grouped.empty:
        return []
    grouped["cancel_rate"] = (
        grouped["cancelled"] / grouped["orders"] * 100
    ).round(2)
    grouped["excess_pp"] = (grouped["cancel_rate"] - base_rate).round(2)
    grouped = grouped.sort_values(
        ["excess_pp", "cancelled"], ascending=[False, False]
    ).head(top_n)
    all_eligible = frame.groupby(["region", "band", "car_type"]).size()
    n_eligible = int((all_eligible >= min_orders).sum())

    rows: list[dict[str, Any]] = []
    for item in grouped.to_dict("records"):
        ci_low, ci_high = wilson_interval(int(item["cancelled"]), int(item["orders"]))
        rows.append(
            {
                "label": f"{item['region']} · {item['band']} · {item['car_type']}",
                "region": str(item["region"]),
                "band": str(item["band"]),
                "car_type": str(item["car_type"]),
                "orders": int(item["orders"]),
                "cancelled": int(item["cancelled"]),
                "cancel_rate": float(item["cancel_rate"]),
                "overall_cancel_rate": round(base_rate, 2),
                "excess_pp": float(item["excess_pp"]),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_excludes_overall": bool(ci_low is not None and ci_low > round(base_rate, 2)),
                "eligible_groups": n_eligible,
            }
        )
    return rows


def weather_contrast(frame: pd.DataFrame) -> dict[str, Any]:
    """Snow/sunny and road-ice contrasts for the briefing."""
    if frame.empty:
        return {}
    weather = weather_stats(frame)
    ice = _group_stats(frame, "road_ice").set_index("road_ice")

    def row_map(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
        return {
            str(row["weather"]): {
                "orders": int(row["orders"]),
                "cancelled": int(row["cancelled"]),
                "cancel_rate": float(row["cancel_rate"]),
            }
            for _, row in table.iterrows()
        }

    weather_map = row_map(weather)
    snow = weather_map.get("雪", {"orders": 0, "cancel_rate": 0.0})
    sunny = weather_map.get("晴", {"orders": 0, "cancel_rate": 0.0})
    ice_rate = float(ice.loc[1, "cancel_rate"]) if 1 in ice.index else 0.0
    no_ice_rate = float(ice.loc[0, "cancel_rate"]) if 0 in ice.index else 0.0
    ice_orders = int(ice.loc[1, "orders"]) if 1 in ice.index else 0
    ice_cancelled = int(ice.loc[1, "cancelled"]) if 1 in ice.index else 0
    no_ice_orders = int(ice.loc[0, "orders"]) if 0 in ice.index else 0
    no_ice_cancelled = int(ice.loc[0, "cancelled"]) if 0 in ice.index else 0
    snow_ci = wilson_interval(int(snow.get("cancelled", 0)), int(snow["orders"]))
    sunny_ci = wilson_interval(int(sunny.get("cancelled", 0)), int(sunny["orders"]))
    ice_ci = wilson_interval(ice_cancelled, ice_orders)
    no_ice_ci = wilson_interval(no_ice_cancelled, no_ice_orders)
    snow = {**snow, "ci_low": snow_ci[0], "ci_high": snow_ci[1]}
    sunny = {**sunny, "ci_low": sunny_ci[0], "ci_high": sunny_ci[1]}
    return {
        "snow": snow,
        "sunny": sunny,
        "snow_minus_sunny_pp": round(snow["cancel_rate"] - sunny["cancel_rate"], 2),
        "ice": {"orders": ice_orders, "cancel_rate": ice_rate, "ci_low": ice_ci[0], "ci_high": ice_ci[1]},
        "no_ice": {
            "orders": no_ice_orders,
            "cancel_rate": no_ice_rate,
            "ci_low": no_ice_ci[0],
            "ci_high": no_ice_ci[1],
        },
        "ice_minus_no_ice_pp": round(ice_rate - no_ice_rate, 2),
    }


def select_segment(
    frame: pd.DataFrame,
    *,
    region: str = ALL,
    band: str = ALL,
    car_type: str = ALL,
) -> pd.DataFrame:
    """Filter a slice; the literal string 全部 means no filter on that field."""
    selected = frame
    if region != ALL:
        selected = selected[selected["region"] == region]
    if band != ALL:
        selected = selected[selected["band"] == band]
    if car_type != ALL:
        selected = selected[selected["car_type"] == car_type]
    return selected


def whatif_baseline(
    frame: pd.DataFrame,
    *,
    region: str = ALL,
    band: str = ALL,
    car_type: str = ALL,
) -> dict[str, Any]:
    """Baseline counts and price for the selected scenario."""
    selected = select_segment(frame, region=region, band=band, car_type=car_type)
    orders = int(len(selected))
    cancelled = int(selected["is_cancelled"].sum()) if orders else 0
    completed = orders - cancelled
    ci_low, ci_high = wilson_interval(cancelled, orders)
    label = " · ".join(
        part for part in (region, band, car_type) if part != ALL
    ) or "整体"
    return {
        "label": label,
        "region": region,
        "band": band,
        "car_type": car_type,
        "orders": orders,
        "cancelled": cancelled,
        "completed": completed,
        "cancel_rate": _rate(cancelled, orders),
        "cancel_rate_ci_low": ci_low,
        "cancel_rate_ci_high": ci_high,
        "avg_price": _avg_price(selected),
    }


def simulate_whatif(
    baseline: dict[str, Any],
    target_cancel_rate: float,
) -> dict[str, Any]:
    """Estimate impact of a lower cancellation rate under static assumptions.

    The calculation is an arithmetic scenario, not a causal forecast:
    order volume, mix, and average price are held constant.
    """
    orders = int(baseline.get("orders", 0))
    cancelled = int(baseline.get("cancelled", 0))
    completed = int(baseline.get("completed", orders - cancelled))
    baseline_rate = float(baseline.get("cancel_rate", 0.0))
    avg_price = float(baseline.get("avg_price") or 0.0)
    target = max(0.0, min(float(target_cancel_rate), baseline_rate)) if orders else 0.0
    new_cancelled = int(round(orders * target / 100.0))
    new_cancelled = max(0, min(new_cancelled, cancelled))
    prevented = cancelled - new_cancelled
    new_completed = orders - new_cancelled
    extra_completed = new_completed - completed
    extra_gmv = round(extra_completed * avg_price, 2)
    return {
        "target_cancel_rate": round(target, 2),
        "improvement_pp": round(baseline_rate - target, 2),
        "prevented_cancelled": int(prevented),
        "new_cancelled": int(new_cancelled),
        "new_completed": int(new_completed),
        "extra_completed": int(extra_completed),
        "extra_gmv": extra_gmv,
        "effective": bool(orders and target < baseline_rate),
    }


def bootstrap_whatif(
    frame: pd.DataFrame,
    *,
    region: str = ALL,
    band: str = ALL,
    car_type: str = ALL,
    target_cancel_rate: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap interval for the static What-if calculation.

    We resample the selected segment's orders with replacement (keeping its
    sample size), recompute the baseline cancellation rate / average price and
    apply the *same* hypothetical target cancellation rate.  This captures
    sampling uncertainty of the current sample only; it does NOT model
    whether the target can be achieved, behavioural responses, costs, or
    causality.
    """
    n_boot = int(n_boot)
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    selected = select_segment(frame, region=region, band=band, car_type=car_type)
    orders = int(len(selected))
    baseline = whatif_baseline(frame, region=region, band=band, car_type=car_type)
    pct = lambda values, q: round(float(np.percentile(values, q)), 2)
    if orders == 0:
        return {
            "n_boot": n_boot,
            "seed": int(seed),
            "target_cancel_rate": round(float(target_cancel_rate), 2),
            "baseline_cancel_rate": 0.0,
            "baseline_cancel_rate_ci": {"low": None, "high": None},
            "prevented_cancelled_ci": {"low": None, "high": None},
            "extra_gmv_ci": {"low": None, "high": None},
        }

    target = max(0.0, min(float(target_cancel_rate), float(baseline["cancel_rate"])))
    rng = np.random.default_rng(int(seed))
    cancelled_arr = selected["is_cancelled"].to_numpy(dtype=bool)
    price_arr = pd.to_numeric(selected["price"], errors="coerce").to_numpy(dtype=float)
    baseline_rates: list[float] = []
    prevented_values: list[int] = []
    gmv_values: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, orders, orders)
        resampled_cancelled = cancelled_arr[indices]
        cancel_count = int(resampled_cancelled.sum())
        rate = cancel_count / orders * 100.0
        baseline_rates.append(rate)
        completed_prices = price_arr[indices][~resampled_cancelled]
        avg_price = float(np.nanmean(completed_prices)) if len(completed_prices) else 0.0
        sample_target = min(target, rate)
        new_cancelled = int(round(orders * sample_target / 100.0))
        new_cancelled = max(0, min(new_cancelled, cancel_count))
        prevented = cancel_count - new_cancelled
        prevented_values.append(prevented)
        gmv_values.append(max(0.0, prevented * avg_price))

    return {
        "n_boot": n_boot,
        "seed": int(seed),
        "target_cancel_rate": round(target, 2),
        "baseline_cancel_rate": baseline["cancel_rate"],
        "baseline_cancel_rate_ci": {"low": pct(baseline_rates, 2.5), "high": pct(baseline_rates, 97.5)},
        "prevented_cancelled_ci": {
            "low": int(round(np.percentile(prevented_values, 2.5))),
            "high": int(round(np.percentile(prevented_values, 97.5))),
        },
        "extra_gmv_ci": {"low": pct(gmv_values, 2.5), "high": pct(gmv_values, 97.5)},
    }


def anomaly_question(anomaly: dict[str, Any]) -> str:
    """Turn a risk segment into a natural question to send to the Agent."""
    region = anomaly.get("region", "")
    band = anomaly.get("band", "")
    car_type = anomaly.get("car_type", "")
    if region == "机场" and band == "晚上 18–23 点" and car_type == "特惠车":
        return "机场晚高峰特惠车取消率偏高，下一步应该怎么查？"
    parts = [part for part in (region, band, car_type) if part and part != ALL]
    if not parts:
        return "整体取消率是多少？下一步应该怎么查？"
    return f"{'、'.join(parts)}的取消率是多少？下一步应该怎么查？"
