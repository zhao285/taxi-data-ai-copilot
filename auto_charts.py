"""Pick simple, readable charts from SQL result frames and Agent traces.

No chart library or LLM is involved here: this module only turns a small
tabular result into a ``bar`` / ``line`` specification that the Streamlit UI
can render with its built-in ``st.bar_chart`` / ``st.line_chart``.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import pandas as pd

from generate_sql import run_select


DATE_COLUMNS = {"date", "order_date", "day", "d", "stat_date"}
DIMENSION_COLUMNS = (
    "date",
    "order_date",
    "day",
    "hour",
    "weekday",
    "region",
    "car_type",
    "weather",
    "driver_type",
    "road_ice",
    "is_weekend",
    "band",
)
_DIM_KEYS = {"hour", "road_ice", "is_weekend", "is_holiday"}

DIMENSION_LABELS = {
    "hour": "分时段",
    "date": "按日期",
    "order_date": "按日期",
    "day": "按日期",
    "weekday": "按星期",
    "region": "按区域",
    "car_type": "按车型",
    "weather": "按天气",
    "driver_type": "按司机类型",
    "road_ice": "按道路结冰",
    "is_weekend": "按周末/工作日",
    "band": "按小时段",
    "scope": "分层",
    "bucket": "分组",
    "metric": "指标",
    "category": "分类",
}

METRIC_LABELS = {
    "orders": "订单量",
    "order_count": "订单量",
    "total_orders": "订单量",
    "completed_orders": "成交订单量",
    "cancelled": "取消单量",
    "cancelled_orders": "取消单量",
    "cancel_rate": "取消率（%）",
    "cancel_rate_pct": "取消率（%）",
    "cancel_rate_percent": "取消率（%）",
    "avg_price": "成交均价",
    "price": "成交均价",
    "avg_distance_km": "平均里程",
    "avg_duration_min": "平均时长",
    "avg_distance": "平均里程",
    "avg_duration": "平均时长",
}

_METRIC_PATTERNS = (
    (("取消", "cancel"), ("rate", "cancel")),
    (("均价", "平均价", "成交价", "价格", "客单价", "收入", "贵", "price", "gmv"), ("price", "gmv")),
    (("里程", "距离", "公里"), ("distance",)),
    (("时长", "耗时", "分钟"), ("duration",)),
    (("订单量", "单量", "订单数", "多少单", "最多", "最少", "排名", "成交单"), ("order", "count", "orders")),
)


def _is_number_column(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series))


def choose_chart(
    frame: pd.DataFrame | None,
    question: str = "",
) -> dict[str, Any] | None:
    """Return a simple chart spec for a SQL result, or ``None`` if unsuitable."""
    if frame is None or frame.empty or len(frame) < 2:
        return None

    frame = frame.copy()
    frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("Unnamed")]]

    x: str | None = None
    for candidate in DIMENSION_COLUMNS:
        if candidate in frame.columns and frame[candidate].nunique(dropna=True) >= 2:
            x = candidate
            break
    if x is None:
        non_numeric = [
            c for c in frame.columns
            if not _is_number_column(frame[c]) and frame[c].nunique(dropna=True) >= 2
        ]
        if not non_numeric:
            return None
        x = non_numeric[0]

    numeric = [
        c for c in frame.columns
        if _is_number_column(frame[c]) and c != x and c not in _DIM_KEYS
    ]
    if not numeric:
        return None

    q = question.lower()
    preferred: list[str] = []
    for keywords, patterns in _METRIC_PATTERNS:
        if any(keyword in q for keyword in keywords):
            for pattern in patterns:
                preferred += [c for c in numeric if pattern in c.lower()]
            if preferred:
                break
    y = preferred[0] if preferred else numeric[0]

    data = frame[[x, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[x, y])
    if len(data) < 2:
        return None

    if x in {"is_weekend", "is_holiday"}:
        data[x] = data[x].map({0: "否", 1: "是"}).fillna(data[x].astype(str))
    elif x == "road_ice":
        data[x] = data[x].map({0: "未结冰", 1: "道路结冰"}).fillna(data[x].astype(str))

    kind = "line" if x in DATE_COLUMNS else "bar"
    if x in DATE_COLUMNS:
        data = data.sort_values(x)
    elif x in {"hour", "weekday"}:
        data = data.sort_values(x)
    else:
        data = data.sort_values(y, ascending=False)

    if len(data) > 30:
        data = data.head(30)

    metric = METRIC_LABELS.get(y, y)
    dimension = DIMENSION_LABELS.get(x, x)
    return {
        "title": f"{dimension} · {metric}",
        "kind": kind,
        "x": x,
        "y": y,
        "data": data.reset_index(drop=True),
    }


def build_auto_charts(
    trace: Sequence[dict[str, Any]] | None,
    question: str = "",
    *,
    max_charts: int = 2,
    sql_runner: Callable[[str], pd.DataFrame] | None = None,
) -> list[dict[str, Any]]:
    """Re-run successful SELECTs from the Agent trace and pick up to 2 charts.

    SQL is only re-run through the same read-only ``run_select`` guard used by
    the Agent; the returned data is kept in the message so reruns do not need
    to query again.
    """
    if not trace or max_charts <= 0:
        return []
    runner = sql_runner or run_select
    charts: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for item in trace:
        if item.get("tool") != "run_sql" or not item.get("ok"):
            continue
        sql = (item.get("arguments") or {}).get("sql")
        if not sql:
            continue
        try:
            frame = runner(sql)
        except Exception:
            continue
        chart = choose_chart(frame, question)
        if chart is None:
            continue
        key = (chart["x"], chart["y"], chart["kind"])
        if key in seen:
            continue
        seen.add(key)
        chart["step"] = item.get("step")
        charts.append(chart)
        if len(charts) >= max_charts:
            break
    return charts
