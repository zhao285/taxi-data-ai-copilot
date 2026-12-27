"""Generate a reproducible synthetic ride-hailing operations dataset.

All records are simulated. They do NOT describe any real city or platform.
"""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
N_ROWS = 5000
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT_FILE = DATA_DIR / "rides.csv"

rng = np.random.default_rng(SEED)

# 1) Calendar: 2026-01-01 to 2026-03-31. Holiday flags are synthetic
#    (New Year period + a simulated Spring Festival period).
dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
holiday_strings = {
    "2026-01-01",
    "2026-01-02",
    "2026-01-03",
    "2026-02-16",
    "2026-02-17",
    "2026-02-18",
    "2026-02-19",
    "2026-02-20",
    "2026-02-21",
    "2026-02-22",
}
holidays = {pd.Timestamp(d) for d in holiday_strings}

# 2) Day-level synthetic weather.
weather_choices = ["晴", "多云", "雨", "雪"]
weather_by_date = {}
road_ice_by_date = {}

for day in dates:
    if day.month == 1:
        probabilities = [0.48, 0.26, 0.12, 0.14]
    elif day.month == 2:
        probabilities = [0.44, 0.27, 0.14, 0.15]
    else:
        probabilities = [0.50, 0.28, 0.16, 0.06]
    weather = rng.choice(weather_choices, p=probabilities)
    weather_by_date[day] = weather

    ice_probability = 0.0
    if weather == "雪":
        ice_probability = 0.78
    elif weather == "雨" and day.month in (1, 2):
        ice_probability = 0.18
    elif weather in ("晴", "多云") and day.month in (1, 2):
        ice_probability = 0.04
    road_ice_by_date[day] = int(rng.random() < ice_probability)

# 3) Hour-of-day weights: weekday morning/evening peaks; weekend late-night.
weekday_hour_weights = np.array(
    [0.8, 0.5, 0.4, 0.3, 0.5, 1.2, 2.8, 4.5, 6.5, 5.0, 4.0, 3.8,
     4.0, 3.5, 3.8, 4.7, 6.2, 8.4, 9.5, 8.8, 7.0, 5.2, 3.5, 2.0],
    dtype=float,
)
weekend_hour_weights = np.array(
    [2.5, 1.8, 1.0, 0.6, 0.4, 0.6, 1.3, 2.2, 3.5, 4.5, 5.0, 5.2,
     5.5, 5.8, 6.0, 6.2, 6.5, 7.0, 7.5, 7.8, 7.5, 6.8, 5.6, 4.0],
    dtype=float,
)

combo_dates = []
combo_hours = []
combo_weights = []
for day in dates:
    is_weekend = day.day_of_week >= 5
    is_holiday = day in holidays
    weights = weekend_hour_weights if (is_weekend or is_holiday) else weekday_hour_weights
    day_weight = 1.25 if is_holiday else (1.12 if is_weekend else 1.0)
    for hour in range(24):
        combo_dates.append(day)
        combo_hours.append(hour)
        combo_weights.append(day_weight * weights[hour])

combo_weights = np.array(combo_weights)
combo_weights /= combo_weights.sum()
combo_indices = rng.choice(len(combo_dates), size=N_ROWS, p=combo_weights)
order_dates = pd.DatetimeIndex([combo_dates[i] for i in combo_indices])
order_hours = np.array([combo_hours[i] for i in combo_indices], dtype=int)
order_minutes = rng.integers(0, 60, size=N_ROWS)
order_seconds = rng.integers(0, 60, size=N_ROWS)

order_time = (
    order_dates
    + pd.to_timedelta(order_hours, unit="h")
    + pd.to_timedelta(order_minutes, unit="m")
    + pd.to_timedelta(order_seconds, unit="s")
)
weather = np.array([weather_by_date[d] for d in order_dates])
road_ice = np.array([road_ice_by_date[d] for d in order_dates], dtype=int)
is_weekend = (order_dates.day_of_week >= 5).astype(int)
is_holiday = np.array([1 if d in holidays else 0 for d in order_dates], dtype=int)

# 4) Pickup region and trip distance.
region_choices = ["高新区", "老城区", "机场", "火车站", "大学城", "会展中心", "其他"]
region_probabilities = [0.22, 0.22, 0.11, 0.15, 0.15, 0.10, 0.05]
regions = rng.choice(region_choices, size=N_ROWS, p=region_probabilities)

region_distance_mean = {
    "高新区": 9.0,
    "老城区": 5.5,
    "机场": 25.0,
    "火车站": 10.0,
    "大学城": 8.0,
    "会展中心": 8.0,
    "其他": 7.0,
}
distance_scale = rng.gamma(shape=4.0, scale=1.0 / 4.0, size=N_ROWS)
distance_km = np.array([region_distance_mean[r] for r in regions]) * distance_scale
distance_km = np.clip(distance_km, 1.5, 70.0).round(1)

# 5) Car type and driver type.
car_types = rng.choice(["特惠车", "快车", "专车"], size=N_ROWS, p=[0.45, 0.40, 0.15])
driver_types = rng.choice(["全职", "转行"], size=N_ROWS, p=[0.60, 0.40])

# 6) Price: base fare + distance * per-km rate, plus simple peak/night/weather lifts.
base_fare = {"特惠车": 5.0, "快车": 7.0, "专车": 12.0}
per_km = {"特惠车": 1.8, "快车": 2.6, "专车": 4.2}
base_fare_array = np.array([base_fare[c] for c in car_types])
per_km_array = np.array([per_km[c] for c in car_types])

peak = np.isin(order_hours, [7, 8, 9, 17, 18, 19, 20])
night = (order_hours >= 22) | (order_hours <= 5)
bad_weather = np.isin(weather, ["雨", "雪"])
surge = 1.0 + 0.10 * peak + 0.20 * night + 0.08 * bad_weather + 0.12 * road_ice
price_completed = base_fare_array + distance_km * per_km_array * surge + rng.normal(0, 1.5, size=N_ROWS)
price_completed = np.maximum(price_completed, 8.0).round(2)

# 7) Cancellation probability rises on snow/ice, at night, and for airport pickups.
logit = (
    -2.7
    + 0.90 * road_ice
    + 0.55 * (weather == "雪").astype(float)
    + 0.28 * (weather == "雨").astype(float)
    + 0.22 * night.astype(float)
    + 0.16 * (regions == "机场").astype(float)
)
cancel_probability = 1.0 / (1.0 + np.exp(-logit))
is_cancelled = (rng.random(N_ROWS) < cancel_probability).astype(int)

# 8) Trip duration only exists for completed trips.
speed_kmh = 28.0 - 3.0 * road_ice - 2.0 * (weather == "雨") - 1.5 * (weather == "雪")
speed_kmh = np.clip(speed_kmh + rng.normal(0, 2.0, size=N_ROWS), 15.0, 45.0)
duration_completed = np.maximum(distance_km / speed_kmh * 60.0 + rng.normal(0, 2.0, size=N_ROWS), 3.0)

price = price_completed.copy()
price[is_cancelled == 1] = np.nan
duration_min = duration_completed.copy()
duration_min[is_cancelled == 1] = np.nan

df = pd.DataFrame(
    {
        "order_id": [f"R{i:06d}" for i in range(1, N_ROWS + 1)],
        "order_time": order_time.strftime("%Y-%m-%d %H:%M:%S"),
        "hour": order_hours,
        "region": regions,
        "distance_km": distance_km,
        "duration_min": np.round(duration_min, 1),
        "price": price,
        "car_type": car_types,
        "driver_type": driver_types,
        "weather": weather,
        "road_ice": road_ice,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "is_cancelled": is_cancelled,
    }
).sort_values("order_time").reset_index(drop=True)

# Make numeric output stable and readable.
df["distance_km"] = df["distance_km"].astype(float)
df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").round(1)
df["price"] = pd.to_numeric(df["price"], errors="coerce").round(2)

df.to_csv(OUT_FILE, index=False, encoding="utf-8")

print(f"已生成：{OUT_FILE}")
print(f"数据规模：{df.shape[0]} 行 × {df.shape[1]} 列")
print("\n前 5 行：")
print(df.head().to_string(index=False))
print("\n不同车型的成交均价：")
print(df.loc[df["is_cancelled"] == 0].groupby("car_type")["price"].mean().round(2).sort_values(ascending=False).to_string())
print("\n不同天气的取消率：")
print((df.groupby("weather")["is_cancelled"].mean() * 100).round(2).sort_values(ascending=False).astype(str).add(" %").to_string())
print("\n订单量最高的 5 个小时：")
print(df.groupby("hour").size().sort_values(ascending=False).head(5).to_string())
print("\n注意：以上全部是程序生成的模拟数据，不代表真实城市或平台。")
