"""Build the local SQLite database for the REAL Harbin taxi pilot.

Source: public academic Harbin taxi GPS dataset (2015-01-03 to 2015-01-07),
via the aggregated tables in github.com/ManliSHI/Traffic-Data-Middleground.
This is NOT ride-hailing order data and NOT official current statistics.

The downloaded Parquet files stay local (see .gitignore); do not redistribute
them without confirming the source license.
"""

from pathlib import Path
import sqlite3

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DB_FILE = ROOT / "data" / "real_taxi.db"

TABLE_FILES = {
    "daily_overview": "ads_daily_overview.parquet",
    "hourly_trend": "ads_hourly_trend.parquet",
    "time_period_summary": "ads_time_period_summary_daily.parquet",
    "trip_structure": "ads_trip_structure_daily.parquet",
    "peak_windows": "ads_peak_window_top3_daily.parquet",
}


def main() -> None:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_FILE) as conn:
        for table, filename in TABLE_FILES.items():
            df = pd.read_parquet(RAW_DIR / filename)
            df.to_sql(table, conn, if_exists="replace", index=False)
            print(f"{table}: {len(df)} rows, {len(df.columns)} columns")
        daily_trips = conn.execute("SELECT SUM(total_trip_cnt) FROM daily_overview").fetchone()[0]
        hourly_trips = conn.execute("SELECT SUM(trip_cnt) FROM hourly_trend").fetchone()[0]
        day_count = conn.execute("SELECT COUNT(DISTINCT stat_date) FROM hourly_trend").fetchone()[0]
        print(f"\n数据覆盖天数：{day_count}")
        print(f"日表合计 trip：{daily_trips}")
        print(f"小时表合计 trip：{hourly_trips}")
        print(f"两者一致：{daily_trips == hourly_trips}")
        print(f"数据库：{DB_FILE}")


if __name__ == "__main__":
    main()
