"""Load data/rides.csv into data/rides.db (SQLite).

SQLite is built into Python, so no database server is required for this stage.
"""

from pathlib import Path
import sqlite3

import pandas as pd


ROOT = Path(__file__).resolve().parent
CSV_FILE = ROOT / "data" / "rides.csv"
DB_FILE = ROOT / "data" / "rides.db"

df = pd.read_csv(CSV_FILE)

# Create/replace the table from the CSV. This is safe to run repeatedly.
with sqlite3.connect(DB_FILE) as conn:
    df.to_sql("rides", conn, if_exists="replace", index=False)
    count = conn.execute("SELECT COUNT(*) FROM rides").fetchone()[0]
    columns = [row[1] for row in conn.execute("PRAGMA table_info(rides)").fetchall()]

print(f"已写入数据库：{DB_FILE}")
print(f"表 rides 行数：{count}")
print(f"字段：{', '.join(columns)}")
