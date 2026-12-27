"""Run one .sql file against data/rides.db and print the result table.

Usage (inside the activated project environment):
    python run_sql.py sql/01_top_hours.sql
"""

from pathlib import Path
import sqlite3
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "data" / "rides.db"

if len(sys.argv) != 2:
    raise SystemExit("用法：python run_sql.py sql/某个文件.sql")

sql_file = Path(sys.argv[1])
if not sql_file.is_absolute():
    sql_file = ROOT / sql_file

sql = sql_file.read_text(encoding="utf-8")

with sqlite3.connect(DB_FILE) as conn:
    cursor = conn.execute(sql)
    columns = [item[0] for item in cursor.description]
    rows = cursor.fetchall()

result = pd.DataFrame(rows, columns=columns)
print(f"执行 SQL：{sql_file.name}")
print(result.to_string(index=False))
