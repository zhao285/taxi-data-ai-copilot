from __future__ import annotations

import sqlite3

import pytest

from generate_sql import extract_sql, run_select


def test_extract_sql_accepts_fenced_select_and_cte():
    assert extract_sql("```sql\nSELECT COUNT(*) FROM rides;\n```") == "SELECT COUNT(*) FROM rides"
    assert extract_sql("```\nWITH x AS (SELECT 1) SELECT * FROM x\n```") == "WITH x AS (SELECT 1) SELECT * FROM x"


@pytest.mark.parametrize(
    "bad",
    [
        "SELECT 1; DELETE FROM rides",
        "DELETE FROM rides",
        "DROP TABLE rides",
        "INSERT INTO rides VALUES (1)",
        "PRAGMA table_info(rides)",
        "SELECT 1; SELECT 2",
    ],
)
def test_extract_sql_rejects_write_and_stacked_statements(bad: str):
    with pytest.raises(ValueError):
        extract_sql(bad)


def test_run_select_is_read_only_and_limits_to_100_rows(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE rides (n INTEGER)")
        conn.executemany("INSERT INTO rides VALUES (?)", [(i,) for i in range(150)])
    monkeypatch.setattr("generate_sql.DB_FILE", db)

    result = run_select("SELECT n FROM rides ORDER BY n")
    assert len(result) == 100
    assert result.iloc[0]["n"] == 0

    with pytest.raises(sqlite3.OperationalError):
        run_select("DELETE FROM rides")
