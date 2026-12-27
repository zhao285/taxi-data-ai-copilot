"""v0.2 CLI: turn a Chinese question into SQL, or ask for clarification first.

Usage:
    python generate_sql.py "哪个小时的订单量最高？"
    python generate_sql.py "最近订单是不是变少了？"

The v0.2 prompt lives in prompts/sql_assistant_v2.txt. The database is opened
in read-only mode and generated SQL is checked before execution.
The old v0.1 prompt is still used by eval_colloquial.py as the baseline.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "data" / "rides.db"

SCHEMA = """
表名：rides（SQLite）；所有数据都是程序生成的模拟网约车数据。
字段：
- order_id TEXT：订单号
- order_time TEXT：下单时间，格式 YYYY-MM-DD HH:MM:SS
- hour INTEGER：下单小时，0-23
- region TEXT：上车区域（高新区/老城区/机场/火车站/大学城/会展中心/其他）
- distance_km REAL：行驶距离（公里）
- duration_min REAL：行程时长（分钟）；取消订单为 NULL
- price REAL：订单价格（元）；取消订单为 NULL
- car_type TEXT：特惠车/快车/专车
- driver_type TEXT：全职/转行
- weather TEXT：晴/多云/雨/雪
- road_ice INTEGER：是否道路结冰，0=否，1=是
- is_weekend INTEGER：是否周末，0=否，1=是
- is_holiday INTEGER：是否模拟节假日，0=否，1=是
- is_cancelled INTEGER：是否取消，0=否，1=是

口径：
- 未特别说明时，“订单量”用 COUNT(*) 统计所有订单，不排除取消订单。
- “成交订单”= is_cancelled = 0；计算成交均价/成交时长时，务必加 WHERE is_cancelled = 0。
- “取消率”= AVG(is_cancelled) * 100，可以用 ROUND(..., 2)。
- 使用 SQLite 语法；只用 rides 表。
"""

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def make_client() -> tuple[OpenAI, str]:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not all([api_key, base_url, model]) or api_key == "your_key_here":
        raise SystemExit("请先检查 .env 里的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=90), model


def extract_sql(raw_text: str) -> str:
    """Extract one SELECT statement from a possibly fenced model reply."""
    text = raw_text.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if re.match(r"(?i)^(select|with)\b", line)
        ),
        None,
    )
    if start is None:
        raise ValueError("模型没有返回以 SELECT/WITH 开头的 SQL。")

    sql = "\n".join(lines[start:]).strip()
    # Accept a single trailing semicolon, but reject stacked statements.
    sql = sql.rstrip(";").strip()
    if ";" in sql:
        raise ValueError("模型返回了多条 SQL，已拒绝执行。")
    if not re.match(r"(?is)^(select|with)\b", sql):
        raise ValueError("只允许执行一条 SELECT（包括 WITH 子查询）。")
    if FORBIDDEN.search(sql):
        raise ValueError("模型 SQL 包含不允许的写操作关键词，已拒绝执行。")
    return sql


def run_select(sql: str) -> pd.DataFrame:
    # 1) Read-only connection: even if a mistake slips through, the DB cannot be modified.
    uri = DB_FILE.as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        cursor = conn.execute(sql)
        columns = [item[0] for item in cursor.description]
        rows = cursor.fetchmany(100)
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    # Import here to avoid a circular import: assistant_v2 reuses helpers above.
    from assistant_v2 import ask_v2

    question = " ".join(sys.argv[1:]).strip() or "哪个小时的订单量最高？"
    response = ask_v2(question)
    print("问题：", question)
    print("模型原始输出：\n", response.get("raw", ""))

    if response["type"] == "clarify":
        print("\n模型认为需要先澄清：\n", response["message"])
        print("\n没有执行 SQL。")
        return
    if response["type"] != "sql":
        print("\n模型回复无法解析：", response.get("message"))
        return

    sql = response["sql"]

    try:
        result = run_select(sql)
    except Exception as exc:
        print("\nSQL 执行失败：", repr(exc))
        print("可以修改问题或提示词后重试。")
        return

    from answer_layer import generate_answer

    answer = generate_answer(question, sql, result)
    print("\n回答：\n", answer["answer"])
    if not answer["grounded"]:
        print("提醒：回答里的数字未能完全在查询结果中找到，请核对依据。")
    print("\n依据（SQL）：\n", sql)
    print("\n查询结果（最多显示 100 行）：")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
