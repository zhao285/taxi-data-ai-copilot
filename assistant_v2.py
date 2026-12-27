"""v0.2 口语化助手：可以先澄清，也可以生成 SQL。

- 模型输出两种格式之一：`SQL: ...` 或 `CLARIFY: ...`
- SQL 继续复用 v0.1 的只读执行与安全检查
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from generate_sql import SCHEMA, extract_sql, make_client


ROOT = Path(__file__).resolve().parent
PROMPT_FILE = ROOT / "prompts" / "sql_assistant_v2.txt"


def load_system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8").strip() + "\n\n" + SCHEMA


def parse_response(raw_text: str) -> dict:
    """返回 {'type': 'sql'|'clarify'|'invalid', 'sql': ..., 'message': ...}。"""
    text = raw_text.strip()

    # 去掉模型可能多包的一层 Markdown 代码围栏
    fence = re.fullmatch(r"```(?:sql|text)?\s*\n?(.*?)\n?```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    sql_match = re.match(r"(?is)^SQL\s*[:：]\s*(.+)$", text)
    if sql_match:
        try:
            sql = extract_sql(sql_match.group(1))
        except Exception as exc:
            return {"type": "invalid", "sql": None, "message": str(exc)}
        return {"type": "sql", "sql": sql, "message": None}

    clarify_match = re.match(r"(?is)^(?:CLARIFY|澄清)\s*[:：]\s*(.+)$", text)
    if clarify_match:
        message = clarify_match.group(1).strip()
        if not message:
            return {"type": "invalid", "sql": None, "message": "空澄清消息"}
        return {"type": "clarify", "sql": None, "message": message}

    # 容错：模型没有按前缀输出，但直接给了 SELECT/WITH
    if re.match(r"(?is)^(select|with)\b", text):
        try:
            return {"type": "sql", "sql": extract_sql(text), "message": None}
        except Exception as exc:
            return {"type": "invalid", "sql": None, "message": str(exc)}

    return {"type": "invalid", "sql": None, "message": text}


def ask_v2(question: str) -> dict:
    """调用 LLM 并解析 v0.2 回复；返回包含耗时、usage 和原始输出的字典。"""
    client, model = make_client()
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": load_system_prompt()},
            {"role": "user", "content": question},
        ],
    )
    seconds = round(time.perf_counter() - started, 2)
    raw = response.choices[0].message.content or ""
    parsed = parse_response(raw)
    parsed.update(
        {
            "raw": raw,
            "model": model,
            "seconds": seconds,
            "usage": response.usage.model_dump() if getattr(response, "usage", None) is not None else None,
        }
    )
    return parsed
