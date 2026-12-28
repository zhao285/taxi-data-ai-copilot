"""v0.2 口语化助手：可以先澄清，也可以生成 SQL。

- 模型输出两种格式之一：`SQL: ...` 或 `CLARIFY: ...`
- SQL 继续复用 v0.1 的只读执行与安全检查
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from generate_sql import SCHEMA, extract_sql, make_client
from metric_retriever import (
    build_metric_context,
    format_metric_context,
    retrieval_metadata,
    search_metrics,
)


ROOT = Path(__file__).resolve().parent
PROMPT_FILE = ROOT / "prompts" / "sql_assistant_v2.txt"


def load_system_prompt(
    question: str | None = None,
    top_k: int = 3,
    metric_context: str | None = None,
) -> str:
    """Load the v0.2 prompt and optionally append retrieved metric context.

    ``question`` is optional so older callers (for example a notebook that
    only wants the base prompt) keep working.  The retrieval block contains
    only definitions/guardrails; it never contains query results.
    """
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip() + "\n\n" + SCHEMA
    if metric_context is None and question:
        metric_context, _ = build_metric_context(question, top_k=top_k)
    if metric_context:
        prompt += (
            "\n\n【检索到的指标口径与边界】\n"
            "以下内容由本地 TF-IDF 指标卡检索器按问题召回，只作为口径提醒，"
            "不能替代实际 SQL 查询结果；如与用户问题无关请忽略。\n"
            "检索卡不改变原问题的问法：若问题要求“差值/最高/最少/排名/哪个更多”，"
            "SQL 应直接返回最终结果，不要退化为完整的分组明细。\n"
            + metric_context
        )
    return prompt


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


def ask_v2(question: str, top_k: int = 3) -> dict:
    """调用 LLM 并解析 v0.2 回复；返回包含耗时、usage 和原始输出的字典。"""
    client, model = make_client()
    hits = search_metrics(question, top_k=top_k)
    metric_context = format_metric_context(hits)
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": load_system_prompt(
                    question, top_k=top_k, metric_context=metric_context
                ),
            },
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
            "retrieval": retrieval_metadata(hits),
        }
    )
    return parsed
