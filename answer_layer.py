"""Turn a SQL result into a concise Chinese answer with a groundedness check.

The SQL-generation step already produced a trustworthy result table. This
module makes a second LLM call that only restates the answer in natural
language. It never adds new facts: numbers in the reply are checked against
numbers that appeared in the question or result table.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import pandas as pd

from generate_sql import SCHEMA, make_client


ROOT = Path(__file__).resolve().parent
PROMPT_FILE = ROOT / "prompts" / "answer_writer_v2.txt"


def clean_answer(text: str) -> str:
    text = text.strip()
    fence = re.fullmatch(r"```(?:text|markdown)?\s*\n?(.*?)\n?```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"^(?:答案|回答|结论|答)\s*[:：]\s*", "", text)
    return text.strip()


def extract_numbers(text: str) -> list[float]:
    """Extract numeric tokens, accepting thousands separators and %."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    found = []
    # Chinese characters count as \w in Python's regex engine, so don't use a
    # word-boundary/lookbehind here: "18点" contains a valid number.
    for match in re.finditer(r"-?\d+(?:\.\d+)?", cleaned):
        try:
            found.append(float(match.group()))
        except ValueError:
            pass
    return found


def _is_allowed_number(value: float, allowed: list[float]) -> bool:
    for target in allowed:
        # Allow harmless display rounding (e.g. 61.08 -> 61.1) but not
        # materially different numbers.
        tolerance = max(0.06, abs(target) * 0.0001)
        # A change of -2.36% is often written as "下降 2.36%".
        if abs(value - target) <= tolerance or abs(abs(value) - abs(target)) <= tolerance:
            return True
    return False


def _strip_date_tokens(text: str) -> str:
    text = re.sub(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*日", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}[-/]\d{1,2}(?!\d)", " ", text)
    return text


def find_ungrounded_numbers(question: str, result: pd.DataFrame, answer: str) -> list[float]:
    allowed = extract_numbers(question)
    numeric_values: list[float] = []
    if not result.empty:
        # Read numeric cells directly: parsing `to_csv()` would confuse CSV
        # delimiters with thousands separators (e.g. "18,447").
        for column in result.columns:
            series = result[column]
            if pd.api.types.is_numeric_dtype(series):
                numeric_values += [float(value) for value in series.dropna().tolist()]
            else:
                allowed += extract_numbers(" ".join(series.dropna().astype(str).tolist()))
        allowed += extract_numbers(" ".join(map(str, result.columns)))
        allowed += numeric_values
        # The answer writer sometimes states a difference between two result
        # values (e.g. 61.08 - 53.31 = 7.77). That is still grounded.
        allowed += [
            abs(a - b)
            for i, a in enumerate(numeric_values)
            for b in numeric_values[i + 1 :]
        ]
    # Tiny ordinals/quantities such as "第1名" are harmless.
    allowed += [float(i) for i in range(11)]
    bad = []
    for value in extract_numbers(_strip_date_tokens(answer)):
        if not _is_allowed_number(value, allowed):
            bad.append(value)
    return sorted(set(bad))


def find_ungrounded_numbers_many(
    question: str,
    results: list[pd.DataFrame],
    answer: str,
    extra_texts: list[str] | None = None,
) -> list[float]:
    """Check an Agent's final answer against *all* SQL result tables.

    The multi-step Agent can run several SELECT queries. A number is allowed
    if it appears in the question or in any returned table (including simple
    pairwise differences between numeric values, e.g. a computed delta).
    """
    allowed = extract_numbers(question)
    # Numbers that appear in retrieval/knowledge context (e.g. the "100" in
    # the formula AVG(is_cancelled)*100) are not data claims; allow them so a
    # quoted metric definition doesn't trigger a false grounding warning.
    for text in extra_texts or []:
        allowed += extract_numbers(text or "")
    numeric_values: list[float] = []
    for result in results:
        if result is None or result.empty:
            continue
        for column in result.columns:
            series = result[column]
            if pd.api.types.is_numeric_dtype(series):
                numeric_values += [float(value) for value in series.dropna().tolist()]
            else:
                allowed += extract_numbers(" ".join(series.dropna().astype(str).tolist()))
        allowed += extract_numbers(" ".join(map(str, result.columns)))
    allowed += numeric_values
    allowed += [
        abs(a - b)
        for i, a in enumerate(numeric_values)
        for b in numeric_values[i + 1 :]
    ]
    # Tiny ordinals/quantities such as "第1名" are harmless.
    allowed += [float(i) for i in range(11)]
    bad = []
    for value in extract_numbers(_strip_date_tokens(answer)):
        if not _is_allowed_number(value, allowed):
            bad.append(value)
    return sorted(set(bad))


def generate_answer(
    question: str,
    sql: str,
    result: pd.DataFrame,
    schema_text: str | None = None,
    max_result_rows: int = 50,
) -> dict:
    """Ask the LLM to phrase the answer; return fields for UI/eval/logging."""
    client, model = make_client()
    system_prompt = (PROMPT_FILE.read_text(encoding="utf-8").strip()
                     + "\n\n【字段说明】\n"
                     + (schema_text if schema_text is not None else SCHEMA))

    if result.empty:
        result_text = "（空结果，0 行）"
    else:
        shown = result.head(max_result_rows)
        result_text = shown.to_csv(index=False)
        if len(result) > max_result_rows:
            result_text = f"（结果共 {len(result)} 行，以下只显示前 {max_result_rows} 行）\n" + result_text

    user_prompt = (
        "用户问题：" + question + "\n\n"
        "已执行的 SQL（仅供参考语义，不要输出给用户）：\n" + sql + "\n\n"
        "查询结果（CSV）：\n" + result_text
    )

    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    seconds = round(time.perf_counter() - started, 2)
    raw = response.choices[0].message.content or ""
    answer = clean_answer(raw)
    bad_numbers = find_ungrounded_numbers(question, result, answer)
    return {
        "answer": answer,
        "raw": raw,
        "model": model,
        "seconds": seconds,
        "usage": response.usage.model_dump() if getattr(response, "usage", None) is not None else {},
        "ungrounded_numbers": bad_numbers,
        "grounded": not bad_numbers,
    }
