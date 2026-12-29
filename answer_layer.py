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
        # Allow harmless display rounding (e.g. 61.08 -> 61.1, 55.32 -> 55)
        # but not materially different numbers.
        tolerance = max(0.06, abs(target) * 0.01)
        # A change of -2.36% is often written as "下降 2.36%".
        if abs(value - target) <= tolerance or abs(abs(value) - abs(target)) <= tolerance:
            return True
    return False


_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
    }
)

_APPROX_WORDS = (
    "约", "大约", "大概", "左右", "接近", "超过", "至少", "不到", "以上", "以下",
    "余", "多", "≈", "~", "之间", "上下", "区间", "以内", "不超过",
)


def _normalize_dashes(text: str) -> str:
    return (text or "").translate(_DASH_TRANSLATION)


def _strip_date_tokens(text: str) -> str:
    """Remove date/year tokens before grounding numbers.

    The model often quotes the data window with non-breaking hyphens or
    Chinese units (e.g. ``2026‑01‑01`` / ``2026 年第一季度``).  Those are not
    data claims, so they should not trigger "ungrounded number" warnings.
    """
    text = _normalize_dashes(text)
    text = re.sub(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*日", " ", text)
    # Do not treat decimal slices such as "9.56–9.96" as month/day tokens.
    text = re.sub(r"(?<![\d.])\d{1,2}[-/]\d{1,2}(?![\d.])", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}\s*[-至到]\s*\d{1,2}\s*月", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}\s*日", " ", text)
    text = re.sub(r"(?<!\d)(?:19|20)\d{2}(?!\d)", " ", text)
    # "1600–1800 单" is a positive range, not the negative number -1800.
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " ", text)
    return text


def _derived_numbers(values: list[float], *, context_values: list[float] | None = None) -> list[float]:
    """Candidate derived values (ratio, sum, percent-point step).

    Example: a correct answer may say "晴天订单量约为雨天的 2.6 倍" or
    "合计 305 单"; both are legitimate transformations of returned cells.
    The list only adds transparent arithmetic candidates; it is deliberately
    not a semantic verification.
    """
    unique = sorted({float(v) for v in values if math.isfinite(float(v))})
    all_unique = sorted({*unique, *[float(v) for v in (context_values or []) if math.isfinite(float(v))]})
    derived: set[float] = set()
    for value in unique:
        if value != 0:
            derived.add(100.0 / value)
            derived.add(value / 100.0)
    # Differences may combine a result value with a number from the question
    # (e.g. 50% - 9% = 41 percentage points).
    for index, left in enumerate(all_unique):
        for right in all_unique[index + 1 :]:
            derived.add(abs(left - right))
    # Sums/ratios only from actual SQL result values, not from every number
    # mentioned in SOP text (avoids accidental matches like (30+9)/2=19.5).
    for index, left in enumerate(unique):
        for right in unique[index + 1 :]:
            derived.add(left + right)
            if right:
                derived.add(left / right)
            if left:
                derived.add(right / left)
    return list(derived)


def _has_approximate_context(text: str, value: float) -> bool:
    normalized = _normalize_dashes(text)
    for match in re.finditer(r"-?\d+(?:\.\d+)?", normalized):
        if abs(float(match.group()) - value) > 0.06:
            continue
        window = normalized[max(0, match.start() - 10) : match.end() + 10]
        if any(word in window for word in _APPROX_WORDS):
            return True
    return False


def _subset_sum_matches(value: float, candidates: list[float]) -> bool:
    """Allow small displayed sums, e.g. 130 + 125 + 50 = 305."""
    unique = sorted({round(abs(float(n)), 4) for n in candidates if abs(float(n)) > 0})[:120]
    tolerance = max(0.06, abs(value) * 0.0001)
    pair_sums = {round(unique[i] + unique[j], 4) for i in range(len(unique)) for j in range(i + 1, len(unique))}
    if any(abs(total - value) <= tolerance for total in pair_sums):
        return True
    for left in unique:
        if any(abs(left + total - value) <= tolerance for total in pair_sums):
            return True
    return False


def _find_ungrounded_numbers(
    question: str,
    results: list,
    answer: str,
    extra_texts: list[str] | None = None,
) -> list[float]:
    allowed = extract_numbers(_strip_date_tokens(question))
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
    allowed += _derived_numbers(numeric_values, context_values=allowed)
    allowed += [float(i) for i in range(11)]

    stripped_answer = _strip_date_tokens(answer)
    answer_numbers = extract_numbers(stripped_answer)
    # A flagged total can be the sum of several numbers quoted earlier in the
    # same answer (e.g. three car-type order counts adding up to a total).
    allowed_answer_numbers = [n for n in answer_numbers if _is_allowed_number(n, allowed)]
    sum_pool = allowed_answer_numbers + list(numeric_values)

    bad = []
    for value in answer_numbers:
        if _is_allowed_number(value, allowed):
            continue
        if _has_approximate_context(answer, value) and any(
            abs(value - target) <= max(0.5, abs(target) * 0.05) for target in allowed
        ):
            # "380 单左右" / "200 单以上" are rounded quantities, not invented facts.
            continue
        if _subset_sum_matches(value, sum_pool):
            continue
        bad.append(value)
    return sorted(set(bad))


def find_ungrounded_numbers(question: str, result: pd.DataFrame, answer: str) -> list[float]:
    return _find_ungrounded_numbers(question, [result], answer)


def find_ungrounded_numbers_many(
    question: str,
    results: list[pd.DataFrame],
    answer: str,
    extra_texts: list[str] | None = None,
) -> list[float]:
    """Check an Agent's final answer against *all* SQL result tables."""
    return _find_ungrounded_numbers(question, results, answer, extra_texts=extra_texts)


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
