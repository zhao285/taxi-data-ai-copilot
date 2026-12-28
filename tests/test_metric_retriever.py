from __future__ import annotations

import json
from pathlib import Path

from assistant_v2 import load_system_prompt
from metric_retriever import (
    build_metric_context,
    load_metric_cards,
    search_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def test_metric_cards_are_well_formed():
    cards = load_metric_cards()
    assert len(cards) == 15
    assert len({c["id"] for c in cards}) == len(cards)
    assert all(c["definition"] and c["caveats"] for c in cards)


def test_boundary_query_prioritises_data_scope():
    hits = search_metrics("昨天哪个时段订单最多？", top_k=3)
    assert hits[0]["id"] == "data_scope"


def test_metric_context_is_injected_into_prompt():
    context, hits = build_metric_context("下雪天取消率是多少？", top_k=3)
    assert hits[0]["id"] == "cancel_rate"
    assert "取消率" in context
    prompt = load_system_prompt("下雪天取消率是多少？", top_k=3)
    assert "【检索到的指标口径与边界】" in prompt
    assert "cancel_rate" in prompt


def test_top3_regression_on_hand_labelled_cases():
    cases = json.loads((ROOT / "eval_retrieval_cases.json").read_text(encoding="utf-8"))
    misses = []
    for case in cases:
        got = {hit["id"] for hit in search_metrics(case["question"], top_k=3)}
        if not got.intersection(case["expected_docs"]):
            misses.append(case["id"])
    assert misses == []
