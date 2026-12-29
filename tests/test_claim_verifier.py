from __future__ import annotations

import json

import pandas as pd

from claim_verifier import audit_claims


FRAMES = [pd.DataFrame([{"orders": 522, "cancelled": 47, "cancel_rate": 9.0}])]
KNOWLEDGE = [
    {
        "citation_id": "K1",
        "title": "取消率诊断 SOP",
        "heading": "小样本与对照规则",
        "text": "通常把订单量少于 30 单的分组视为小样本线索，不能单独作为结论。",
    }
]


def test_claim_audit_counts_supported_numeric_claims():
    audit = audit_claims(
        "机场取消率为 9.00%（47/522 单）。",
        FRAMES,
        KNOWLEDGE,
        question="机场取消率是多少？",
    )
    assert audit["claim_count"] == 1
    assert audit["numeric_claims"] == 1
    assert audit["numeric_claims_supported"] == 1
    assert audit["numeric_support_rate"] == 1.0
    assert audit["ungrounded_numeric_claims"] == []
    assert audit["claims"][0]["supported"] is True


def test_claim_audit_flags_ungrounded_numeric_claim():
    audit = audit_claims("机场取消率为 19.35%。", FRAMES, KNOWLEDGE, question="机场取消率是多少？")
    assert audit["numeric_claims"] == 1
    assert audit["numeric_claims_supported"] == 0
    assert audit["ungrounded_numeric_claims"][0]["numbers"] == [19.35]
    assert audit["claims"][0]["supported"] is False


def test_claim_audit_checks_citation_overlap_and_invalid_ids():
    audit = audit_claims(
        "样本量偏小时不能单独下结论[K1]。\n可以按口径做对照[K9]。",
        FRAMES,
        KNOWLEDGE,
        question="样本量小怎么办？",
    )
    assert audit["cited_claims"] == 2
    assert audit["invalid_citation_claims"] == 1
    assert audit["weak_citation_claims"] == 0
    assert audit["claims"][0]["citations"] == ["K1"]
    assert audit["claims"][0]["supported"] is True
    assert audit["claims"][1]["invalid_citations"] == ["K9"]
    assert audit["claims"][1]["supported"] is False


def test_claim_audit_counts_uncited_recommendation_and_serializes():
    audit = audit_claims(
        "建议先做小范围试验，观察取消率变化。",
        FRAMES,
        KNOWLEDGE,
        question="怎么办？",
    )
    assert audit["recommendation_claims"] == 1
    assert audit["uncited_recommendations"] == 1
    assert audit["claims"][0]["supported"] is False
    assert json.loads(json.dumps(audit, ensure_ascii=False))


def test_recommendation_denominator_includes_cited_recommendations():
    audit = audit_claims(
        "建议先做小范围试验，观察取消率变化[K1]。\n建议先看样本量。",
        FRAMES,
        KNOWLEDGE,
        question="怎么办？",
    )
    assert audit["recommendation_claims"] == 2
    assert audit["uncited_recommendations"] == 1
