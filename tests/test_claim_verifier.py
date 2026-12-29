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


def test_citation_after_sentence_punctuation_stays_with_the_claim():
    audit = audit_claims(
        "建议先做小范围试验，观察取消率变化。[K1]\n"
        "建议先看样本量。[K1][K1]",
        FRAMES,
        KNOWLEDGE,
        question="怎么办？",
    )
    assert audit["recommendation_claims"] == 2
    assert audit["uncited_recommendations"] == 0
    assert all(claim["citations"] == ["K1"] for claim in audit["claims"])


def test_headings_questions_and_descriptive_contrast_are_not_recommendations():
    audit = audit_claims(
        "**限制与下一步试验方向**\n需要我继续按区域拆分吗？\n"
        "我在同场景下做了对照：非机场快车取消率是 8.20%。\n"
        "作为对照，10–15 的取消率仅为 5.11%。\n"
        "以下是可以提供的数据诊断。\n"
        "数据中没有“全职更稳定、更值得倾斜”的信号。\n"
        "建议先按区域拆分，再做交叉定位[K1]。",
        FRAMES,
        KNOWLEDGE,
        question="下一步怎么办？",
    )
    assert audit["recommendation_claims"] == 1
    assert audit["uncited_recommendations"] == 0
    assert all("限制与下一步" not in claim["text"] for claim in audit["claims"])
    assert all("需要我继续" not in claim["text"] for claim in audit["claims"])
