from __future__ import annotations

import pandas as pd

import agent
from tests.helpers import FakeClient, answer_script, response


KNOWLEDGE = [
    {
        "citation_id": "K1",
        "title": "取消率诊断 SOP",
        "heading": "标准排查顺序",
        "text": "先给整体取消率与总订单量，再按天气/道路结冰、区域、时段、车型做单维拆分，最后做交叉定位。",
    }
]
ORIGINAL = "12 点取消率最高，为 11.11%。建议先按区域、时段、车型拆分，再做交叉定位。"
REPAIRED = "12 点取消率最高，为 11.11%。建议先按区域、时段、车型拆分，再做交叉定位 [K1]。"


def _run(monkeypatch, repair_text: str):
    monkeypatch.setattr(
        agent,
        "run_select",
        lambda sql: pd.DataFrame([{"hour": 12, "cancel_rate_pct": 11.11}]),
    )
    client = FakeClient(answer_script(ORIGINAL) + [response(content=repair_text, tokens=20)])
    out = agent.run_agent(
        "哪个小时取消率最高？",
        client=client,
        model="fake",
        knowledge_hits=KNOWLEDGE,
    )
    return out, client


def test_citation_repair_adds_missing_sentence_citations(monkeypatch):
    out, client = _run(monkeypatch, REPAIRED)
    assert out["answer"] == REPAIRED
    assert out["claim_audit"]["uncited_recommendations"] == 0
    assert out["citation_repair"]["attempted"] is True
    assert out["citation_repair"]["accepted"] is True
    assert "K1" in out["citations_used"]
    assert len(client.completions.calls) == 4


def test_citation_repair_is_rejected_if_it_adds_invalid_citations(monkeypatch):
    bad = REPAIRED.replace("[K1]", "[K9]")
    out, client = _run(monkeypatch, bad)
    assert out["answer"] == ORIGINAL
    assert out["citation_repair"]["attempted"] is True
    assert out["citation_repair"]["accepted"] is False
    assert "K9" not in out["citations_used"]
    assert len(client.completions.calls) == 4
