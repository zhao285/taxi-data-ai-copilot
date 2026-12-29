from __future__ import annotations

import pytest

from question_library import (
    ALL_QUESTIONS,
    QUESTION_COUNT,
    QUESTION_GROUPS,
    find_group,
    get_group,
    suggest_followups,
)


def test_question_bank_is_large_unique_and_grouped():
    assert QUESTION_COUNT == len(ALL_QUESTIONS) == 42
    assert len(QUESTION_GROUPS) == 8
    assert len(set(ALL_QUESTIONS)) == QUESTION_COUNT
    for group in QUESTION_GROUPS:
        assert len(group.questions) >= 4
        assert all(question.strip() for question in group.questions)
        assert group.description.strip()


def test_every_curated_question_has_three_unique_in_bank_followups():
    for group in QUESTION_GROUPS:
        for question in group.questions:
            followups = suggest_followups(question)
            assert len(followups) == 3
            assert len(set(followups)) == 3
            assert question not in followups
            assert set(followups) <= set(ALL_QUESTIONS)


def test_followups_change_with_question_context():
    airport = suggest_followups("机场订单的取消率是多少？")
    assert all("机场" in question for question in airport)

    trend = suggest_followups("最近订单变少了吗？")
    assert any("最近 7 天" in question or "前 7 天" in question for question in trend)

    snow = suggest_followups("下雪天取消率是多少？")
    assert any(("雪" in question or "结冰" in question or "雨" in question) for question in snow)


def test_unknown_question_uses_fallback_and_is_not_repeated():
    question = "完全不在问题库里的临时问题"
    followups = suggest_followups(question)
    assert len(followups) == 3
    assert question not in followups
    assert set(followups) <= set(ALL_QUESTIONS)


def test_answer_context_can_trigger_entity_driven_followups():
    question = "帮我看看整体情况"
    plain = suggest_followups(question)
    contextual = suggest_followups(
        question,
        {"answer": "整体取消率最高的是机场，晚高峰特惠车最突出。"},
    )
    assert contextual != plain
    assert any("机场" in item for item in contextual)


def test_limit_and_group_lookup():
    question = "机场订单的取消率是多少？"
    assert len(suggest_followups(question, limit=2)) == 2
    assert suggest_followups(question, limit=0) == []
    assert find_group(question).key == "region_car"
    assert find_group("不在库里的问题") is None
    assert get_group("overview").title == "运营总览"
    with pytest.raises(KeyError):
        get_group("no-such-group")
