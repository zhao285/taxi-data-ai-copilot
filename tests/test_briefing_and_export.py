from __future__ import annotations

from analytics import load_rides
from briefing import briefing_to_markdown, build_briefing
from export_utils import messages_to_markdown


def test_briefing_is_evidence_based_and_has_sections():
    briefing = build_briefing(load_rides())
    assert briefing["title"] == "近 7 天运营简报"
    assert len(briefing["findings"]) == 3
    assert len(briefing["recommendations"]) == 3
    assert len(briefing["limitations"]) == 3
    assert "17.11%" in briefing["findings"][1]["detail"]
    assert "不调用大模型" in briefing["method"]
    assert any("不是收益承诺" in item for item in briefing["limitations"])

    markdown = briefing_to_markdown(briefing)
    assert "# 近 7 天运营简报" in markdown
    assert "## 关键发现" in markdown
    assert "## 建议的试验方向" in markdown
    assert "## 数据局限" in markdown


def test_conversation_export_contains_questions_answers_and_followups():
    messages = [
        {"role": "user", "content": "机场订单的取消率是多少？"},
        {
            "role": "assistant",
            "content": "机场订单的取消率是 9.00%。",
            "followups": ["机场快车的取消率是多少？", "下雪天取消率是多少？"],
        },
        {"role": "user", "content": "那快车呢？"},
        {"role": "assistant", "content": "机场快车取消率是 5.68%。"},
    ]
    markdown = messages_to_markdown(messages)
    assert "## 问题 1" in markdown
    assert "机场订单的取消率是多少？" in markdown
    assert "### 回答" in markdown
    assert "**继续追问**" in markdown
    assert "那快车呢？" in markdown
    assert "机场快车取消率是 5.68%。" in markdown
