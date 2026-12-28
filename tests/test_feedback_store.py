from __future__ import annotations

from feedback_store import add_feedback, feedback_stats


def test_feedback_upsert_and_stats(tmp_path, monkeypatch):
    monkeypatch.setenv("TAXI_FEEDBACK_DB", str(tmp_path / "feedback.db"))
    first = add_feedback("req_test_001", False, "没有回答到我的问题")
    assert first["helpful"] is False
    assert first["comment"] == "没有回答到我的问题"

    second = add_feedback("req_test_001", True, "再看一遍，有用了")
    assert second["helpful"] is True
    assert second["created_at"] == first["created_at"]
    assert second["updated_at"] >= first["updated_at"]

    add_feedback("req_test_002", True)
    stats = feedback_stats()
    assert stats == {
        "total": 2,
        "helpful": 2,
        "unhelpful": 0,
        "helpful_rate": 1.0,
    }
