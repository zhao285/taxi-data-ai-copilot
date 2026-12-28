from __future__ import annotations

from session_store import (
    format_history_for_prompt,
    get_session_turns,
    load_recent_turns,
    save_turn,
)


def test_save_and_load_recent_turns(tmp_path):
    db = tmp_path / "sessions.db"
    for i in range(4):
        save_turn(
            "sess_test",
            f"问题 {i}",
            f"回答 {i}",
            request_id=f"agt_{i}",
            grounded=True,
            knowledge_ids=["doc__01"] if i == 3 else [],
            path=db,
        )
    turns = load_recent_turns("sess_test", limit=2, path=db)
    assert [turn["question"] for turn in turns] == ["问题 2", "问题 3"]
    assert turns[-1]["knowledge_ids"] == ["doc__01"]
    assert len(get_session_turns("sess_test", limit=10, path=db)) == 4
    assert load_recent_turns("unknown", path=db) == []


def test_format_history_for_prompt_is_compact_and_marked(tmp_path):
    db = tmp_path / "sessions.db"
    save_turn("s", "机场整体取消率是多少？", "机场取消率 9.00%。" + "细节" * 500, path=db, grounded=True)
    turns = load_recent_turns("s", path=db)
    block = format_history_for_prompt(turns)
    assert "同一会话最近对话" in block
    assert "机场整体取消率是多少？" in block
    assert "旧数字不是本轮证据" in block
    assert len(block) < 1600
