from __future__ import annotations

from pathlib import Path

import user_test_schema as uts
import user_test_store as ut


def _configure_temp(tmp_path: Path) -> None:
    ut.DB_FILE = tmp_path / "user_test.db"
    ut.ADMIN_KEY_FILE = tmp_path / "admin_key.txt"
    ut.init_db()


def test_create_participant_sequence_and_background(tmp_path):
    _configure_temp(tmp_path)
    p1 = ut.create_participant("sess_a", {"identity": "本科生", "experience": "有"})
    p2 = ut.create_participant("sess_b", {"identity": "研究生"})
    assert (p1, p2) == ("P001", "P002")
    loaded = ut.get_participant(p1)
    assert loaded["background"]["identity"] == "本科生"
    assert loaded["background"]["experience"] == "有"

    ut.log_event(p1, "view_opened", {"view": "运营总览"})
    all_data = ut.load_all()
    assert len(all_data["participants"]) == 2
    assert all_data["events"][0]["event"] == "view_opened"
    assert all_data["events"][0]["payload"] == {"view": "运营总览"}


def test_save_response_marks_completed_and_overwrites_same_participant(tmp_path):
    _configure_temp(tmp_path)
    pid = ut.create_participant("sess_a", {"identity": "本科生"})
    ut.save_response(pid, {"nps": 8, "likert": {"trust": 4}})
    first = ut.load_all()
    assert first["participants"][0]["status"] == "completed"
    assert first["responses"][0]["data"]["nps"] == 8

    ut.save_response(pid, {"nps": 9, "likert": {"trust": 5}})
    second = ut.load_all()
    assert len(second["responses"]) == 1
    assert second["responses"][0]["data"]["nps"] == 9
    assert second["responses"][0]["data"]["likert"]["trust"] == 5


def test_admin_key_is_created_once_and_reused(tmp_path):
    _configure_temp(tmp_path)
    assert not ut.ADMIN_KEY_FILE.exists()
    key1 = ut.get_admin_key()
    key2 = ut.get_admin_key()
    assert key1 == key2
    assert key1.startswith("ut-")
    assert ut.ADMIN_KEY_FILE.read_text(encoding="utf-8").strip() == key1


def test_schema_scoring_keys_are_valid():
    keys = [item["key"] for item in uts.COMPREHENSION_ITEMS]
    assert len(keys) == len(set(keys)) == 4
    for item in uts.COMPREHENSION_ITEMS:
        assert 0 <= item["correct"] < len(item["options"])
        assert 0 <= item["unsure"] < len(item["options"])
        assert item["correct"] != item["unsure"]
    assert [key for key, _ in uts.LIKERT_ITEMS] == [
        "usability", "clarity", "trust", "explainability", "usefulness", "adoption", "recommend"
    ]
