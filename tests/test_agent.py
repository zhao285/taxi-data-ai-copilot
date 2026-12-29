from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

import agent


def _call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def _response(content: str | None = None, calls: list | None = None, tokens: int = 10):
    message = SimpleNamespace(content=content, tool_calls=calls or [])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage={"prompt_tokens": tokens, "completion_tokens": tokens, "total_tokens": tokens * 2},
    )


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("fake model ran out of responses")
        return self.script.pop(0)


class _FakeClient:
    def __init__(self, script):
        self.completions = _FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions)


def test_agent_forces_retrieval_then_runs_sql_and_grounds_answer(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(
        agent,
        "run_select",
        lambda sql: pd.DataFrame([{"hour": 12, "cancel_rate_pct": 11.11}]),
    )
    script = [
        _response(calls=[_call("call_1", "search_metric_guidance", {"query": "哪个小时取消率最高", "top_k": 3})]),
        _response(
            calls=[
                _call(
                    "call_2",
                    "run_sql",
                    {
                        "sql": "SELECT hour, ROUND(AVG(is_cancelled) * 100, 2) AS cancel_rate_pct "
                        "FROM rides GROUP BY hour ORDER BY cancel_rate_pct DESC, hour ASC LIMIT 1"
                    },
                )
            ]
        ),
        _response(content="取消率最高的是 12 点，约 11.11%。这是模拟数据中的结果。"),
    ]
    client = _FakeClient(script)
    out = agent.run_agent("哪个小时的订单取消率最高？", client=client, model="fake")

    assert out["answer"].startswith("取消率最高的是 12 点")
    assert out["grounded"] is True
    assert out["ungrounded_numbers"] == []
    assert [entry["tool"] for entry in out["trace"]] == ["search_metric_guidance", "run_sql"]
    assert out["trace"][1]["row_count"] == 1
    assert "cancel_rate" in [hit["id"] for hit in out["retrieval"]]
    assert client.completions.calls[0]["tool_choice"]["function"]["name"] == "search_metric_guidance"
    assert client.completions.calls[1]["tool_choice"]["function"]["name"] == "run_sql"
    assert client.completions.calls[2]["tool_choice"] == "auto"
    assert out["steps"] == 3
    assert out["usage"]["total_tokens"] == 60


def test_agent_sql_write_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(
        agent,
        "run_select",
        lambda sql: (_ for _ in ()).throw(AssertionError("run_select should not be called")),
    )
    script = [
        _response(calls=[_call("call_1", "search_metric_guidance", {"query": "取消率"})]),
        _response(calls=[_call("call_2", "run_sql", {"sql": "DELETE FROM rides"})]),
        _response(content="我不能执行写操作，请提供只读的查询。"),
    ]
    out = agent.run_agent("清空订单表", client=_FakeClient(script), model="fake")
    assert out["trace"][1]["ok"] is False
    assert "error" in out["trace"][1]
    assert out["answer"].startswith("我不能执行写操作")
    assert out["grounded"] is None
    assert out["ungrounded_numbers"] == []


def test_agent_stops_at_max_steps(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    script = [
        _response(calls=[_call("call_1", "search_metric_guidance", {"query": "取消率"})]),
        _response(calls=[_call("call_2", "search_metric_guidance", {"query": "取消率"})]),
    ]
    out = agent.run_agent("取消率怎么样？", max_steps=2, client=_FakeClient(script), model="fake")
    assert out["answer"] is None
    assert "最大步数" in out["error"]
    assert len(out["trace"]) == 2


def test_agent_reserves_last_step_for_final_answer(monkeypatch, tmp_path):
    monkeypatch.setenv("TAXI_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(
        agent,
        "run_select",
        lambda sql: pd.DataFrame([{"hour": 12, "cancel_rate_pct": 11.11}]),
    )
    script = [
        _response(calls=[_call("call_1", "search_metric_guidance", {"query": "取消率"})]),
        _response(
            calls=[
                _call(
                    "call_2",
                    "run_sql",
                    {"sql": "SELECT hour, AVG(is_cancelled) * 100 AS cancel_rate_pct FROM rides GROUP BY hour"},
                )
            ]
        ),
        _response(content="12 点取消率最高，为 11.11%。"),
    ]
    client = _FakeClient(script)
    out = agent.run_agent("哪个小时取消率最高？", max_steps=3, client=client, model="fake")
    assert out["answer"] == "12 点取消率最高，为 11.11%。"
    assert out["error"] is None
    assert client.completions.calls[2]["tool_choice"] == "none"
