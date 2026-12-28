"""Small fake LLM clients shared by new v0.6 tests (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace


def tool_call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def response(content: str | None = None, calls: list | None = None, tokens: int = 10):
    message = SimpleNamespace(content=content, tool_calls=calls or [])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage={"prompt_tokens": tokens, "completion_tokens": tokens, "total_tokens": tokens * 2},
    )


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("fake model ran out of responses")
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script):
        self.completions = FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions)


def answer_script(final: str = "取消率最高的是 12 点，约 11.11%。"):
    """A scripted 3-call run: metric search, one SQL, final answer."""
    return [
        response(calls=[tool_call("c1", "search_metric_guidance", {"query": "哪个小时取消率最高", "top_k": 3})]),
        response(
            calls=[
                tool_call(
                    "c2",
                    "run_sql",
                    {
                        "sql": "SELECT hour, ROUND(AVG(is_cancelled) * 100, 2) AS cancel_rate_pct "
                        "FROM rides GROUP BY hour ORDER BY cancel_rate_pct DESC, hour ASC LIMIT 1"
                    },
                )
            ]
        ),
        response(content=final),
    ]
