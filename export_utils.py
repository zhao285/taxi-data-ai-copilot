"""Small helpers for exporting chat answers as Markdown."""

from __future__ import annotations

from typing import Any, Sequence


def messages_to_markdown(messages: Sequence[dict[str, Any]]) -> str:
    """Render the current Streamlit chat history as a portable Markdown file."""
    lines = [
        "# 网约车运营数据分析 Agent · 对话记录",
        "",
        "> 数据为程序生成的模拟网约车数据；数字请以回答中的 SQL/引用和原项目文档为准。",
        "",
    ]
    question_number = 0
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role == "user":
            question_number += 1
            lines += [f"## 问题 {question_number}", "", content, ""]
        elif role == "assistant":
            lines += ["### 回答", "", content, ""]
            followups = message.get("followups") or []
            if followups:
                lines += ["**继续追问**：" + " ｜ ".join(followups), ""]
    if question_number == 0:
        lines.append("（暂无对话）")
    return "\n".join(lines).rstrip() + "\n"
