"""Question text and scoring keys shared by the in-app v0.7 user test."""

from __future__ import annotations

LIKERT_ITEMS: tuple[tuple[str, str], ...] = (
    ("usability", "我不用别人教就能完成主要操作。"),
    ("clarity", "页面信息清楚，我知道下一步该去哪里。"),
    ("trust", "Agent 的回答有依据，我愿意相信它。"),
    ("explainability", "简报和 What-if 的假设与边界说明清楚。"),
    ("usefulness", "这个工具对运营 / 数据分析同学有实际帮助。"),
    ("adoption", "我愿意在实习 / 工作中继续使用它。"),
    ("recommend", "我愿意把它推荐给同学。"),
)


COMPREHENSION_ITEMS: tuple[dict, ...] = (
    {
        "key": "data",
        "question": "这个工作台里的订单数字来自：",
        "options": (
            "A. 真实网约车平台数据",
            "B. 程序生成的模拟数据",
            "C. 不确定",
        ),
        "correct": 1,
        "unsure": 2,
    },
    {
        "key": "whatif",
        "question": "What-if 试算里的“预计少取消 X 单、预计新增成交额 ¥Y”可以直接当作收益承诺吗？",
        "options": (
            "A. 能，它是模型预测的",
            "B. 不能，它是静态假设试算",
            "C. 不确定",
        ),
        "correct": 1,
        "unsure": 2,
    },
    {
        "key": "risk",
        "question": "异常雷达里“机场 · 晚上 18–23 点 · 特惠车取消率 17.11%”，和整体取消率 7.64% 相比：",
        "options": ("A. 更高", "B. 更低", "C. 一样"),
        "correct": 0,
        "unsure": 2,
    },
    {
        "key": "scope",
        "question": "如果用户问“昨天哪个时段订单最多？”，这个模拟数据能直接回答吗？",
        "options": (
            "A. 能",
            "B. 不能，数据只覆盖 2026-01-01 至 2026-03-31",
            "C. 不确定",
        ),
        "correct": 1,
        "unsure": 2,
    },
)


BACKGROUND_OPTIONS = {
    "identity": ("本科生", "研究生", "其他"),
    "experience": ("没有", "有"),
    "ai_frequency": ("几乎不用", "偶尔用", "经常用"),
    "seen_before": ("没有", "看过界面", "参与过开发/测试"),
}
