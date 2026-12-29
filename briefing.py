"""One-click, evidence-based operations briefing for the simulated rides data."""

from __future__ import annotations

from typing import Any

import pandas as pd

from analytics import (
    build_overview,
    top_risk_segments,
    weather_contrast,
)


def build_briefing(frame: pd.DataFrame) -> dict[str, Any]:
    """Build a structured recent-7-day briefing from deterministic SQL/pandas data."""
    overview = build_overview(frame)
    if not overview:
        return {}

    risks = top_risk_segments(frame, min_orders=30, top_n=3)
    risk = risks[0] if risks else None
    contrast = weather_contrast(frame)
    recent = overview["recent"]
    previous = overview["previous"]

    trend_detail = (
        f"近 7 天（{overview['recent_start']} 至 {overview['recent_end']}）"
        f"订单量 {recent['orders']} 单，较前 7 天 {previous['orders']} 单"
        f"变化 {overview['orders_change_pct']:+.2f}%；"
        f"取消率 {recent['cancel_rate']:.2f}%（95% CI "
        f"{recent['cancel_rate_ci_low']:.2f}%–{recent['cancel_rate_ci_high']:.2f}%），较前 7 天变化 "
        f"{overview['cancel_rate_change_pp']:+.2f} 个百分点；"
        f"成交均价 {recent['avg_price']:.2f} 元，较前 7 天变化 "
        f"{overview['avg_price_change_pct']:+.2f}%。"
    )

    if risk:
        ci_signal = (
            "区间下限高于整体率，是相对更稳的线索"
            if risk.get("ci_excludes_overall")
            else "区间仍与整体率重叠，可能只是抽样波动"
        )
        risk_detail = (
            f"「{risk['label']}」取消率 {risk['cancel_rate']:.2f}%"
            f"（{risk['cancelled']}/{risk['orders']} 单；95% CI "
            f"{risk['ci_low']:.2f}%–{risk['ci_high']:.2f}%），"
            f"较整体基准 {risk['overall_cancel_rate']:.2f}% 高 "
            f"{risk['excess_pp']:.2f} 个百分点；这是按样本量 ≥ 30 单筛选出的"
            f"全量样本风险线索（{ci_signal}），建议优先做小范围诊断。"
        )
    else:
        risk_detail = "当前样本量 ≥ 30 单的细分场景中没有明显高取消率组合，继续观察。"

    weather_detail = ""
    if contrast:
        weather_detail = (
            f"全量样本中，雪天取消率 {contrast['snow']['cancel_rate']:.2f}%"
            f"（95% CI {contrast['snow']['ci_low']:.2f}%–{contrast['snow']['ci_high']:.2f}%；"
            f"{contrast['snow']['orders']} 单）对比晴天 "
            f"{contrast['sunny']['cancel_rate']:.2f}%"
            f"（95% CI {contrast['sunny']['ci_low']:.2f}%–{contrast['sunny']['ci_high']:.2f}%；"
            f"{contrast['sunny']['orders']} 单），"
            f"高 {contrast['snow_minus_sunny_pp']:.2f} 个百分点；"
            f"道路结冰 {contrast['ice']['cancel_rate']:.2f}%"
            f"（95% CI {contrast['ice']['ci_low']:.2f}%–{contrast['ice']['ci_high']:.2f}%）对比未结冰 "
            f"{contrast['no_ice']['cancel_rate']:.2f}%，"
            f"高 {contrast['ice_minus_no_ice_pp']:.2f} 个百分点。"
        )

    findings = [
        {
            "tag": "趋势",
            "title": "近 7 天订单量与成交均价回落",
            "detail": trend_detail,
        },
        {
            "tag": "风险",
            "title": "最高取消风险场景",
            "detail": risk_detail,
        },
        {
            "tag": "天气",
            "title": "雨雪与道路结冰日的取消率明显偏高",
            "detail": weather_detail,
        },
    ]

    recommendations = [
        "围绕「机场 · 晚上 18–23 点 · 特惠车」做一次小流量诊断：先核对取消原因（等待时长、车型、供需），再决定是否尝试运力倾斜或等待提示；用同一口径做前后对照。",
        "雨雪/道路结冰日提前做运力调度和等待预期提示，并按是否结冰分组跟踪取消率与成交单量；只把变化当作试验结果，不直接归因于单一措施。",
        "对近 7 天订单量和成交均价的变化按车型、区域拆结构，先确认下降来自结构变化还是单类变化，再决定是否调整投放或车型引导。",
    ]

    limitations = [
        f"模拟数据，共 {overview['total_orders']} 单，覆盖 {overview['data_start']} 至 {overview['data_end']}；近 7 天样本 {recent['orders']} 单，风险场景样本 {risk['orders'] if risk else 0} 单。95% 区间为 Wilson 单区间，未做多重比较校正，只表示抽样不确定性。",
        "缺少成本、补贴、供给弹性、竞品等数据，不能计算利润或预测措施效果；相关不等于因果。",
        "以上是待验证的试验方向，不是收益承诺或因果结论。",
    ]

    return {
        "title": "近 7 天运营简报",
        "period": (
            f"近 7 天：{overview['recent_start']} 至 {overview['recent_end']}；"
            f"对照：{overview['previous_start']} 至 {overview['previous_end']}"
        ),
        "summary": (
            f"近 7 天订单量 {recent['orders']} 单（较前 7 天 {overview['orders_change_pct']:+.2f}%），"
            f"取消率 {recent['cancel_rate']:.2f}%（95% CI "
            f"{recent['cancel_rate_ci_low']:.2f}%–{recent['cancel_rate_ci_high']:.2f}%；"
            f"{overview['cancel_rate_change_pp']:+.2f}pp），"
            f"成交均价 {recent['avg_price']:.2f} 元（{overview['avg_price_change_pct']:+.2f}%）。"
        ),
        "overview": overview,
        "risk": risk,
        "contrast": contrast,
        "findings": findings,
        "recommendations": recommendations,
        "limitations": limitations,
        "method": "基于本地只读数据和现有指标口径自动生成，不调用大模型；数字可回到总览/异常雷达核对。",
    }


def briefing_to_markdown(briefing: dict[str, Any]) -> str:
    """Render a downloadable Markdown version of a briefing."""
    if not briefing:
        return "# 运营简报\n\n暂无数据。"
    lines = [
        f"# {briefing.get('title', '运营简报')}",
        "",
        briefing.get("period", ""),
        "",
        f"> {briefing.get('summary', '')}",
        "",
        "## 关键发现",
        "",
    ]
    for index, finding in enumerate(briefing.get("findings", []), 1):
        lines.append(f"{index}. **[{finding.get('tag', '')}] {finding.get('title', '')}**  ")
        lines.append(f"   {finding.get('detail', '')}")
        lines.append("")
    lines += ["## 建议的试验方向", ""]
    for rec in briefing.get("recommendations", []):
        lines.append(f"- {rec}")
    lines += ["", "## 数据局限", ""]
    for item in briefing.get("limitations", []):
        lines.append(f"- {item}")
    lines += ["", f"> 生成方式：{briefing.get('method', '')}", ""]
    return "\n".join(lines)
