"""Retrieval evaluation for the metric-card retriever.

This is a small, hand-labelled regression set over the same 19 colloquial
questions used elsewhere in the project.  It checks whether the first
expected metric card is ranked #1 and whether any acceptable card is in
the top 3.  It is NOT an independent benchmark or a user study.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from metric_retriever import search_metrics


ROOT = Path(__file__).resolve().parent
CASES_FILE = ROOT / "eval_retrieval_cases.json"
RESULT_FILE = ROOT / "docs" / "eval_retrieval_v1.json"
REPORT_FILE = ROOT / "docs" / "eval_retrieval_report.md"


def main() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    records = []
    top1 = 0
    top3 = 0
    reciprocal_ranks = []
    for case in cases:
        expected = case["expected_docs"]
        hits = search_metrics(case["question"], top_k=3)
        ids = [hit["id"] for hit in hits]
        first_expected_rank = next(
            (rank for rank, doc_id in enumerate(ids, start=1) if doc_id in expected),
            None,
        )
        primary_hit = bool(ids and ids[0] == expected[0])
        any_top3 = first_expected_rank is not None
        top1 += int(primary_hit)
        top3 += int(any_top3)
        reciprocal_ranks.append(1.0 / first_expected_rank if first_expected_rank else 0.0)
        record = {
            "id": case["id"],
            "question": case["question"],
            "expected_docs": expected,
            "retrieved": [
                {"id": hit["id"], "score": hit["score"], "base_score": hit.get("base_score")}
                for hit in hits
            ],
            "primary_top1": primary_hit,
            "any_expected_top3": any_top3,
            "first_expected_rank": first_expected_rank,
        }
        records.append(record)
        print(
            f"{case['id']} | top1={ids[0] if ids else None} | "
            f"primary={primary_hit} | top3={any_top3} | "
            f"expected={expected[0]} | retrieved={ids}"
        )

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "method": "TF-IDF char n-grams (2-4) + cosine similarity + small boundary-rule boost",
        "total": len(records),
        "primary_top1": top1,
        "any_expected_top3": top3,
        "mrr_any_expected": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "note": (
            "19 条同源口语化问题的手工回归集，非独立基准；"
            "top1 定义为 expected_docs 的第一项等于检索第 1 名，"
            "top3 定义为任一可接受卡片进入前 3。"
        ),
        "records": records,
    }
    RESULT_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 指标检索评测（v0.4）",
        "",
        f"运行时间：{summary['run_at']}",
        "",
        f"- 方法：{summary['method']}",
        f"- 样本：{summary['total']} 条（与 19 条口语化评测同源，手工标注可接受指标卡）",
        f"- 主指标 Top-1：**{summary['primary_top1']}/{summary['total']}**",
        f"- 任一可接受指标进入 Top-3：**{summary['any_expected_top3']}/{summary['total']}**",
        f"- MRR（首个可接受卡片）：**{summary['mrr_any_expected']}**",
        "",
        "> 说明：这是内部回归集，不是独立基准；检索器用于把指标卡注入 SQL Prompt，"
        "不做任何数据值或答案的检索。",
        "",
        "| ID | 问题 | 期望主指标卡 | Top-3 检索结果 | Top-3 命中 |",
        "|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            "| {id} | {q} | {exp} | {ret} | {hit} |".format(
                id=r["id"],
                q=r["question"].replace("|", "\\|"),
                exp=r["expected_docs"][0],
                ret="<br>".join(f"{x['id']} ({x['score']:.3f})" for x in r["retrieved"]),
                hit="✅" if r["any_expected_top3"] else "❌",
            )
        )
    lines += ["", "口径：Top-1 是否等于主指标卡；Top-3 是否至少命中一张可接受卡。"]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"\nprimary_top1={top1}/{len(records)}  any_expected_top3={top3}/{len(records)}  "
        f"mrr={summary['mrr_any_expected']}"
    )
    print("输出：", RESULT_FILE)
    print("报告：", REPORT_FILE)


if __name__ == "__main__":
    main()
