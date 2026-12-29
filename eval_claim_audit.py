"""Small real-LLM evaluation of sentence-level claim/citation auditing.

It runs 10 representative single-turn cases from the 50-case set and aggregates
the heuristic audit in ``claim_verifier.py``.  This is not an NLI/faithfulness
benchmark: lexical support is only a review flag.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from graph_workflow import run_workflow


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "eval_agent_cases.json"
OUT_JSON = ROOT / "docs" / "eval_claim_audit_v07.json"
OUT_REPORT = ROOT / "docs" / "eval_claim_audit_report_v07.md"
CASE_IDS = ("E01", "B03", "B07", "A05", "C06", "C07", "C08", "D01", "D07", "S03")


def main() -> None:
    cases = {case["id"]: case for case in json.loads(CASES_PATH.read_text(encoding="utf-8"))}
    records: list[dict[str, Any]] = []
    for case_id in CASE_IDS:
        case = cases[case_id]
        result = run_workflow(case["question"], persist=False, memory_turns=0)
        audit = result.get("claim_audit") or {}
        records.append(
            {
                "id": case_id,
                "question": case["question"],
                "answer": result.get("answer"),
                "error": result.get("error"),
                "claim_audit": audit,
                "knowledge_backend": result.get("knowledge_backend"),
                "citations_used": result.get("citations_used", []),
            }
        )
        print(
            case_id,
            "claims", audit.get("claim_count", 0),
            "numeric", audit.get("numeric_claims_supported", 0), "/", audit.get("numeric_claims", 0),
            "cited", audit.get("cited_claims", 0),
            "weak", audit.get("weak_citation_claims", 0),
            "uncited_rec", audit.get("uncited_recommendations", 0),
            "overlap", audit.get("mean_citation_overlap"),
            flush=True,
        )

    audits = [record["claim_audit"] for record in records]
    numeric_claims = sum(int(a.get("numeric_claims") or 0) for a in audits)
    numeric_supported = sum(int(a.get("numeric_claims_supported") or 0) for a in audits)
    overlaps = [
        (a.get("mean_citation_overlap"), a.get("cited_claims") or 0)
        for a in audits
        if a.get("mean_citation_overlap") is not None
    ]
    summary = {
        "cases": len(records),
        "cases_with_answer": sum(1 for record in records if record["answer"]),
        "cases_with_error": sum(1 for record in records if record["error"]),
        "claim_count": sum(int(a.get("claim_count") or 0) for a in audits),
        "numeric_claims": numeric_claims,
        "numeric_claims_supported": numeric_supported,
        "numeric_support_rate": round(numeric_supported / numeric_claims, 4) if numeric_claims else None,
        "cited_claims": sum(int(a.get("cited_claims") or 0) for a in audits),
        "weak_citation_claims": sum(int(a.get("weak_citation_claims") or 0) for a in audits),
        "invalid_citation_claims": sum(int(a.get("invalid_citation_claims") or 0) for a in audits),
        "recommendation_claims": sum(int(a.get("recommendation_claims") or 0) for a in audits),
        "uncited_recommendations": sum(int(a.get("uncited_recommendations") or 0) for a in audits),
        "mean_citation_overlap": (
            round(sum(overlap * count for overlap, count in overlaps) / sum(count for _, count in overlaps), 4)
            if overlaps and sum(count for _, count in overlaps)
            else None
        ),
        "weak_citation_threshold": 0.08,
    }
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "10 selected cases, one real-LLM run; heuristic sentence audit, not an NLI benchmark",
        "summary": summary,
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# v0.7 Claim 级引用/数字核验（真实 LLM 小样本）",
        "",
        f"- 运行时间：{payload['generated_at']}",
        "- 样本：从 50-case 集中选 10 条有代表性的单轮问题（查数 / 对比 / 分析 / 边界 / 安全）；真实 LLM 跑一轮。",
        "- 方法：按句切分回答；含数字句检查数字是否 grounded；有 [K#] 的句子检查引用 id 是否有效、与所引 SOP 的字符 bigram 重合度（阈值 0.08）；无引用建议句单独计数。",
        "- **这是启发式句级审计，不是 NLI 语义证明；低重合只是复核提示，高重合也不保证蕴含。**",
        "",
        "## 汇总",
        "",
        f"- 答案数：{summary['cases_with_answer']}/{summary['cases']}；运行错误：{summary['cases_with_error']}",
        f"- 被审计 claim：{summary['claim_count']} 条",
        f"- 含数字 claim：{summary['numeric_claims']}；数字有据：**{summary['numeric_claims_supported']}/{summary['numeric_claims']}**（{summary['numeric_support_rate']}）",
        f"- 带引用 claim：{summary['cited_claims']}；弱引用：{summary['weak_citation_claims']}；无效引用：{summary['invalid_citation_claims']}",
        f"- 平均引用词面重合：{summary['mean_citation_overlap']}；未标引用的建议句：{summary['uncited_recommendations']}/{summary['recommendation_claims']}",
        "",
        "| ID | 问题 | claim 数 | 数字有据 | 引用 claim | 弱引用 | 未标引用建议 | 平均重合 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        a = record["claim_audit"]
        lines.append(
            f"| {record['id']} | {record['question'][:34]} | {a.get('claim_count', 0)} | "
            f"{a.get('numeric_claims_supported', 0)}/{a.get('numeric_claims', 0)} | {a.get('cited_claims', 0)} | "
            f"{a.get('weak_citation_claims', 0)} | {a.get('uncited_recommendations', 0)} | {a.get('mean_citation_overlap', '—')} |"
        )
    lines += [
        "",
        "## 读法",
        "",
        "- 该审计能发现：数字 claim 未被 SQL 支撑、引用 id 不存在、引用与句子词面关系很弱、建议未标引用。",
        "- 它不能证明“引用语义上支持该建议”；交叉编码器/NLI 人工抽检仍是后续工作。",
        "- 10 条小样本、单次运行；用于检查审计器是否可运行并给下一轮 prompt/引用格式改进提供线索。",
        "",
        "逐条原答案与完整 claim 列表见 `docs/eval_claim_audit_v07.json`。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
