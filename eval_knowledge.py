"""Author-built SOP retrieval screening: BGE vector vs character-TF-IDF.

Runs the same 12 queries through both retrieval backends and reports
document-level Top-1, Top-3 and MRR.  These queries were written after the
playbooks, so this is a same-source manual regression set, NOT an independent
benchmark.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import vector_rag


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "eval_knowledge_cases.json"
OUT_JSON = ROOT / "docs" / "eval_knowledge_v06.json"
OUT_REPORT = ROOT / "docs" / "eval_knowledge_report.md"


def evaluate_backend(backend: str) -> dict[str, Any]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    top1 = top3 = 0
    reciprocal = 0.0
    for case in cases:
        hits = vector_rag.search_knowledge(case["query"], top_k=3, backend=backend)
        docs = [hit["doc_id"] for hit in hits]
        acceptable = set(case["acceptable_docs"])
        rank = next((i + 1 for i, doc in enumerate(docs) if doc in acceptable), None)
        top1 += rank == 1
        top3 += bool(rank and rank <= 3)
        reciprocal += (1.0 / rank) if rank else 0.0
        rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "acceptable_docs": sorted(acceptable),
                "hits": [
                    {
                        "citation_id": hit["citation_id"],
                        "doc_id": hit["doc_id"],
                        "title": hit["title"],
                        "heading": hit["heading"],
                        "score": hit["score"],
                    }
                    for hit in hits
                ],
                "rank": rank,
                "top1": rank == 1,
                "top3": bool(rank and rank <= 3),
            }
        )
    n = len(cases)
    return {
        "backend": backend,
        "n": n,
        "top1": top1,
        "top3": top3,
        "top1_rate": round(top1 / n, 4),
        "top3_rate": round(top3 / n, 4),
        "mrr": round(reciprocal / n, 4),
        "rows": rows,
    }


def main() -> None:
    backends = ["dense", "lexical"]
    results = {backend: evaluate_backend(backend) for backend in backends}
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "same-source author-built manual regression set (12 queries); not an independent benchmark",
        "index": vector_rag.index_info(),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    dense, lexical = results["dense"], results["lexical"]
    lines = [
        "# v0.6 SOP 知识库检索评测（BGE 向量 vs TF-IDF）",
        "",
        f"- 运行时间：{payload['generated_at']}",
        "- 语料：5 篇运营 SOP、18 个 chunk；文档级命中（可接受文档集合）。",
        "- **这是作者自建的 12 条同源手工查询，不是独立 benchmark；查询和文档都出自同一人，不能外推到真实用户。**",
        "",
        "| 后端 | Top-1 | Top-3 | MRR |",
        "|---|---|---|---|",
        f"| BGE dense (`BAAI/bge-small-zh-v1.5`) | **{dense['top1']}/{dense['n']}** | **{dense['top3']}/{dense['n']}** | **{dense['mrr']}** |",
        f"| character TF-IDF (lexical fallback) | {lexical['top1']}/{lexical['n']} | {lexical['top3']}/{lexical['n']} | {lexical['mrr']} |",
        "",
        "## 逐条（BGE dense）",
        "",
        "| ID | 查询 | 命中排名 | 命中文档 |",
        "|---|---|---|---|",
    ]
    for row in dense["rows"]:
        hit = row["hits"][0] if row["hits"] else {}
        lines.append(
            f"| {row['id']} | {row['query']} | {'✅ ' + str(row['rank']) if row['rank'] else '❌'} | {hit.get('title', '')} / {hit.get('heading', '')} |"
        )
    lines += [
        "",
        "## 读法",
        "",
        "- 在这组自写查询上，向量检索的 Top-1 比字符 TF-IDF 更稳（尤其对“样本量/成交均价口径”这类换了说法的查询）；TF-IDF 仍能作为离线兜底。",
        "- 这 12 条查询不构成泛化评测；真实效果还要更多独立用户问题。",
        "- 查询向量仍需要 BGE 模型；模型不在缓存时，系统会自动退回 TF-IDF，并在 API 的 `knowledge_backend` 中如实报告 `lexical`。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("n", "top1", "top3", "mrr")} for k, v in results.items()}, ensure_ascii=False, indent=2))
    print(f"saved {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
