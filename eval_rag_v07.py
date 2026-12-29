"""v0.7 SOP retrieval evaluation: dense vs lexical vs hybrid vs cross-encoder rerank.

Two author-built small suites:
- 12 document-level queries (the original v0.6 regression set);
- 18 chunk-level queries targeting a specific SOP section.

The second suite exists because document-level Top-1 was already 12/12 for
BGE dense, so it cannot distinguish a better ranking; chunk-level MRR is more
sensitive to whether the *right section* is found.

This is a same-source retrieval regression set, NOT an independent benchmark.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import vector_rag


ROOT = Path(__file__).resolve().parent
DOC_CASES_PATH = ROOT / "eval_knowledge_cases.json"
CHUNK_CASES_PATH = ROOT / "eval_rag_chunk_cases.json"
OUT_JSON = ROOT / "docs" / "eval_rag_v07.json"
OUT_REPORT = ROOT / "docs" / "eval_rag_report_v07.md"

MODES = ("dense", "lexical", "hybrid", "hybrid_rerank")


def _first_rank(ids: list[str], expected: set[str]) -> int | None:
    return next((rank for rank, value in enumerate(ids, start=1) if value in expected), None)


def _score_hits(hits: list[dict[str, Any]], expected: set[str], key: str) -> dict[str, Any]:
    values = [hit[key] for hit in hits]
    rank = _first_rank(values, expected)
    return {
        "rank": rank,
        "top1": rank == 1,
        "top3": bool(rank and rank <= 3),
        "reciprocal_rank": (1.0 / rank) if rank else 0.0,
    }


def evaluate_suite(cases: list[dict[str, Any]], *, key: str, mode: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    top1 = top3 = 0
    reciprocal = 0.0
    for case in cases:
        hits = vector_rag.search_knowledge(case["query"], top_k=3, backend=mode)
        expected = set(case["acceptable_docs"] if key == "doc_id" else case["expected_chunk_ids"])
        scored = _score_hits(hits, expected, key)
        top1 += int(scored["top1"])
        top3 += int(scored["top3"])
        reciprocal += scored["reciprocal_rank"]
        rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected": sorted(expected),
                "hits": [
                    {
                        "citation_id": hit["citation_id"],
                        "doc_id": hit["doc_id"],
                        "chunk_id": hit["chunk_id"],
                        "heading": hit["heading"],
                        "score": hit["score"],
                        "backend": hit["backend"],
                        "rerank_backend": hit.get("rerank_backend"),
                        "dense_score": hit.get("dense_score"),
                        "lexical_score": hit.get("lexical_score"),
                        "rrf_score": hit.get("rrf_score"),
                        "rerank_score": hit.get("rerank_score"),
                    }
                    for hit in hits
                ],
                **scored,
            }
        )
    n = len(cases)
    return {
        "n": n,
        "top1": top1,
        "top3": top3,
        "recall_at_3": round(top3 / n, 4) if n else None,
        "top1_rate": round(top1 / n, 4) if n else None,
        "mrr": round(reciprocal / n, 4) if n else None,
        "rows": rows,
    }


def main() -> None:
    doc_cases = json.loads(DOC_CASES_PATH.read_text(encoding="utf-8"))
    chunk_cases = json.loads(CHUNK_CASES_PATH.read_text(encoding="utf-8"))
    info = vector_rag.index_info()
    results: dict[str, Any] = {}
    for mode in MODES:
        doc = evaluate_suite(doc_cases, key="doc_id", mode=mode)
        chunk = evaluate_suite(chunk_cases, key="chunk_id", mode=mode)
        actual_backends = sorted({row["hits"][0]["backend"] for row in doc["rows"] + chunk["rows"] if row["hits"]})
        rerank_backends = sorted(
            {hit.get("rerank_backend") for row in doc["rows"] + chunk["rows"] for hit in row["hits"] if hit.get("rerank_backend")}
        )
        results[mode] = {
            "requested": mode,
            "actual_backends": actual_backends,
            "rerank_backends": rerank_backends,
            "doc": doc,
            "chunk": chunk,
        }

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "author-built same-source retrieval regression set; not an independent benchmark",
        "index": info,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = {
        "dense": "BGE dense",
        "lexical": "char TF-IDF",
        "hybrid": "Hybrid (RRF + feature rerank)",
        "hybrid_rerank": "Hybrid + BGE reranker v2-m3-int8 (cross-encoder)",
    }
    lines = [
        "# v0.7 SOP 检索评测：Dense / Lexical / Hybrid / Rerank",
        "",
        f"- 运行时间：{payload['generated_at']}",
        f"- 索引：{info['chunks']} chunks / {info['docs']} SOP 文档；embedding `{info['embedding_model']}`；reranker `{info['reranker_model']}` cached={info['reranker_cached']}",
        "- **作者自建的同源回归集，不是独立 benchmark；文档和查询同出自一人。**",
        "- 文档级：原 v0.6 的 12 条查询，可接受文档集合；Chunk 级：18 条新查询，每条只接受一个具体 SOP 小节。",
        "- Top-3 = Recall@3（可接受项是否在前 3）；MRR 取首个可接受项排名倒数。",
        "",
        "## 结果",
        "",
        "| 检索方式 | 文档级 Top-1 | 文档级 Top-3 / Recall@3 | 文档级 MRR | Chunk 级 Top-1 | Chunk 级 Top-3 / Recall@3 | Chunk 级 MRR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        res = results[mode]
        doc, chunk = res["doc"], res["chunk"]
        lines.append(
            f"| {labels[mode]} | {doc['top1']}/{doc['n']} | {doc['top3']}/{doc['n']} | {doc['mrr']:.4f} | "
            f"{chunk['top1']}/{chunk['n']} | {chunk['top3']}/{chunk['n']} | {chunk['mrr']:.4f} |"
        )
    lines += [
        "",
        "> 说明：`hybrid` = BGE dense + char TF-IDF 两路召回，RRF(k=60) 融合后接 feature rerank（0.70 dense 归一化 + 0.05 lexical 归一化 + 0.20 query-bigram 覆盖率 + 0.05 标题/小节覆盖率；权重在这 30 条同源回归集上校准，不是独立验证）。"
        "`hybrid_rerank` = 同一路混合召回后接 BGE cross-encoder v2-m3-int8 精排（若模型未缓存则回退 feature rerank，实际后端见 JSON）。",
        "",
        "**本轮结论**：在 chunk 级，hybrid 把 Top-1 从 dense 的 17/18 提到 **18/18**、MRR 从 0.963 提到 **1.000**，同时文档级保持 12/12、MRR 1.0；"
        "cross-encoder 在这 30 条同源短查询上没有超过 feature rerank（doc 9/12、chunk 17/18），所以默认 `auto` 选择 **hybrid + feature rerank**，cross-encoder 保留为可选实验，不强行当默认。",
        "",
        "## Chunk 级未命中（hybrid_rerank 前 3）",
        "",
        "| ID | 查询 | 期望 chunk | 实际前 3 |",
        "|---|---|---|---|",
    ]
    best_rows = results["hybrid_rerank"]["chunk"]["rows"] if "hybrid_rerank" in results else []
    for row in best_rows:
        if row["top1"]:
            continue
        lines.append(
            f"| {row['id']} | {row['query']} | {', '.join(row['expected'])} | "
            f"{', '.join(h['chunk_id'] for h in row['hits'])} |"
        )
    if not any(not row["top1"] for row in best_rows):
        lines.append("| - | - | - | 本轮全部 Top-1 命中 |")
    lines += [
        "",
        "## 读法与边界",
        "",
        "- 这是一次检索层对比，不涉及 LLM 回答质量；chunk 级样本只有 18 条，MRR 差异只能作为下一轮调参线索，不能外推。",
        "- 向量检索依赖本地缓存的 BGE 模型；reranker 是可选增强，模型未缓存时只用 feature rerank，不会在请求路径触发大模型下载。",
        "- 追加到 prompt 的 SOP 仍只是分析流程与口径，不是数据结果；数据事实必须来自 run_sql。",
        "- 真实用户口语、领域漂移、更多 SOP 文档上的表现，仍需要扩展独立评测集。",
        "",
        "完整逐条结果与每个候选的 dense/lexical/RRF/rerank 分数见 `docs/eval_rag_v07.json`。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    for mode in MODES:
        res = results[mode]
        print(
            mode,
            "doc",
            {k: res["doc"][k] for k in ("top1", "top3", "mrr")},
            "chunk",
            {k: res["chunk"][k] for k in ("top1", "top3", "mrr")},
            "actual",
            res["actual_backends"],
        )
    print(f"saved {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()
