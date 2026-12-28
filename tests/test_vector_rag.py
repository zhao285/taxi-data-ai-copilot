from __future__ import annotations

import json

import pytest

import vector_rag


def test_playbook_corpus_and_embedding_metadata():
    chunks = vector_rag.load_chunks()
    assert len(chunks) == 18
    assert len({c["doc_id"] for c in chunks}) == 5
    assert all(c["chunk_id"] and c["text"] and c["heading"] for c in chunks)
    meta = json.loads(vector_rag.EMBEDDING_META_PATH.read_text(encoding="utf-8"))
    assert meta["model"] == "BAAI/bge-small-zh-v1.5"
    assert meta["dim"] == 512
    assert meta["count"] == len(chunks)


def test_lexical_fallback_returns_cited_hits():
    hits = vector_rag.search_knowledge("机场订单取消率怎么排查？", top_k=3, backend="lexical")
    assert len(hits) == 3
    assert [h["citation_id"] for h in hits] == ["K1", "K2", "K3"]
    assert all(h["backend"] == "lexical" for h in hits)
    assert any("SOP" in h["title"] for h in hits)
    assert any("机场" in h["title"] or "取消率" in h["title"] for h in hits)


@pytest.mark.skipif(not vector_rag.index_info()["dense_index_ready"], reason="dense embedding model/index not cached")
def test_dense_vector_retrieval_finds_airport_sop():
    hits = vector_rag.search_knowledge("机场订单取消率高怎么排查？", top_k=3, backend="dense")
    assert hits[0]["backend"] == "dense"
    assert "机场订单分析 SOP" in hits[0]["title"]
    assert 0.0 < hits[0]["score"] <= 1.0
    assert hits[0]["citation_id"] == "K1"


def test_knowledge_context_has_citation_rules():
    hits = vector_rag.search_knowledge("取消率诊断怎么排顺序？", top_k=2, backend="lexical")
    context = vector_rag.format_knowledge_context(hits)
    assert "[K1]" in context and "[K2]" in context
    assert "不是数据结果" in context
    assert "run_sql" in context
