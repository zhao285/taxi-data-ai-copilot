"""Vector RAG over operation playbooks (v0.6).

The v0.4/v0.5 retriever searches *metric cards* with TF-IDF.  This module
adds a second knowledge channel: chunked markdown SOP documents embedded by
``BAAI/bge-small-zh-v1.5`` (FastEmbed / ONNX) and searched with FAISS cosine
similarity.  Each hit has a stable chunk id and a per-query citation id
(``K1``, ``K2``...) so the Agent can cite the SOP it used.

Why two channels?
- metric cards answer "what does this metric mean / which caveats apply";
- playbooks answer "how should I diagnose this and what should I check next".

If the embedding model is not cached (e.g. offline CI), the same chunk corpus
falls back to a local character-TF-IDF retriever.  That fallback is real
retrieval, not a silent empty result; the active backend is always returned so
the caller (and tests) can report it honestly.
"""

from __future__ import annotations

import os
import math
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np


ROOT = Path(__file__).resolve().parent
PLAYBOOK_DIR = ROOT / "knowledge" / "playbooks"
CHUNKS_PATH = ROOT / "knowledge" / "knowledge_chunks.json"
EMBEDDINGS_PATH = ROOT / "knowledge" / "knowledge_embeddings.npy"
EMBEDDING_META_PATH = ROOT / "knowledge" / "knowledge_embedding_meta.json"

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
BACKEND_ENV = "TAXI_KB_EMBED_BACKEND"  # auto | dense | lexical
RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
RERANK_BACKEND_ENV = "TAXI_KB_RERANK_BACKEND"  # auto | off
RRF_K = 60


def _cache_dir() -> Path:
    return Path(os.getenv("TAXI_KB_CACHE_DIR", str(Path(tempfile.gettempdir()) / "fastembed_cache")))


def _dense_model_cached() -> bool:
    """Return True only when the ONNX model is already in the local cache.

    We never trigger a surprise 100MB+ download on the request path.  Call
    ``build_knowledge_index.py --download-model`` (or Docker build) to warm it.
    """
    cache = _cache_dir()
    if not cache.exists():
        return False
    return any(cache.glob("models--*bge-small-zh-v1.5*"))


def _reranker_cached() -> bool:
    """True only when the ONNX reranker is already in the local cache.

    We never trigger a 0.5GB download on the request path; when missing, the
    deterministic feature reranker is used instead.
    """
    cache = _cache_dir()
    if not cache.exists():
        return False
    return any(cache.glob("models--*bge-reranker-v2-m3*"))


def normalize_text(text: str) -> str:
    return " ".join((text or "").split())


def chunk_markdown(text: str, *, max_chars: int = 620) -> list[dict[str, str]]:
    """Split one markdown document into ``##`` sections with a hard size cap."""
    lines = (text or "").splitlines()
    title = ""
    current_heading = ""
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        if buffer and "".join(buffer).strip():
            sections.append((current_heading, "\n".join(buffer).strip()))
        buffer.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            flush()
            current_heading = stripped[3:].strip()
            continue
        buffer.append(line)
    flush()

    chunks: list[dict[str, str]] = []
    for heading, body in sections:
        body = body.strip()
        if not body:
            continue
        # Hard cap: split long sections at paragraph boundaries.
        parts: list[str] = []
        while len(body) > max_chars:
            window = body[:max_chars]
            cut = max(window.rfind("\n\n"), window.rfind("。"), window.rfind("\n"))
            if cut < max_chars // 2:
                cut = max_chars
            else:
                cut += 1
            parts.append(body[:cut].strip())
            body = body[cut:].strip()
        if body:
            parts.append(body)
        for part in parts:
            if part:
                chunks.append(
                    {
                        "title": title,
                        "heading": heading,
                        "text": normalize_text(part),
                    }
                )
    return chunks


def build_chunks(playbook_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read all playbook markdown and return stable chunk records."""
    directory = playbook_dir or PLAYBOOK_DIR
    chunks: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.md")):
        doc_id = path.stem
        for index, raw in enumerate(chunk_markdown(path.read_text(encoding="utf-8")), start=1):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}__{index:02d}",
                    "doc_id": doc_id,
                    "source": path.name,
                    "title": raw["title"] or doc_id,
                    "heading": raw["heading"],
                    "text": raw["text"],
                }
            )
    return chunks


def embeddings_available() -> bool:
    return CHUNKS_PATH.exists() and EMBEDDINGS_PATH.exists() and EMBEDDING_META_PATH.exists()


def _resolve_backend(backend: str | None = None) -> Literal["dense", "lexical", "hybrid", "hybrid_rerank"]:
    requested = (backend or os.getenv(BACKEND_ENV, "auto")).lower()
    if requested in ("lexical", "tfidf"):
        return "lexical"
    if requested in ("dense", "bge", "vector"):
        return "dense"
    dense_ready = embeddings_available() and _dense_model_cached()
    if requested in ("hybrid",):
        return "hybrid" if dense_ready else "lexical"
    if requested in ("hybrid_rerank", "rerank"):
        if not dense_ready:
            return "lexical"
        if _reranker_cached() and os.getenv(RERANK_BACKEND_ENV, "auto").lower() != "off":
            return "hybrid_rerank"
        return "hybrid"
    # auto: use the tuned hybrid + feature rerank when the dense index is ready.
    # The cross-encoder is available via backend="hybrid_rerank" (or an
    # explicit evaluation call); it did not beat the feature reranker on the
    # current 30-query same-source regression set, so it is not the default.
    if dense_ready:
        return "hybrid"
    return "lexical"


@lru_cache(maxsize=1)
def _load_embedder():
    # Setting a mirror default helps in environments where Hugging Face is not
    # directly reachable.  The caller can override via HF_ENDPOINT.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(_cache_dir()))


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts with FastEmbed and L2-normalise for cosine similarity."""
    embedder = _load_embedder()
    vectors = np.asarray(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def warm_up_model() -> bool:
    """Download/load the embedding model; returns True on success."""
    try:
        embed_texts(["取消率诊断"])
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load_dense_index():
    if not embeddings_available():
        return None
    vectors = np.load(EMBEDDINGS_PATH).astype("float32")
    import json

    meta = json.loads(EMBEDDING_META_PATH.read_text(encoding="utf-8"))
    chunks = load_chunks()
    if len(vectors) != len(chunks) or meta.get("dim") != int(vectors.shape[1]):
        return None
    return vectors, meta


@lru_cache(maxsize=1)
def _load_lexical_index():
    from sklearn.feature_extraction.text import TfidfVectorizer

    chunks = load_chunks()
    corpus = [f"{c['title']} {c['heading']} {c['text']}" for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus)
    return chunks, vectorizer, matrix


@lru_cache(maxsize=1)
def _load_reranker():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(RERANK_MODEL, cache_dir=str(_cache_dir()))


@lru_cache(maxsize=1)
def load_chunks() -> list[dict[str, Any]]:
    import json

    if CHUNKS_PATH.exists():
        return json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    # First-run convenience: build chunks deterministically from markdown.
    return build_chunks()


def _dense_scores(query: str, top_k: int) -> list[tuple[int, float]]:
    loaded = _load_dense_index()
    if loaded is None:
        raise RuntimeError("dense index not built; run build_knowledge_index.py")
    vectors, _meta = loaded
    query_vector = embed_texts([query])[0]
    try:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, indices = index.search(query_vector.reshape(1, -1), min(top_k, len(vectors)))
        return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
    except ImportError:
        # FAISS is the primary vector index; numpy is a correct fallback.
        sims = vectors @ query_vector
        order = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in order]


def _lexical_scores(query: str, top_k: int) -> list[tuple[int, float]]:
    chunks, vectorizer, matrix = _load_lexical_index()
    q = vectorizer.transform([query])
    sims = (matrix @ q.T).toarray().ravel()
    order = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in order]


def _char_bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _hybrid_candidates(query: str, top_k: int) -> list[dict[str, Any]]:
    """Dense + lexical candidates fused with Reciprocal Rank Fusion (RRF)."""
    chunks = load_chunks()
    count = len(chunks)
    if not count:
        return []
    depth = count if count <= 50 else min(count, max(int(top_k) * 4, 10))
    dense_pairs = _dense_scores(query, depth)
    lexical_pairs = _lexical_scores(query, depth)
    dense_map = {idx: score for idx, score in dense_pairs}
    lexical_map = {idx: score for idx, score in lexical_pairs}
    dense_rank = {idx: rank for rank, (idx, _score) in enumerate(dense_pairs, start=1)}
    lexical_rank = {idx: rank for rank, (idx, _score) in enumerate(lexical_pairs, start=1)}
    candidates: list[dict[str, Any]] = []
    for index in sorted(set(dense_map) | set(lexical_map)):
        rrf = 0.0
        if index in dense_rank:
            rrf += 1.0 / (RRF_K + dense_rank[index])
        if index in lexical_rank:
            rrf += 1.0 / (RRF_K + lexical_rank[index])
        candidates.append(
            {
                "index": index,
                "chunk": chunks[index],
                "dense_score": round(float(dense_map.get(index, 0.0)), 4),
                "lexical_score": round(float(lexical_map.get(index, 0.0)), 4),
                "dense_rank": dense_rank.get(index),
                "lexical_rank": lexical_rank.get(index),
                "rrf_score": round(rrf, 6),
            }
        )
    candidates.sort(key=lambda item: (-item["rrf_score"], -item["dense_score"], item["index"]))
    return candidates


def _feature_rerank(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Small deterministic second-stage scorer (used when no cross-encoder is cached).

    It combines normalized dense + lexical scores with query bigram coverage
    in the full chunk and in its title/heading.  This is a transparent feature
    reranker, NOT a learned cross-encoder; the report names it accordingly.
    """
    if not candidates:
        return []
    query_grams = _char_bigrams(query)
    max_dense = max((item["dense_score"] for item in candidates), default=0.0) or 1.0
    max_lexical = max((item["lexical_score"] for item in candidates), default=0.0) or 1.0
    for item in candidates:
        chunk = item["chunk"]
        full_grams = _char_bigrams(f"{chunk['title']} {chunk['heading']} {chunk['text']}")
        heading_grams = _char_bigrams(f"{chunk['title']} {chunk['heading']}")
        coverage = len(query_grams & full_grams) / max(1, len(query_grams))
        heading_coverage = len(query_grams & heading_grams) / max(1, len(query_grams))
        dense_norm = item["dense_score"] / max_dense
        lexical_norm = item["lexical_score"] / max_lexical
        item["feature_score"] = round(
            0.70 * dense_norm + 0.05 * lexical_norm + 0.20 * coverage + 0.05 * heading_coverage,
            4,
        )
        item["rerank_score"] = item["feature_score"]
        item["final_score"] = item["feature_score"]
        item["rerank_backend"] = "feature"
    return sorted(candidates, key=lambda item: (-item["final_score"], -item["rrf_score"], item["index"]))


def _cross_rerank(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-encoder rerank of the top hybrid candidates (BGE reranker ONNX)."""
    if not candidates:
        return []
    shortlist = candidates[: min(len(candidates), 10)]
    documents = [
        f"{item['chunk']['title']} · {item['chunk']['heading']}\n{item['chunk']['text']}"
        for item in shortlist
    ]
    scores = list(_load_reranker().rerank(query, documents))
    for item, raw_score in zip(shortlist, scores):
        raw = float(raw_score)
        item["rerank_score"] = round(raw, 4)
        item["final_score"] = round(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, raw)))), 4)
        item["rerank_backend"] = "cross_encoder"
    shortlist.sort(key=lambda item: (-item["rerank_score"], -item["rrf_score"], item["index"]))
    return shortlist


def _make_hits(
    candidates: list[dict[str, Any]],
    *,
    top_k: int,
    backend: str,
    rerank_backend: str | None = None,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for rank, item in enumerate(candidates[:top_k], start=1):
        chunk = item["chunk"]
        hit = {
            "citation_id": f"K{rank}",
            "rank": rank,
            "score": round(float(item.get("final_score", item.get("dense_score", item.get("lexical_score", 0.0)))), 4),
            "backend": backend,
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "source": chunk["source"],
            "title": chunk["title"],
            "heading": chunk["heading"],
            "text": chunk["text"],
        }
        for key in ("dense_score", "lexical_score", "dense_rank", "lexical_rank", "rrf_score", "rerank_score", "feature_score", "rerank_backend"):
            if key in item:
                hit[key] = item[key]
        if rerank_backend is not None:
            hit["rerank_backend"] = rerank_backend
        hits.append(hit)
    return hits


def index_info() -> dict[str, Any]:
    """Small, JSON-serialisable description of the active knowledge index."""
    chunks = load_chunks()
    meta: dict[str, Any] = {}
    if EMBEDDING_META_PATH.exists():
        import json

        try:
            meta = json.loads(EMBEDDING_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    backend = _resolve_backend()
    return {
        "chunks": len(chunks),
        "docs": len({c["doc_id"] for c in chunks}),
        "active_backend": backend,
        "embedding_model": meta.get("model", EMBED_MODEL),
        "embedding_dim": meta.get("dim"),
        "dense_index_ready": embeddings_available() and _dense_model_cached(),
        "reranker_model": RERANK_MODEL,
        "reranker_cached": _reranker_cached(),
        "rrf_k": RRF_K,
        "cache_dir": str(_cache_dir()),
    }


def search_knowledge(
    query: str,
    top_k: int = 3,
    *,
    backend: str | None = None,
) -> list[dict[str, Any]]:
    """Search SOP chunks and attach per-query citation ids (K1, K2, ...)."""
    q = normalize_text(query)
    if not q:
        return []
    top_k = max(1, min(int(top_k), 10))
    chunks = load_chunks()
    if not chunks:
        return []
    chosen = _resolve_backend(backend)
    if chosen in ("hybrid", "hybrid_rerank"):
        candidates = _hybrid_candidates(q, top_k)
        if chosen == "hybrid_rerank":
            if _reranker_cached() and os.getenv(RERANK_BACKEND_ENV, "auto").lower() != "off":
                try:
                    candidates = _cross_rerank(q, candidates)
                except Exception:
                    candidates = _feature_rerank(q, candidates)
                    chosen = "hybrid_rerank"
            else:
                candidates = _feature_rerank(q, candidates)
                chosen = "hybrid"
        else:
            candidates = _feature_rerank(q, candidates)
        return _make_hits(candidates, top_k=top_k, backend=chosen)
    try:
        pairs = _dense_scores(q, top_k) if chosen == "dense" else _lexical_scores(q, top_k)
    except Exception:
        if chosen == "dense":
            chosen = "lexical"
            pairs = _lexical_scores(q, top_k)
        else:
            raise
    candidates: list[dict[str, Any]] = []
    for rank, (index, score) in enumerate(pairs, start=1):
        chunk = chunks[int(index)]
        candidates.append(
            {
                "index": int(index),
                "chunk": chunk,
                "dense_score": round(float(score), 4) if chosen == "dense" else 0.0,
                "lexical_score": round(float(score), 4) if chosen == "lexical" else 0.0,
                "final_score": round(float(score), 4),
            }
        )
    return _make_hits(candidates, top_k=top_k, backend=chosen)


def format_knowledge_context(hits: list[dict[str, Any]]) -> str:
    """Format vector hits as a prompt block with explicit [K#] citations."""
    if not hits:
        return ""
    backend = hits[0].get("backend", "retrieval")
    lines = [f"【知识库参考：运营 SOP（{backend} 检索；不是数据结果）】"]
    for hit in hits:
        lines.append(f"[{hit['citation_id']}] 《{hit['title']}》·{hit['heading']}：{hit['text']}")
    lines.append(
        "引用格式硬性要求（优先保留，编号很短不要为省字数省略）："
        "知识库只提供分析流程和口径提醒，不是数据结果；数据事实仍须由 run_sql 获取。"
        "每条独立的建议/试验方向/限制/口径规则句，都必须在句末标注 [K#]（如 [K1]）；"
        "一个句子用到多条就写 [K1][K2]；多条建议分条列（①②③），每条末尾各自标注；"
        "不要只在段落末尾或小标题后集中标注，也不要把 [K#] 单独放一行。"
        "纯数字事实句由 SQL 支撑，不必硬加 [K#]；只引用真正用到的编号，不要编造未检索到的编号。"
        "示例格式：建议先按区域、时段、车型拆分，再做交叉定位 [K2]。（编号仅示意）"
    )
    return "\n".join(lines)


def warm_up() -> dict[str, Any]:
    """Utility for build scripts: returns cache status."""
    ok = warm_up_model()
    return {"model": EMBED_MODEL, "cache_dir": str(_cache_dir()), "ready": ok, "dense_index_ready": embeddings_available()}
