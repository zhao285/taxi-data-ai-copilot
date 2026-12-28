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


def _resolve_backend(backend: str | None = None) -> Literal["dense", "lexical"]:
    requested = (backend or os.getenv(BACKEND_ENV, "auto")).lower()
    if requested in ("lexical", "tfidf"):
        return "lexical"
    if requested in ("dense", "bge", "vector"):
        return "dense"
    # auto: only use dense if the model cache + generated embedding files exist
    if embeddings_available() and _dense_model_cached():
        return "dense"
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
    try:
        pairs = _dense_scores(q, top_k) if chosen == "dense" else _lexical_scores(q, top_k)
    except Exception:
        if chosen == "dense":
            chosen = "lexical"
            pairs = _lexical_scores(q, top_k)
        else:
            raise
    hits: list[dict[str, Any]] = []
    for rank, (index, score) in enumerate(pairs, start=1):
        chunk = chunks[int(index)]
        hits.append(
            {
                "citation_id": f"K{rank}",
                "rank": rank,
                "score": round(float(score), 4),
                "backend": chosen,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "source": chunk["source"],
                "title": chunk["title"],
                "heading": chunk["heading"],
                "text": chunk["text"],
            }
        )
    return hits


def format_knowledge_context(hits: list[dict[str, Any]]) -> str:
    """Format vector hits as a prompt block with explicit [K#] citations."""
    if not hits:
        return ""
    lines = ["【知识库参考：运营 SOP（向量检索；不是数据结果）】"]
    for hit in hits:
        lines.append(f"[{hit['citation_id']}] 《{hit['title']}》·{hit['heading']}：{hit['text']}")
    lines.append(
        "使用规则：知识库只提供分析流程和口径提醒；数据事实仍须由 run_sql 获取。"
        "如果你采用了其中某条 SOP，请在对应句子末尾标注其编号（如 [K1]）；"
        "没有采用就不要硬标。不要编造未在知识库/工具结果中出现的内容。"
    )
    return "\n".join(lines)


def warm_up() -> dict[str, Any]:
    """Utility for build scripts: returns cache status."""
    ok = warm_up_model()
    return {"model": EMBED_MODEL, "cache_dir": str(_cache_dir()), "ready": ok, "dense_index_ready": embeddings_available()}
