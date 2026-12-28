"""Build the vector-RAG chunk corpus + BGE embeddings.

Usage:
    python build_knowledge_index.py                # chunk + dense embeddings
    python build_knowledge_index.py --download-model
    python build_knowledge_index.py --chunks-only  # no model needed

The generated files are committed so the lexical fallback and tests work
offline; the dense query encoder still needs the cached ONNX model at runtime.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import vector_rag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-only", action="store_true", help="write chunks JSON only")
    parser.add_argument("--download-model", action="store_true", help="attempt to load/download the embedding model first")
    args = parser.parse_args()

    chunks = vector_rag.build_chunks()
    vector_rag.CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"chunks: {len(chunks)} -> {vector_rag.CHUNKS_PATH}")
    if args.chunks_only:
        return

    if args.download_model:
        status = vector_rag.warm_up_model()
        print("model_ready:", status)
        if not status:
            raise SystemExit("could not download/load embedding model; chunks were still written")

    texts = [f"{c['title']} {c['heading']} {c['text']}" for c in chunks]
    vectors = vector_rag.embed_texts(texts)
    np.save(vector_rag.EMBEDDINGS_PATH, vectors)
    meta = {
        "model": vector_rag.EMBED_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(len(chunks)),
        "normalized": True,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "chunks_file": vector_rag.CHUNKS_PATH.name,
    }
    vector_rag.EMBEDDING_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"embeddings: {vectors.shape} -> {vector_rag.EMBEDDINGS_PATH}")
    print("meta:", meta)


if __name__ == "__main__":
    main()
