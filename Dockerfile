# Docker Hub is not directly reachable from some networks (e.g. mainland China
# in this environment).  Default to a working mirror; override for your own
# network with: docker compose build --build-arg PYTHON_IMAGE=python:3.13-slim
ARG PYTHON_IMAGE=docker.1ms.run/library/python:3.13-slim
FROM ${PYTHON_IMAGE}

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG HF_ENDPOINT=https://hf-mirror.com
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    HF_ENDPOINT=${HF_ENDPOINT} \
    TAXI_KB_CACHE_DIR=/app/data/fastembed_cache \
    TAXI_KB_EMBED_BACKEND=auto

WORKDIR /app

# Debian's default security mirror can return 502 from this network; use a
# reachable mirror. curl is for the healthcheck; libgomp1 is needed by
# ONNX Runtime/FAISS.
RUN sed -i "s|http://deb.debian.org|https://${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Deterministic demo data + the committed SOP chunk corpus.  The BGE model
# warm-up is best-effort: without a model cache the app falls back to lexical
# retrieval; build with network/mirror access to get dense vector retrieval.
RUN python generate_data.py \
    && python load_to_sqlite.py \
    && python build_knowledge_index.py --chunks-only
RUN python -c "import vector_rag; print('embedding warmup:', vector_rag.warm_up())" || true

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
