# syntax=docker/dockerfile:1.7
# HR-IT-Enterprise-Copilot: multi-stage build, non-root runtime, models baked in.

ARG PYTHON_VERSION=3.12

# ───────────────────────────── builder ─────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app
COPY pyproject.toml uv.lock ./

# 1) Create the venv and install every locked runtime dependency EXCEPT torch/CUDA.
#    uv.lock resolves torch to the CUDA build (several GB); we swap in the CPU wheel instead.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
 && uv export --frozen --no-dev --no-hashes --no-emit-project -o /tmp/requirements.txt \
 && grep -Eiv '^(torch|triton|nvidia-|cuda-)' /tmp/requirements.txt > /tmp/requirements.cpu.txt \
 && VIRTUAL_ENV=/opt/venv uv pip install --no-deps -r /tmp/requirements.cpu.txt \
 && VIRTUAL_ENV=/opt/venv uv pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) spaCy model for Presidio NER (not on PyPI) + sentence-transformers models, baked at build
#    time so the runtime container needs no outbound access to Hugging Face.
#    Build with --build-arg SPACY_MODEL_URL= (empty) if GitHub is unreachable from the build
#    container: the app then falls back to regex-only PII detection (no NER for person names).
ARG SPACY_MODEL_URL=https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ENV HF_HOME=/opt/hf \
    UV_HTTP_TIMEOUT=120 \
    UV_HTTP_RETRIES=6
RUN if [ -n "${SPACY_MODEL_URL}" ]; then \
      VIRTUAL_ENV=/opt/venv uv pip install "en_core_web_lg @ ${SPACY_MODEL_URL}"; \
    else \
      echo "SPACY_MODEL_URL is empty: building WITHOUT the spaCy model (regex-only PII)"; \
    fi
RUN /opt/venv/bin/python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')"

# ───────────────────────────── runtime ─────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime

# util-linux provides `unshare`, used by the code sandbox when network namespaces are allowed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    APP_ENV=production \
    PORT=8000

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf

WORKDIR /app
COPY --chown=app:app agents ./agents
COPY --chown=app:app api ./api
COPY --chown=app:app governance ./governance
COPY --chown=app:app mcp_servers ./mcp_servers
COPY --chown=app:app orchestration ./orchestration
COPY --chown=app:app prompts ./prompts
COPY --chown=app:app tools ./tools
COPY --chown=app:app evals ./evals

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"]

# One worker per container: the graph, pools and BM25 index live in-process. Scale with replicas.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*' --no-server-header"]