# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.11

# =========================================================
# Builder
# =========================================================
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

# Need llvm-dev for llvmlite/numba used by umap-learn/hdbscan
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    llvm-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Install deps FIRST
# ---------------------------------------------------------

COPY requirements.txt .

# Force CPU-only PyTorch and regenerate lock file inside Linux builder to eliminate Windows-specific packages (like pywin32)
RUN echo "--extra-index-url https://download.pytorch.org/whl/cpu" > requirements-cpu.txt && \
    cat requirements.txt >> requirements-cpu.txt && \
    uv pip compile requirements-cpu.txt -o requirements.lock \
        --prerelease=allow \
        --index-strategy unsafe-best-match

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    --system

# Create a minimal llama_index stub so deepeval can import without
# pulling in the multi-GB llama-index-core ecosystem.
# deepeval's auto_evaluate.py does: from llama_index.core.query_engine import BaseQueryEngine
# We only need that one class to exist.
RUN mkdir -p /usr/local/lib/python3.11/site-packages/llama_index/core && \
    touch /usr/local/lib/python3.11/site-packages/llama_index/__init__.py && \
    touch /usr/local/lib/python3.11/site-packages/llama_index/core/__init__.py && \
    echo "class BaseQueryEngine: pass" > /usr/local/lib/python3.11/site-packages/llama_index/core/query_engine.py

# ---------------------------------------------------------
# Copy source AFTER deps
# ---------------------------------------------------------

COPY src ./src
COPY proto ./proto
COPY mcp_test ./mcp_test

# =========================================================
# Runtime
# =========================================================
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Need libstdc++6 for numba compiled extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    procps \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system --gid 1000 appgroup \
    && adduser --system --uid 1000 \
       --ingroup appgroup \
       --home /home/appuser \
       appuser \
    && mkdir -p /app/logs /app/.cache/huggingface \
    && chown -R appuser:appgroup /app

COPY --from=builder /usr/local /usr/local

COPY --from=builder --chown=appuser:appgroup /app/src ./src
COPY --from=builder --chown=appuser:appgroup /app/proto ./proto
COPY --from=builder --chown=appuser:appgroup /app/mcp_test ./mcp_test

USER appuser

# Healthcheck must NOT import the worker, as it tries to connect to RabbitMQ immediately. Just check python runs.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import sys; sys.exit(0)"

CMD ["python", "src/worker.py"]
