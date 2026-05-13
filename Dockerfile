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

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Install deps FIRST
# ---------------------------------------------------------

COPY requirements.lock .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r requirements.lock \
    --system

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
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system --gid 1000 appgroup \
    && adduser --system --uid 1000 \
       --ingroup appgroup \
       --home /home/appuser \
       appuser

COPY --from=builder /usr/local /usr/local

COPY --from=builder --chown=appuser:appgroup /app/src ./src
COPY --from=builder --chown=appuser:appgroup /app/proto ./proto
COPY --from=builder --chown=appuser:appgroup /app/mcp_test ./mcp_test

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import src.worker"

CMD ["python", "src/worker.py"]
