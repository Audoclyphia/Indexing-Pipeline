# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.11

# ---------------------------------------------------------
# Builder Stage
# ---------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# Build tooling for native deps (e.g., hdbscan, scikit-learn)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        python3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --upgrade pip setuptools wheel \
    && pip wheel --wheel-dir /build/wheels -r requirements.txt

# ---------------------------------------------------------
# Runtime Stage
# ---------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Runtime libs for scientific/ML deps (OpenMP)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user
RUN addgroup --system --gid 1000 appgroup \
    && adduser --system --uid 1000 --ingroup appgroup --home /home/appuser appuser

COPY --from=builder /build/wheels /tmp/wheels
COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && pip install --no-index /tmp/wheels/* \
    && rm -rf /tmp/wheels requirements.txt

# Copy source code
COPY --chown=appuser:appgroup ./src /app/src
COPY --chown=appuser:appgroup ./mcp_test /app/mcp_test
COPY --chown=appuser:appgroup ./proto /app/proto

RUN chown -R appuser:appgroup /app

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import sys; import src.worker; sys.exit(0)" || exit 1

CMD ["python", "src/worker.py"]
