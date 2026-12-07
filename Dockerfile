# Single image for both Railway services (platform-media-api-web + platform-media-worker).
# Each service overrides the start command — Procfile-style — to pick its process.
#
# Why a Dockerfile instead of nixpacks.toml: Railway's current builder
# (Railpack 0.23) silently ignores nixpacks.toml. An explicit Dockerfile
# is the only way to guarantee ffmpeg is in the runtime image, which the
# worker needs for SpeechBrain audio decoding.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

# System deps:
#   ffmpeg          — audio decode for SpeechBrain (worker)
#   build-essential — transitive C builds during uv sync
#   ca-certificates — TLS to Bunny / AssemblyAI / OpenRouter
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        build-essential \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer (cached across source changes)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Source
COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY scripts ./scripts
COPY Procfile ./

# Install the project itself
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Default = web service. The worker service overrides via Railway's
# Start Command setting to: python -m legtrack_media.worker
#
# Alembic deliberately NOT chained here — it was hanging silently in the
# Railway runtime when run inside the CMD shell, blocking uvicorn from
# binding. Run migrations manually via railway run when needed:
#     railway run alembic upgrade head
CMD ["sh", "-c", "uvicorn legtrack_media.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
