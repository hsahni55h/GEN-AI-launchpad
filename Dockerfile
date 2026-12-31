# Production image for the API.
#
#   docker build -t genai-template .
#   docker run -p 8000:8000 --env-file .env genai-template
#
# Two stages: the "builder" installs the Python packages with uv, and the
# "runtime" stage copies only the finished /app folder into a clean image, so
# uv and its download cache are not shipped.
#
# The image keeps the same layout as the repository (/app/src, /app/prompts,
# /app/alembic.ini). The app finds prompts/ and .env next to src/, and
# `alembic upgrade head` works from /app, exactly as on your laptop.

# ─── Build stage: install dependencies ───────────────────────────────────────
FROM python:3.12-slim AS builder

# uv, pinned so builds are repeatable. Update the tag on purpose.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

# Compile .pyc files now (faster start), copy files out of uv's cache instead
# of linking to it, and use the Python that comes with this image.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# 1. Dependencies only. This layer is reused until pyproject.toml or uv.lock
#    changes, so editing your code does not reinstall every package.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# 2. The app itself. README.md and LICENSE are part of the package metadata.
COPY README.md LICENSE alembic.ini ./
COPY src/ ./src/
COPY prompts/ ./prompts/
RUN uv sync --frozen --no-dev

# ─── Runtime stage: minimal image ────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Run as a normal user, not root. /app/data is the one folder it may write to
# (for example a SQLite file: DATABASE_URL=sqlite+aiosqlite:////app/data/app.db).
RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY --from=builder /app /app
RUN mkdir -p /app/data && chown appuser:appuser /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=4)"]

# gunicorn runs the app with uvicorn workers. create_app() builds the app when
# the worker starts (the app factory), so nothing starts at import time.
# Workers: gunicorn reads WEB_CONCURRENCY (default 1). Keep 1 while you use
# the in_memory vector store, because each worker would have its own copy.
# Run database migrations before starting, e.g. `alembic upgrade head`
# (docker-compose.yml does this for you).
CMD ["gunicorn", "genai_template.main:create_app()", \
    "--worker-class", "uvicorn.workers.UvicornWorker", \
    "--bind", "0.0.0.0:8000", \
    "--access-logfile", "-", \
    "--error-logfile", "-"]
