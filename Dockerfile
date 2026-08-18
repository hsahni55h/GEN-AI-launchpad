# ─── Build stage: install dependencies ───────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /app

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency files first (layer caching)
COPY pyproject.toml uv.lock ./
COPY .python-version ./

# Install production dependencies only
RUN uv sync --frozen --no-dev --no-editable

# Copy application code
COPY src/ ./src/
COPY config/ ./config/
COPY prompts/ ./prompts/

# ─── Runtime stage: minimal image ────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Security: run as non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

WORKDIR /app

# Copy virtual environment and app from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/config /app/config
COPY --from=builder /app/prompts /app/prompts

# Ensure the venv is on PATH
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/api/v1/health'); r.raise_for_status()"

# Production entrypoint: gunicorn with uvicorn workers
ENTRYPOINT ["gunicorn", "genai_template.main:app", \
    "-k", "uvicorn.workers.UvicornWorker", \
    "-w", "4", \
    "-b", "0.0.0.0:8000", \
    "--access-logfile", "-", \
    "--error-logfile", "-"]
