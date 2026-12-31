.PHONY: install run demo test lint fmt typecheck migrate compose-up compose-down clean pre-commit

# ─── Development ───────────────────────────────────────────────────────────────

install:  ## Install all dependencies (including dev) and git hooks
	uv sync --all-extras
	uv run pre-commit install

run:  ## Run the development server with hot reload
	uv run uvicorn --factory genai_template.main:create_app --reload --host 0.0.0.0 --port 8000

# Demo mode: the whole API on your laptop with nothing else to install or start
# and no API keys. These values beat anything in .env, only for this command:
#   fake AI (answers with placeholder text), in-memory document store,
#   a SQLite file (demo.db) instead of Postgres, an in-app Redis stand-in,
#   no tracing, and dev login (every request is the user "dev-user").
DEMO_ENV = ENV=dev AUTH__MODE=dev \
	LLM__PROVIDER=test \
	VECTOR_STORE__PROVIDER=in_memory EMBEDDING__PROVIDER=fake \
	DATABASE__URL=sqlite+aiosqlite:///./demo.db DATABASE__ECHO=false \
	REDIS__URL=memory:// \
	PHOENIX__ENABLED=false

demo:  ## Run the API with no keys or services (fake AI, SQLite, in-memory stores)
	$(DEMO_ENV) uv run alembic upgrade head
	$(DEMO_ENV) uv run uvicorn --factory genai_template.main:create_app --host 127.0.0.1 --port 8000

# ─── Quality ───────────────────────────────────────────────────────────────────

test:  ## Run all tests
	uv run pytest --cov=src --cov-report=term-missing

lint:  ## Run linter checks
	uv run ruff check .

fmt:  ## Auto-format code
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## Run mypy strict type checking
	uv run mypy src

pre-commit:  ## Run pre-commit hooks on all files
	uv run pre-commit run --all-files

# ─── Database ──────────────────────────────────────────────────────────────────

migrate:  ## Create/update the database tables (uses DATABASE_URL)
	uv run alembic upgrade head

migration:  ## Create a new alembic migration (usage: make migration msg="add users table")
	uv run alembic revision --autogenerate -m "$(msg)"

# ─── Docker ────────────────────────────────────────────────────────────────────

compose-up:  ## Start all infrastructure services
	docker compose up -d

compose-down:  ## Stop all infrastructure services
	docker compose down

compose-logs:  ## Tail logs from all services
	docker compose logs -f

# ─── Cleanup ───────────────────────────────────────────────────────────────────

clean:  ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist build *.egg-info htmlcov .coverage coverage.xml

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
