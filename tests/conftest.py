"""Shared test fixtures — DI overrides, in-memory stores, TestModel.

The key testing strategy:
- LLM model is overridden with pydantic_ai TestModel (deterministic, no API calls)
- Vector store is an in-memory fake
- Redis is fakeredis
- Database is a migrated SQLite file in a temp folder, one per test
- Your own .env file is ignored, so every run starts from the code defaults
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Collection
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient

from genai_template.settings import Settings
from genai_template.vectorstore.base import SearchResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Tests must not depend on a developer's own .env file, so switch it off for the
# whole test run. Tests that check .env loading pass their own file instead.
Settings.model_config["env_file"] = None

# Tracing is off by default; this keeps it off even if your shell turns it on,
# so tests never try to send traces to a Phoenix server.
os.environ["PHOENIX__ENABLED"] = "false"

# ─── In-Memory Vector Store Fake ─────────────────────────────────────────────


class FakeVectorStore:
    """In-memory vector store for testing — no external dependencies."""

    def __init__(self) -> None:
        self._documents: dict[str, dict[str, object]] = {}

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, object] | None = None,
    ) -> list[SearchResult]:
        """Return mock results for testing."""
        return [
            SearchResult(
                id="doc-1",
                content=f"Mock result for query: {query}",
                score=0.95,
                metadata={"source": "test"},
            )
        ]

    async def upsert(self, documents: list[dict[str, object]]) -> list[str]:
        """Store documents in memory."""
        ids = []
        for doc in documents:
            doc_id = str(doc.get("id", uuid.uuid4()))
            self._documents[doc_id] = doc
            ids.append(doc_id)
        return ids

    async def delete(self, ids: list[str]) -> None:
        """Remove documents from memory."""
        for doc_id in ids:
            self._documents.pop(doc_id, None)

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Remove the documents of one source, except keep_ids."""
        doomed = [
            i for i, d in self._documents.items() if d.get("source") == source and i not in keep_ids
        ]
        for doc_id in doomed:
            del self._documents[doc_id]
        return len(doomed)

    async def list_sources(self) -> list[str]:
        """Return the distinct sources stored."""
        return sorted({str(d["source"]) for d in self._documents.values() if "source" in d})

    async def ping(self) -> None:
        """Always reachable."""


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    """Provide an in-memory vector store."""
    return FakeVectorStore()


@pytest.fixture
async def migrated_database_url(tmp_path: Path) -> str:
    """A fresh SQLite database file in a temp folder, with all tables created.

    The tables are made by the real Alembic migrations (like `make migrate`),
    so tests run against the same schema a real deployment gets. Each test
    gets its own file, and pytest deletes the temp folder afterwards.
    """
    database_url = f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url)
    await asyncio.to_thread(command.upgrade, config, "head")
    return database_url


@pytest.fixture
async def async_client(migrated_database_url: str) -> AsyncIterator[AsyncClient]:
    """An HTTP client for the FastAPI app, with nothing external needed.

    The app runs in dev mode (every request is "dev-user") with the fake test
    LLM, the in-memory Redis stand-in, a migrated temp SQLite database and
    tracing off. Requests go straight to the app, no network involved.
    """
    from genai_template.main import create_app

    # Build test settings directly and hand them to the app. get_settings()
    # is cached (and may already have been built when main.py was imported),
    # so changing os.environ here would have no effect.
    test_settings = Settings.model_validate(
        {
            "ENV": "dev",
            "auth": {"mode": "dev"},
            "llm": {"model": "test"},
            "database": {"url": migrated_database_url},
            "redis": {"url": "memory://"},
            "phoenix": {"enabled": False},
        }
    )
    app = create_app(test_settings)

    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    # The test client doesn't run the app's shutdown step, so close the database here.
    await app.state.container.db_engine().dispose()
