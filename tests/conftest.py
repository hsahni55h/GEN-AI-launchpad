"""Shared test fixtures — DI overrides, in-memory stores, TestModel.

The key testing strategy:
- LLM model is overridden with pydantic_ai TestModel (deterministic, no API calls)
- Vector store is an in-memory fake
- Redis is fakeredis
- Database uses SQLite async (aiosqlite) for isolation
- Your own .env file is ignored, so every run starts from the code defaults
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from genai_template.settings import Settings
from genai_template.vectorstore.base import SearchResult

# Tests must not depend on a developer's own .env file, so switch it off for the
# whole test run. Tests that check .env loading pass their own file instead.
Settings.model_config["env_file"] = None

# Some test files import main.py, which builds the app straight away. Switch
# tracing off so tests never try to send traces to a Phoenix server.
os.environ.setdefault("PHOENIX__ENABLED", "false")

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


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_vector_store() -> FakeVectorStore:
    """Provide an in-memory vector store."""
    return FakeVectorStore()


@pytest.fixture
async def async_client() -> AsyncIterator[AsyncClient]:
    """Create an async test client for the FastAPI app.

    The app gets its own test settings: dev mode, a local SQLite database
    and tracing switched off.
    """
    from genai_template.main import create_app
    from genai_template.settings import Settings

    # Build test settings directly and hand them to the app. get_settings()
    # is cached (and may already have been built when main.py was imported),
    # so changing os.environ here would have no effect.
    test_settings = Settings.model_validate(
        {
            "ENV": "dev",
            "database": {"url": "sqlite+aiosqlite:///test.db"},
            "phoenix": {"enabled": False},
        }
    )
    app = create_app(test_settings)

    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    # Cleanup test DB
    import pathlib

    pathlib.Path("test.db").unlink(missing_ok=True)
