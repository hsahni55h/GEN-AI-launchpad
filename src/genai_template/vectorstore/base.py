"""VectorStore protocol — the contract for all vector database adapters.

To swap vector stores, implement this protocol and register in the DI container.
See vectorstore/azure_search.py for the reference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SearchResult:
    """A single search result from the vector store."""

    id: str
    content: str
    score: float
    metadata: dict[str, object]


class VectorStore(Protocol):
    """Protocol for vector database operations."""

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, object] | None = None,
    ) -> list[SearchResult]:
        """Perform semantic (and optionally hybrid) search."""
        ...

    async def upsert(
        self,
        documents: list[dict[str, object]],
    ) -> list[str]:
        """Upsert documents into the vector store. Returns list of IDs."""
        ...

    async def delete(self, ids: list[str]) -> None:
        """Delete documents by their IDs."""
        ...
