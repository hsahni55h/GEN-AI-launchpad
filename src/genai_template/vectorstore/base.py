"""VectorStore protocol — the contract for all vector database adapters.

To swap vector stores, implement this protocol and register in the DI container.
See vectorstore/in_memory.py for a working implementation, and
vectorstore/azure_search.py for a skeleton with steps for building a cloud store.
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
        """Perform semantic (and optionally hybrid) search.

        Args:
            query: Natural-language search query.
            top_k: Maximum number of results to return. Default: 5.
            filters: Optional metadata filters to narrow the search.

        Returns:
            Up to top_k SearchResult objects, ordered by relevance.
        """
        ...

    async def upsert(
        self,
        documents: list[dict[str, object]],
    ) -> list[str]:
        """Upsert documents into the vector store.

        Args:
            documents: Documents to insert or update.

        Returns:
            List of IDs for the upserted documents.
        """
        ...

    async def delete(self, ids: list[str]) -> None:
        """Delete documents by their IDs.

        Args:
            ids: IDs of the documents to delete.
        """
        ...
