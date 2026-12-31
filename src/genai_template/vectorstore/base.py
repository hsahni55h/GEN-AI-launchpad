"""VectorStore protocol — the contract for all vector database adapters.

Every stored chunk carries a "source" in its metadata (the file name or URL it
came from). delete_by_source() and list_sources() ask the store itself by that
field, so they work after a restart and from any app instance; nothing has to
remember which ids belong to which document.

To swap vector stores, implement this protocol and register in the DI container.
See vectorstore/in_memory.py for a working implementation, and
vectorstore/azure_search.py for a skeleton with steps for building a cloud store.
"""

from __future__ import annotations

from collections.abc import Collection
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

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Delete every chunk whose metadata "source" equals `source`.

        Args:
            source: The source name the chunks were ingested with.
            keep_ids: Chunk ids NOT to delete. Ingestion uses this to remove
                only the leftover chunks of an older, longer version.

        Returns:
            How many chunks were deleted (0 if the source is unknown).
        """
        ...

    async def list_sources(self) -> list[str]:
        """Return every distinct "source" in the store, sorted."""
        ...
