"""VectorStore protocol — the contract for all vector database adapters.

Every stored chunk carries a "source" in its metadata (the file name or URL it
came from). delete_by_source() and list_sources() ask the store itself by that
field, so they work after a restart and from any app instance; nothing has to
remember which ids belong to which document.

Failures: wrap calls to a store in `with vector_store_errors():` (below). Any
error then becomes a VectorStoreError, which the API answers with 502 and a
general message, while the real cause goes to the log.

To swap vector stores, implement this protocol and register in the DI container.
See vectorstore/in_memory.py for a working implementation, and
vectorstore/azure_search.py for a skeleton with steps for building a cloud store.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from genai_template.exceptions import AppError, VectorStoreError

VECTOR_STORE_ERROR_MESSAGE = "The document store is not available right now."


def clamp_top_k(top_k: int, limit: int) -> int:
    """Keep a requested number of search results between 1 and `limit`.

    The search tools let the AI model pick top_k. Without a limit it could
    ask for thousands of chunks and blow up the prompt size and the cost.
    The limit is VECTOR_STORE__SEARCH_TOP_K.
    """
    return max(1, min(top_k, limit))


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

    async def ping(self) -> None:
        """Check the store can be reached; raise if it can't.

        Used by the /ready endpoint. Keep it cheap: a real store should make
        its lightest possible call (e.g. get the index's stats).
        """
        ...


@contextmanager
def vector_store_errors() -> Iterator[None]:
    """Turn any vector store failure into a VectorStoreError (502).

    Usage:
        with vector_store_errors():
            results = await store.search(query)

    App errors pass through unchanged; anything else is raised as a
    VectorStoreError with a general message, keeping the real error as its
    cause (logged by the API, not sent to the client).
    """
    try:
        yield
    except AppError:
        raise
    except Exception as exc:
        raise VectorStoreError(VECTOR_STORE_ERROR_MESSAGE) from exc
