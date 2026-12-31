"""The VectorStore contract that every document store follows.

What it is:
    A vector store is a database that saves chunks of text (small pieces of
    your documents) and, given a question, returns the chunks most related to
    it. This file defines the methods every store must have, so the rest of
    the app can use any store without knowing which one it is.

    Every saved chunk has a "source" in its metadata (the file name or URL it
    came from). delete_by_source() and list_sources() look the source up in
    the store itself, so they keep working after a restart and across several
    copies of the app.

When to use it:
    - Type hints: accept a `VectorStore`, not a specific store class.
    - Wrap every call to a store in `with vector_store_errors():` so a store
      failure becomes a clean HTTP 502 error instead of a crash.
    - Use clamp_top_k() when the number of results comes from the user or
      the LLM.

How to use it:
    from genai_template.vectorstore.base import VectorStore, vector_store_errors

    async def find(store: VectorStore, question: str) -> list[str]:
        with vector_store_errors():
            results = await store.search(question, top_k=5)
        return [r.content for r in results]

How to change it:
    To add your own store, write a class with the async methods of
    VectorStore below (no base class needed; matching the methods is enough),
    then add a branch for it in _build_vector_store() in containers.py.
    in_memory.py is a complete example; azure_search.py lists the steps for a
    cloud store.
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

    The LLM picks how many results it wants. Without a limit it could ask for
    thousands of chunks, making the prompt huge and expensive. The limit comes
    from the VECTOR_STORE__SEARCH_TOP_K setting.

    Example:
        clamp_top_k(500, limit=20)  # -> 20
        clamp_top_k(0, limit=20)    # -> 1
    """
    return max(1, min(top_k, limit))


@dataclass
class SearchResult:
    """One chunk found by a search.

    Attributes:
        id: The chunk's unique id in the store.
        content: The chunk's text.
        score: How well it matches the question; higher is better. The scale
            depends on the store, so only compare scores from the same store.
        metadata: Extra fields saved with the chunk, such as "source".
    """

    id: str
    content: str
    score: float
    metadata: dict[str, object]


class VectorStore(Protocol):
    """The methods every document store must have.

    This is a Protocol (a list of required methods): a class counts as a
    VectorStore if it has these methods, without inheriting from this class.
    """

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, object] | None = None,
    ) -> list[SearchResult]:
        """Return the chunks that best match `query`, best first.

        Args:
            query: The question or search text, in normal words.
            top_k: The most results to return.
            filters: Only return chunks whose metadata has these exact values,
                for example {"source": "policy.pdf"}.

        Returns:
            Up to `top_k` results, best match first. An empty list if nothing
            matches.
        """
        ...

    async def upsert(
        self,
        documents: list[dict[str, object]],
    ) -> list[str]:
        """Add chunks, or replace the ones whose id already exists.

        Args:
            documents: One dict per chunk. It must have "content"; it may have
                "id", "source", "embedding" (the chunk's vector: a list of
                numbers that captures its meaning) and any other metadata.

        Returns:
            The id of each chunk, in the same order as `documents`.
        """
        ...

    async def delete(self, ids: list[str]) -> None:
        """Delete the chunks with these ids. Ids that don't exist are ignored."""
        ...

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Delete every chunk whose metadata "source" equals `source`.

        Args:
            source: The source name the chunks were saved with.
            keep_ids: Chunk ids NOT to delete. When a document is re-ingested,
                this removes only the chunks left over from its older version.

        Returns:
            How many chunks were deleted (0 if the source is unknown).
        """
        ...

    async def list_sources(self) -> list[str]:
        """Return every distinct "source" in the store, sorted."""
        ...

    async def ping(self) -> None:
        """Check that the store can be reached, and raise an error if not.

        The /ready endpoint calls this. Keep it cheap: make the lightest call
        your store offers (for example, reading the index's stats).
        """
        ...


@contextmanager
def vector_store_errors() -> Iterator[None]:
    """Turn any store failure into a VectorStoreError (HTTP 502).

    The client gets a short, general message; the real error is kept as the
    cause and written to the log. Errors that are already app errors pass
    through unchanged.

    Example:
        with vector_store_errors():
            results = await store.search(query)
    """
    try:
        yield
    except AppError:
        raise
    except Exception as exc:
        raise VectorStoreError(VECTOR_STORE_ERROR_MESSAGE) from exc
