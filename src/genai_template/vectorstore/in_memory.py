"""A simple document store that keeps everything in the app's memory.

What it is:
    The default vector store (a database that finds the text chunks most
    related to a question). It needs no setup and no extra service. It matches
    on shared words, not on meaning: it ignores the "embedding" (the list of
    numbers that captures a chunk's meaning) that ingestion attaches, so the
    free "fake" embedding provider is all it needs.

When to use it:
    Local development, tests and demos.
    Not for production:
    - All data is lost when the app stops.
    - It only finds exact words: "car" does not match "automobile".
    - Every search looks at every stored chunk, so it slows down as you add
      more.

How to use it:
    It is the default (VECTOR_STORE__PROVIDER=in_memory), so there is nothing
    to set. containers.py creates it in _build_vector_store(). Direct use:

        store = InMemoryVectorStore()
        await store.upsert([{"content": "Refunds within 30 days.", "source": "policy.pdf"}])
        results = await store.search("refund policy", top_k=3)

How search works:
    Text is split into lowercase words. Each chunk is scored with TF-IDF
    (term frequency times inverse document frequency): a chunk scores higher
    when the question's words make up more of it, and rare words count more
    than common ones like "the". The store keeps a running count of how many
    chunks contain each word, so a search doesn't have to recount it.

How to change it:
    To search by meaning, write a store that uses the embeddings (see base.py
    for the methods it needs) and select it in containers.py. You could, for
    example, add one backed by a local database with an embedding model.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from genai_template.observability.logging import get_logger
from genai_template.vectorstore.base import SearchResult

logger = get_logger(__name__)


@dataclass
class _StoredDocument:
    """One saved chunk, with its words already split out for fast search."""

    id: str
    content: str
    metadata: dict[str, Any]
    terms: list[str]  # lowercase words, split once when the chunk is saved


class InMemoryVectorStore:
    """A VectorStore that keeps chunks in a Python dict and matches by words.

    Safe to use from async code in one process. Each copy of the app has its
    own separate data, so don't use it with several app instances.

    Example:
        store = InMemoryVectorStore()
        await store.upsert([{"id": "1", "content": "Hello world"}])
        results = await store.search("hello", top_k=3)
    """

    def __init__(self) -> None:
        """Create an empty store."""
        self._documents: dict[str, _StoredDocument] = {}
        # How many stored chunks contain each word. Updated on every add and
        # delete, so search doesn't have to recount the whole store.
        self._doc_freq: Counter[str] = Counter()
        logger.info("InMemoryVectorStore initialised (development mode — data not persisted)")

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return the chunks that share the most important words with `query`.

        Args:
            query: The question or search text.
            top_k: The most results to return.
            filters: Only return chunks whose metadata has these exact values,
                for example {"source": "policy.pdf"}.

        Returns:
            Up to `top_k` results, best first. An empty list if the store is
            empty or no chunk shares a word with the query.
        """
        if not self._documents:
            return []

        query_terms = _tokenise(query)
        if not query_terms:
            return []

        # Filter first: checking metadata is cheaper than scoring.
        candidates = list(self._documents.values())
        if filters:
            candidates = [
                doc
                for doc in candidates
                if all(doc.metadata.get(k) == v for k, v in filters.items())
            ]

        if not candidates:
            return []

        # Word rarity is measured over the whole store, not just the filtered
        # chunks, so the same word gets the same weight whatever the filter.
        idf = _compute_idf(query_terms, self._doc_freq, len(self._documents))

        scored: list[tuple[float, _StoredDocument]] = []
        for doc in candidates:
            score = _tfidf_score(query_terms, doc.terms, idf)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        results = [
            SearchResult(
                id=doc.id,
                content=doc.content,
                score=round(score, 4),
                metadata=doc.metadata,
            )
            for score, doc in top
        ]

        logger.debug(
            "In-memory search completed",
            query=query[:60],
            candidates=len(candidates),
            results=len(results),
        )
        return results

    async def upsert(self, documents: list[dict[str, Any]]) -> list[str]:
        """Save chunks, replacing any that already have the same id.

        Args:
            documents: One dict per chunk with at least "content". "id" is
                optional (a random one is made if missing). Every other key,
                such as "source", is kept as metadata, except "embedding",
                which this store doesn't use.

        Returns:
            The id of each chunk, in the same order as `documents`.

        Example:
            ids = await store.upsert([
                {"content": "Our refund policy allows returns within 30 days.",
                 "source": "policy.pdf", "chunk_index": 0},
            ])
        """
        ids: list[str] = []
        for doc in documents:
            doc_id = str(doc.get("id") or uuid.uuid4())
            content = str(doc.get("content", ""))

            # Drop the embedding: this store doesn't use it, and it would make
            # every search result much bigger.
            metadata = {k: v for k, v in doc.items() if k not in ("id", "content", "embedding")}

            # If this id is already stored, remove the old chunk's word counts first.
            self._forget(doc_id)
            stored = _StoredDocument(
                id=doc_id,
                content=content,
                metadata=metadata,
                terms=_tokenise(content),
            )
            self._documents[doc_id] = stored
            self._doc_freq.update(set(stored.terms))
            ids.append(doc_id)

        logger.debug("Upserted documents", count=len(documents), total_stored=len(self._documents))
        return ids

    async def delete(self, ids: list[str]) -> None:
        """Delete the chunks with these ids. Ids that don't exist are ignored."""
        removed = 0
        for doc_id in ids:
            if self._forget(doc_id):
                removed += 1
        logger.debug("Deleted documents", requested=len(ids), removed=removed)

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Delete every chunk whose metadata "source" equals `source`.

        Args:
            source: The source name to delete.
            keep_ids: Chunk ids to leave in place.

        Returns:
            How many chunks were deleted.
        """
        doomed = [
            doc_id
            for doc_id, doc in self._documents.items()
            if doc.metadata.get("source") == source and doc_id not in keep_ids
        ]
        for doc_id in doomed:
            self._forget(doc_id)
        logger.debug("Deleted documents by source", source=source, removed=len(doomed))
        return len(doomed)

    async def list_sources(self) -> list[str]:
        """Return every distinct "source" stored, sorted."""
        return sorted(
            {str(d.metadata["source"]) for d in self._documents.values() if "source" in d.metadata}
        )

    async def ping(self) -> None:
        """Do nothing: the data lives inside this process, so it is always reachable."""

    # Extra helpers, not part of the VectorStore contract.

    def count(self) -> int:
        """Return how many chunks are stored."""
        return len(self._documents)

    def clear(self) -> None:
        """Delete every chunk. Handy in tests to start each case empty."""
        self._documents.clear()
        self._doc_freq.clear()
        logger.debug("InMemoryVectorStore cleared")

    def _forget(self, doc_id: str) -> bool:
        """Remove one chunk and its word counts. Return False if it wasn't stored."""
        doc = self._documents.pop(doc_id, None)
        if doc is None:
            return False
        self._doc_freq.subtract(set(doc.terms))
        # Drop words no chunk contains any more, so the counter can't grow forever.
        for term in set(doc.terms):
            if self._doc_freq[term] <= 0:
                del self._doc_freq[term]
        return True


def _tokenise(text: str) -> list[str]:
    """Split text into lowercase words (letters and digits only)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _compute_idf(
    query_terms: list[str], doc_freq: Counter[str], total_docs: int
) -> dict[str, float]:
    """Give each query word a weight: rare words weigh more than common ones.

    This is the IDF (inverse document frequency) part of TF-IDF:
    log((total_docs + 1) / (chunks_with_word + 1)) + 1.
    The +1s keep the weight finite and above zero.

    Args:
        query_terms: The query's words.
        doc_freq: How many stored chunks contain each word.
        total_docs: How many chunks are stored in total.

    Returns:
        Each query word mapped to its weight.
    """
    return {
        term: math.log((total_docs + 1) / (doc_freq[term] + 1)) + 1.0 for term in set(query_terms)
    }


def _tfidf_score(
    query_terms: list[str],
    doc_terms: list[str],
    idf: dict[str, float],
) -> float:
    """Score one chunk against the query. Higher is better; 0 means no shared words.

    For each query word found in the chunk, add (how often it appears in the
    chunk / chunk length) times the word's weight from _compute_idf().

    Args:
        query_terms: The query's words.
        doc_terms: The chunk's words.
        idf: The weight of each query word.

    Returns:
        The chunk's score (0 or more).
    """
    if not doc_terms:
        return 0.0

    doc_term_set = set(doc_terms)
    doc_len = len(doc_terms)
    score = 0.0

    for term in query_terms:
        if term in doc_term_set:
            tf = doc_terms.count(term) / doc_len
            score += tf * idf.get(term, 1.0)

    return score
