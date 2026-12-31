"""In-memory vector store — zero-dependency implementation for development and testing.

───────────────────────────────────────────────────────────────────────────────
WHEN TO USE THIS
───────────────────────────────────────────────────────────────────────────────
Use this store when:
  • You're running locally and don't want to spin up Azure AI Search or Qdrant
  • You're writing tests and need a real store (not the FakeVectorStore no-op)
  • You're prototyping a new RAG pipeline and want instant feedback

Do NOT use this in production:
  • All data is lost when the process restarts
  • Search uses keyword overlap, not semantic similarity — it won't understand
    synonyms or paraphrasing the way a real vector store will
  • Performance degrades linearly with document count (no index)

───────────────────────────────────────────────────────────────────────────────
HOW SEARCH WORKS
───────────────────────────────────────────────────────────────────────────────
This store uses TF-IDF-style keyword overlap scoring instead of embedding
similarity.  It tokenises both the query and each stored document into
lowercase words, then scores each document by how many query terms appear
in it, weighted by inverse document frequency (rarer terms score higher).

The store keeps a running count of how many documents contain each word
(the "document frequency"). It is updated on every add and delete, so a
search only looks up the counts for its own words instead of scanning every
stored document again.

This means:
  ✓  Exact keyword matches work well
  ✓  Common words (the, is, a) are down-weighted automatically
  ✗  Synonyms don't match ("car" ≠ "automobile")
  ✗  Paraphrasing doesn't match

For local semantic search without a cloud service, swap this for a Qdrant
store with a local embedding model (e.g. sentence-transformers).

───────────────────────────────────────────────────────────────────────────────
HOW TO TURN IT ON
───────────────────────────────────────────────────────────────────────────────
It is the default (VECTOR_STORE__PROVIDER=in_memory), so there is nothing to
do. containers.py builds it in _build_vector_store().

Because it matches keywords, it ignores the "embedding" vector that ingestion
attaches to each chunk, so the free "fake" embedding provider is all it needs.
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


# ─── Internal Document Representation ────────────────────────────────────────
@dataclass
class _StoredDocument:
    """Internal document with pre-tokenised terms for fast search."""

    id: str
    content: str
    metadata: dict[str, Any]
    terms: list[str]  # lowercased tokens, pre-computed at upsert time


# ─── In-Memory Store ─────────────────────────────────────────────────────────
class InMemoryVectorStore:
    """In-memory keyword store implementing the VectorStore protocol.

    Thread-safe for async single-process use (no concurrent writes in asyncio).
    Not safe for multi-process deployments.

    Usage:
        store = InMemoryVectorStore()
        await store.upsert([{"id": "1", "content": "Hello world", "metadata": {}}])
        results = await store.search("hello", top_k=3)
    """

    def __init__(self) -> None:
        self._documents: dict[str, _StoredDocument] = {}
        # How many stored documents contain each word. Kept up to date on
        # every add and delete, so search doesn't recount the whole corpus.
        self._doc_freq: Counter[str] = Counter()
        logger.info("InMemoryVectorStore initialised (development mode — data not persisted)")

    # ─── VectorStore Protocol ────────────────────────────────────────────────
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search stored documents using TF-IDF keyword scoring.

        Args:
            query: Natural-language query.  Keyword matches score higher.
            top_k: Maximum results to return.
            filters: Optional metadata filters.  Each key-value pair must match
                the document's metadata exactly to be included.
                Example: {"source": "policy.pdf"} returns only docs from that source.

        Returns:
            Up to top_k SearchResult objects, sorted by score descending.
            Returns [] if the store is empty or no documents match.
        """
        if not self._documents:
            return []

        query_terms = _tokenise(query)
        if not query_terms:
            return []

        # Apply metadata filters first — cheaper than scoring
        candidates = list(self._documents.values())
        if filters:
            candidates = [
                doc
                for doc in candidates
                if all(doc.metadata.get(k) == v for k, v in filters.items())
            ]

        if not candidates:
            return []

        # IDF uses the whole corpus (not just the filtered candidates) so
        # scores are comparable across queries
        idf = _compute_idf(query_terms, self._doc_freq, len(self._documents))

        # Score each candidate
        scored: list[tuple[float, _StoredDocument]] = []
        for doc in candidates:
            score = _tfidf_score(query_terms, doc.terms, idf)
            if score > 0:
                scored.append((score, doc))

        # Sort by score descending, take top_k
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
        """Store documents in memory.

        Each document dict must have a "content" key.  An "id" key is optional
        — one is generated if not provided.  All other keys are stored as metadata
        (except "embedding", which keyword search does not need).

        Args:
            documents: List of dicts with at least {"content": "..."}.
                Optional keys: "id", "source", "metadata", or any other string.

        Returns:
            List of document IDs in the same order as the input list.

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

            # Everything else goes into metadata, except the embedding vector:
            # this store doesn't use it, and it would bloat every search result.
            metadata = {k: v for k, v in doc.items() if k not in ("id", "content", "embedding")}

            # Replacing a document with the same id: forget its old words first.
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
        """Remove documents from the store by ID.

        Silently ignores IDs that don't exist.

        Args:
            ids: List of document IDs to remove.
        """
        removed = 0
        for doc_id in ids:
            if self._forget(doc_id):
                removed += 1
        logger.debug("Deleted documents", requested=len(ids), removed=removed)

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Delete every document whose metadata "source" equals `source`.

        Args:
            source: The source name to delete.
            keep_ids: Document ids to leave in place.

        Returns:
            How many documents were deleted.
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
        """Always reachable: the documents live in this process."""

    # ─── Extra Helpers (Not in Protocol) ─────────────────────────────────────
    def count(self) -> int:
        """Return the number of documents currently stored."""
        return len(self._documents)

    def clear(self) -> None:
        """Remove all documents.  Useful in tests for isolation between cases."""
        self._documents.clear()
        self._doc_freq.clear()
        logger.debug("InMemoryVectorStore cleared")

    def _forget(self, doc_id: str) -> bool:
        """Remove one document and its word counts. Returns False if it wasn't stored."""
        doc = self._documents.pop(doc_id, None)
        if doc is None:
            return False
        self._doc_freq.subtract(set(doc.terms))
        # Drop words no document contains any more, so the counter can't grow forever.
        for term in set(doc.terms):
            if self._doc_freq[term] <= 0:
                del self._doc_freq[term]
        return True


# ─── Scoring Helpers ─────────────────────────────────────────────────────────
def _tokenise(text: str) -> list[str]:
    """Lowercase and split text into word tokens, removing punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _compute_idf(
    query_terms: list[str], doc_freq: Counter[str], total_docs: int
) -> dict[str, float]:
    """Compute inverse document frequency for each query term.

    IDF = log((total_docs + 1) / (docs_containing_term + 1)) + 1
    Terms that appear in many documents get a low IDF weight (they're not
    discriminating).  Rare terms get a high weight.  The +1s keep the result
    finite and above zero.

    Args:
        query_terms: Tokenised query terms to compute IDF weights for.
        doc_freq: How many stored documents contain each term.
        total_docs: How many documents are stored in total.

    Returns:
        Mapping of each query term to its IDF weight.
    """
    return {
        term: math.log((total_docs + 1) / (doc_freq[term] + 1)) + 1.0 for term in set(query_terms)
    }


def _tfidf_score(
    query_terms: list[str],
    doc_terms: list[str],
    idf: dict[str, float],
) -> float:
    """Score a document against a query using weighted term frequency.

    Returns a non-negative float.  Higher = more relevant.
    A score of 0 means no query terms were found in the document.

    Args:
        query_terms: Tokenised query terms.
        doc_terms: Tokenised terms for the document being scored.
        idf: Precomputed IDF weight for each query term.

    Returns:
        The relevance score for this document against the query.
    """
    if not doc_terms:
        return 0.0

    doc_term_set = set(doc_terms)
    doc_len = len(doc_terms)
    score = 0.0

    for term in query_terms:
        if term in doc_term_set:
            # Term frequency normalised by document length
            tf = doc_terms.count(term) / doc_len
            score += tf * idf.get(term, 1.0)

    return score
