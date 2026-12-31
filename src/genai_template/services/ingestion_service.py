"""Ingestion service — the full RAG ingestion pipeline: chunk, embed, store.

This service takes raw text and turns it into searchable knowledge-base entries,
in three steps:

1. chunk_document() splits the text into overlapping chunks
2. embedder.embed_batch() converts every chunk's text into a vector, in one batched call
3. vector_store.upsert() stores the chunks, their vectors, and any metadata

Example — ingesting a document, then asking about it:

    result = await ingestion_service.ingest_text(
        text="Our refund policy allows returns within 30 days of purchase...",
        source="refund_policy.txt",
        metadata={"doc_type": "policy", "version": "2024"},
    )
    print(f"Stored {result.chunk_count} chunks with IDs: {result.document_ids}")

    # Later, a question about this document (via the /chat endpoint) reaches the
    # QA agent, which calls search_knowledge_base() — that's what actually
    # queries the vector store and finds these chunks.

The service only accepts text. It never reads files from the server's disk by
path, because a caller could then read any file the server can see. To ingest
a PDF, DOCX or other file, turn it into plain text first and pass that text to
ingest_text().

Deleting a document removes every chunk stored under its source name:
    await ingestion_service.delete_document("refund_policy.txt")
To update a document, just re-ingest it with the same source — that replaces
the old chunks.

How re-ingesting avoids duplicates: each chunk's id is made from its source
and its position (chunk_id("policy.txt", 0) is always the same id). So
ingesting the same source again overwrites the same ids instead of adding new
ones. If the new version has fewer chunks, the leftover old ones are deleted.
Delete and list ask the vector store by the "source" metadata field, so they
work after a restart and from any app instance.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span
from genai_template.rag.chunker import chunk_document
from genai_template.vectorstore.base import vector_store_errors

if TYPE_CHECKING:
    from genai_template.rag.embedder import EmbeddingService
    from genai_template.vectorstore.base import VectorStore

logger = get_logger(__name__)


def chunk_id(source: str, index: int) -> str:
    """Return the fixed id of chunk number `index` of `source`.

    The same source and index always give the same id (a UUID5, i.e. a hash
    of the text "source + index"), which is what makes re-ingesting a
    document replace its chunks rather than add a second copy.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}\n{index}"))


# Result model
@dataclass
class IngestedDocument:
    """Result of a successful ingestion call.

    Attributes:
        source:       The identifier you passed as `source` (filename, URL, etc.)
        chunk_count:  How many chunks were created and stored.
        document_ids: Vector store IDs for each stored chunk.
                      Use these with vector_store.delete() for fine-grained removal.
    """

    source: str
    chunk_count: int
    document_ids: list[str] = field(default_factory=list)


# Service
class IngestionService:
    """Orchestrates the full RAG ingestion pipeline: chunk → embed → upsert.

    Instantiated as a Singleton in the DI container so the embedder client
    is reused across requests (avoids re-authenticating on every ingest).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingService,
    ) -> None:
        """
        Args:
            vector_store: Where to store the embedded chunks.
            embedder:     The embedding service that converts text to vectors.
        """
        self._vector_store = vector_store
        self._embedder = embedder

    # Ingest raw text
    async def ingest_text(
        self,
        text: str,
        source: str,
        *,
        metadata: dict[str, object] | None = None,
        chunk_strategy: Literal["fixed", "paragraph"] = "fixed",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> IngestedDocument:
        """Ingest a text string into the vector store.

        This is the main ingestion entry point.  It chunks the text, embeds
        all chunks in one batched API call, and upserts everything.

        Args:
            text:           The full document text to ingest.
            source:         A human-readable identifier (filename, URL, doc title).
                            Used for filtering and deletion.  Must be unique per
                            logical document — re-ingesting the same source
                            replaces the previous version.
            metadata:       Extra key-value pairs stored with every chunk.
                            Example: {"doc_type": "policy", "author": "Legal"}
            chunk_strategy: How to split the text.
                            "fixed" (default) — fixed character size with overlap.
                            "paragraph" — split on paragraph boundaries.
            chunk_size:     Target chunk size in characters.  Default 512 (~128 tokens).
            chunk_overlap:  Overlap between consecutive chunks.  Default 64 (~16 tokens).

        Returns:
            IngestedDocument with source, chunk_count, and document_ids.

        Raises:
            ValueError: If text is empty.
        """
        if not text or not text.strip():
            raise ValueError("Cannot ingest empty text.")

        with start_span("ingestion_service.ingest_text", {"source": source}):
            logger.info("Starting ingestion", source=source, text_length=len(text))

            # Step 1 — Chunk
            chunks = chunk_document(
                text,
                strategy=chunk_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            if not chunks:
                logger.warning("No chunks produced — text may be too short", source=source)
                return IngestedDocument(source=source, chunk_count=0, document_ids=[])

            logger.info("Text chunked", source=source, chunk_count=len(chunks))

            # Step 2 — Embed all chunks in one batched API call
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = await self._embedder.embed_batch(chunk_texts)

            # Step 3 — Build document dicts for upsert
            extra_meta = metadata or {}
            documents = []
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                doc = chunk.to_document(source=source, extra_metadata=extra_meta)
                doc["id"] = chunk_id(source, chunk.index)  # same id on every re-ingest
                doc["embedding"] = embedding  # attach the vector
                documents.append(doc)

            # Steps 4 and 5 talk to the store; a failure there becomes a
            # VectorStoreError (502) instead of an unexplained 500.
            with vector_store_errors():
                # Step 4 — Upsert into vector store (overwrites an earlier version)
                ids = await self._vector_store.upsert(documents)

                # Step 5 — If an earlier version had more chunks, drop the extra ones
                await self._vector_store.delete_by_source(source, keep_ids=set(ids))

            logger.info(
                "Ingestion complete",
                source=source,
                chunk_count=len(chunks),
                stored_ids=len(ids),
            )

            return IngestedDocument(source=source, chunk_count=len(chunks), document_ids=ids)

    # Delete
    async def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a document source.

        Asks the vector store for every chunk whose "source" metadata matches,
        so it works even if the document was ingested by another app
        instance or before a restart.

        Args:
            source: The source identifier used when the document was ingested.

        Returns:
            Number of chunks deleted.  Returns 0 if source not found.
        """
        with vector_store_errors():
            removed = await self._vector_store.delete_by_source(source)
        if removed == 0:
            logger.warning("delete_document: source not found", source=source)
        else:
            logger.info("Document deleted", source=source, chunks_removed=removed)
        return removed

    async def list_sources(self) -> list[str]:
        """Return the sources of all documents in the knowledge base, sorted.

        Read from the vector store itself, so it is as lasting as the store
        (the in_memory store forgets everything on restart).
        """
        with vector_store_errors():
            return await self._vector_store.list_sources()
