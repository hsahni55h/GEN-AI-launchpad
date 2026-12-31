"""Ingestion service: adds documents to the knowledge base so agents can find them.

What it is:
    The RAG (retrieval-augmented generation) ingestion steps: split the text
    into chunks (small overlapping pieces), turn each chunk into an embedding
    (a list of numbers that captures its meaning), and save both in the
    vector store. Re-ingesting the same source replaces its old chunks.

When to use it:
    Behind POST /ingest, or from your own scripts. It takes text only and
    never reads files by path, so callers can't read files on the server.
    Turn a PDF or DOCX into plain text first.

How to use it:
    result = await ingestion_service.ingest_text(text, source="refund_policy.txt")
    await ingestion_service.delete_document("refund_policy.txt")

How to change it:
    Change the chunking in rag/chunker.py, the embedding model in
    rag/embedder.py, and the store in containers.py.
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

    The same source and index always give the same id (a UUID5: an id made
    by hashing a text), so re-ingesting a document overwrites its chunks
    instead of adding a second copy.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}\n{index}"))


@dataclass
class IngestedDocument:
    """What ingest_text() returns.

    Attributes:
        source: The `source` you passed in (file name, URL, ...).
        chunk_count: How many chunks were saved.
        document_ids: The id of each saved chunk in the vector store.
    """

    source: str
    chunk_count: int
    document_ids: list[str] = field(default_factory=list)


class IngestionService:
    """Chunk, embed and save documents in the vector store; also delete and list them.

    containers.py creates one and shares it, so the embedding client is
    reused across requests. It keeps no state of its own.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingService,
    ) -> None:
        """Keep the vector store and the embedding service."""
        self._vector_store = vector_store
        self._embedder = embedder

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
        """Split, embed and save a document's text, replacing any older version.

        Args:
            text: The full document text.
            source: A unique name for the document (file name, URL, title).
                Re-ingesting the same source replaces the old version; it is
                also how you delete the document later.
            metadata: Extra values saved with every chunk, e.g.
                {"doc_type": "policy"}.
            chunk_strategy: "fixed" cuts every `chunk_size` characters with
                overlap; "paragraph" cuts at paragraph breaks.
            chunk_size: Target chunk size in characters (512 is about 128
                tokens; a token is a piece of a word).
            chunk_overlap: Characters shared by neighbouring chunks, so a
                sentence cut in two is still found.

        Returns:
            The source, the number of chunks and their ids.

        Raises:
            ValueError: `text` is empty.
            VectorStoreError: The vector store failed (the API answers 502).

        Example:
            result = await ingestion_service.ingest_text(
                "Refunds within 30 days...", source="refund_policy.txt",
                metadata={"doc_type": "policy"},
            )
            print(result.chunk_count)
        """
        if not text or not text.strip():
            raise ValueError("Cannot ingest empty text.")

        with start_span("ingestion_service.ingest_text", {"source": source}):
            logger.info("Starting ingestion", source=source, text_length=len(text))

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

            # One batched call for all chunks is faster than one call per chunk.
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = await self._embedder.embed_batch(chunk_texts)

            extra_meta = metadata or {}
            documents = []
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                doc = chunk.to_document(source=source, extra_metadata=extra_meta)
                doc["id"] = chunk_id(source, chunk.index)  # same id on every re-ingest
                doc["embedding"] = embedding
                documents.append(doc)

            # A store failure becomes a VectorStoreError (502), not an
            # unexplained 500.
            with vector_store_errors():
                ids = await self._vector_store.upsert(documents)

                # If the older version had more chunks, delete the leftover ones.
                await self._vector_store.delete_by_source(source, keep_ids=set(ids))

            logger.info(
                "Ingestion complete",
                source=source,
                chunk_count=len(chunks),
                stored_ids=len(ids),
            )

            return IngestedDocument(source=source, chunk_count=len(chunks), document_ids=ids)

    async def delete_document(self, source: str) -> int:
        """Delete every chunk saved under `source` and return how many were deleted.

        It asks the vector store itself, so it works after a restart and from
        any copy of the app. Returns 0 if the source is unknown.
        """
        with vector_store_errors():
            removed = await self._vector_store.delete_by_source(source)
        if removed == 0:
            logger.warning("delete_document: source not found", source=source)
        else:
            logger.info("Document deleted", source=source, chunks_removed=removed)
        return removed

    async def list_sources(self) -> list[str]:
        """Return the source names of all documents in the knowledge base, sorted.

        Read from the vector store, so the in-memory store forgets them on
        restart.
        """
        with vector_store_errors():
            return await self._vector_store.list_sources()
