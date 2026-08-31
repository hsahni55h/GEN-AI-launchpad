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

Two ways to bring in text:
  ingest_text() — you already have the text (e.g. extracted from a PDF elsewhere)
  ingest_file()  — give it a path to a .txt or .md file and it reads it for you

To support more file types (PDF, DOCX, HTML), add a parser branch to
_read_file() below that returns plain text — ingest_text() handles everything
after that.

Deleting a document removes every chunk stored under its source name:
    await ingestion_service.delete_document("refund_policy.txt")
To update a document, just re-ingest it with the same source — that replaces
the old chunks.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span
from genai_template.rag.chunker import chunk_document

if TYPE_CHECKING:
    from genai_template.rag.embedder import EmbeddingService
    from genai_template.vectorstore.base import VectorStore

logger = get_logger(__name__)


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

        # Source -> list[chunk_id] mapping, kept in memory for delete_document().
        # In a production system, persist this to the database instead.
        self._source_index: dict[str, list[str]] = {}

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
                doc["embedding"] = embedding  # attach the vector
                documents.append(doc)

            # Step 4 — Upsert into vector store
            ids = await self._vector_store.upsert(documents)

            # Track IDs by source so we can delete later
            # If source already existed, replace the old IDs
            self._source_index[source] = ids

            logger.info(
                "Ingestion complete",
                source=source,
                chunk_count=len(chunks),
                stored_ids=len(ids),
            )

            return IngestedDocument(source=source, chunk_count=len(chunks), document_ids=ids)

    # Ingest a file
    async def ingest_file(
        self,
        file_path: str | pathlib.Path,
        source: str | None = None,
        *,
        metadata: dict[str, object] | None = None,
        chunk_strategy: Literal["fixed", "paragraph"] = "fixed",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> IngestedDocument:
        """Ingest a file from disk.

        Reads the file, extracts its text, and delegates to ingest_text().
        Currently supports .txt and .md files.

        To add support for more file types (PDF, DOCX, HTML):
        1. Add a parser branch in _read_file()
        2. Return plain text — ingest_text() handles the rest.

        Args:
            file_path:      Path to the file to ingest.
            source:         Optional override for the source identifier.
                            Defaults to the filename (e.g. "policy.txt").
            metadata:       Extra metadata stored with every chunk.
            chunk_strategy: Chunking strategy ("fixed" or "paragraph").
            chunk_size:     Target chunk size in characters.
            chunk_overlap:  Overlap between consecutive chunks.

        Returns:
            IngestedDocument with source, chunk_count, and document_ids.

        Raises:
            FileNotFoundError: If file_path doesn't exist.
            ValueError: If the file type is not supported.
        """
        path = pathlib.Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        text = _read_file(path)
        file_source = source or path.name

        return await self.ingest_text(
            text=text,
            source=file_source,
            metadata=metadata,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # Delete
    async def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a document source.

        Removes chunks tracked in the in-memory source index.  This is
        sufficient for development — in production, you'd query the vector
        store directly by source metadata or store IDs in the database.

        Args:
            source: The source identifier used when the document was ingested.

        Returns:
            Number of chunks deleted.  Returns 0 if source not found.
        """
        ids = self._source_index.pop(source, [])

        if not ids:
            logger.warning("delete_document: source not found in index", source=source)
            return 0

        await self._vector_store.delete(ids)
        logger.info("Document deleted", source=source, chunks_removed=len(ids))
        return len(ids)

    def list_sources(self) -> list[str]:
        """Return the sources that have been ingested in this session.

        Note: this list is in-memory only and resets when the process restarts.
        For persistent tracking, store source → IDs in the database.
        """
        return list(self._source_index.keys())


# File reader
def _read_file(path: pathlib.Path) -> str:
    """Read a file and return its text content.

    Currently supports plain text (.txt), markdown (.md), and reStructuredText (.rst).
    Extend this function to add more file types.

    Args:
        path: Path to the file.

    Returns:
        Extracted plain text.

    Raises:
        ValueError: If the file extension is not supported.

    To add PDF support, install pypdf (pip install pypdf) and add:

        elif suffix == ".pdf":
            import pypdf
            reader = pypdf.PdfReader(str(path))
            return "\\n\\n".join(page.extract_text() for page in reader.pages)

    To add DOCX support, install python-docx (pip install python-docx) and add:

        elif suffix == ".docx":
            from docx import Document
            doc = Document(str(path))
            return "\\n\\n".join(p.text for p in doc.paragraphs if p.text.strip())
    """
    suffix = path.suffix.lower()

    if suffix in (".txt", ".md", ".rst"):
        return path.read_text(encoding="utf-8")

    # Add more file types here, e.g.:
    # elif suffix == ".pdf":   ...
    # elif suffix == ".docx":  ...
    # elif suffix == ".html":  ...

    else:
        raise ValueError(
            f"Unsupported file type: {suffix!r}. "
            f"Supported: .txt, .md, .rst. "
            f"To add more, extend _read_file() in services/ingestion_service.py"
        )
