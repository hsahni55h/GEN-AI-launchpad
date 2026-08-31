"""Ingestion endpoints — POST /ingest and DELETE /ingest/{source}.

These endpoints give you a REST interface to the RAG ingestion pipeline:

  POST   /ingest               — Ingest text into the knowledge base
  POST   /ingest/file          — Ingest a file by path (server-side path)
  DELETE /ingest/{source}      — Remove all chunks for a document source
  GET    /ingest/sources        — List all ingested sources (in-memory, this session)

───────────────────────────────────────────────────────────────────────────────
QUICK START — complete RAG workflow
───────────────────────────────────────────────────────────────────────────────
1. Ingest a document:
    POST /api/v1/ingest
    {
      "text": "Our refund policy allows returns within 30 days...",
      "source": "refund_policy.txt"
    }

2. Ask a question (the agent will search the knowledge base automatically):
    POST /api/v1/chat
    {"message": "What is the refund policy?"}

3. Remove the document later:
    DELETE /api/v1/ingest/refund_policy.txt

───────────────────────────────────────────────────────────────────────────────
CHUNKING PARAMETERS
───────────────────────────────────────────────────────────────────────────────
The request body accepts optional chunking parameters so callers can tune
quality for their document type:

  chunk_strategy  "fixed" (default) or "paragraph"
  chunk_size      target characters per chunk (default 512 ≈ 128 tokens)
  chunk_overlap   overlap between chunks (default 64 ≈ 16 tokens)

See rag/chunker.py for guidance on choosing values.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from genai_template.api.deps import CurrentUser, RequestId
from genai_template.containers import ApplicationContainer
from genai_template.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingest", tags=["ingestion"])


# ─── Request / Response Models ───────────────────────────────────────────────
class IngestTextRequest(BaseModel):
    """Request body for POST /ingest."""

    text: str = Field(
        min_length=1,
        max_length=2_000_000,  # ~500k tokens — generous limit for large documents
        description="The full document text to ingest into the knowledge base",
    )
    source: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Unique identifier for this document (filename, URL, title, etc.). "
            "Used for filtering search results and deleting the document later. "
            "Re-ingesting the same source replaces the previous version."
        ),
    )
    metadata: dict[str, object] | None = Field(
        default=None,
        description=(
            "Optional key-value pairs stored with every chunk. "
            'Example: {"doc_type": "policy", "department": "legal"}'
        ),
    )
    chunk_strategy: Literal["fixed", "paragraph"] = Field(
        default="fixed",
        description=(
            "How to split the document into chunks. "
            "'fixed': fixed character size with overlap (reliable, any document). "
            "'paragraph': split on paragraph boundaries (better for prose/articles)."
        ),
    )
    chunk_size: int = Field(
        default=512,
        ge=64,
        le=8192,
        description="Target characters per chunk (default 512 ≈ 128 tokens)",
    )
    chunk_overlap: int = Field(
        default=64,
        ge=0,
        le=1024,
        description="Characters repeated at the start of each new chunk (default 64)",
    )


class IngestFileRequest(BaseModel):
    """Request body for POST /ingest/file."""

    file_path: str = Field(
        description=(
            "Absolute path to the file on the server filesystem. Supported types: .txt, .md, .rst"
        )
    )
    source: str | None = Field(
        default=None,
        description="Optional source override.  Defaults to the filename.",
    )
    metadata: dict[str, object] | None = Field(default=None)
    chunk_strategy: Literal["fixed", "paragraph"] = "fixed"
    chunk_size: int = Field(default=512, ge=64, le=8192)
    chunk_overlap: int = Field(default=64, ge=0, le=1024)


class IngestResponse(BaseModel):
    """Response from POST /ingest and POST /ingest/file."""

    source: str
    chunk_count: int = Field(description="Number of chunks created and stored")
    document_ids: list[str] = Field(description="Vector store IDs for each chunk")
    message: str = Field(description="Human-readable result summary")


class DeleteResponse(BaseModel):
    """Response from DELETE /ingest/{source}."""

    source: str
    chunks_removed: int
    message: str


class ListSourcesResponse(BaseModel):
    """Response from GET /ingest/sources."""

    sources: list[str]
    count: int


# ─── Dependency helper ───────────────────────────────────────────────────────
def get_ingestion_service(request: Request) -> IngestionService:
    """Resolve IngestionService from the single app-wide container (built once in main.py)."""
    container: ApplicationContainer = request.app.state.container
    return container.ingestion_service()


# ─── Endpoints ───────────────────────────────────────────────────────────────
@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_text(
    body: IngestTextRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Ingest a text document into the knowledge base.

    Splits the text into chunks, embeds them, and stores them in the vector
    store.  The chunks become immediately searchable by the QA agent.

    After ingesting, use POST /chat to ask questions about the document.
    """
    try:
        result = await service.ingest_text(
            text=body.text,
            source=body.source,
            metadata=body.metadata,
            chunk_strategy=body.chunk_strategy,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    return IngestResponse(
        source=result.source,
        chunk_count=result.chunk_count,
        document_ids=result.document_ids,
        message=f"Successfully ingested '{result.source}' into {result.chunk_count} chunk(s).",
    )


@router.post("/file", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_file(
    body: IngestFileRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Ingest a text file from the server filesystem.

    Reads the file at the given path, extracts its text, and runs the
    standard ingestion pipeline.  Useful for batch ingestion scripts
    or when files are already present on the server.

    Supported file types: .txt, .md, .rst
    To add PDF or DOCX support, extend _read_file() in ingestion_service.py.
    """
    try:
        result = await service.ingest_file(
            file_path=body.file_path,
            source=body.source,
            metadata=body.metadata,
            chunk_strategy=body.chunk_strategy,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    return IngestResponse(
        source=result.source,
        chunk_count=result.chunk_count,
        document_ids=result.document_ids,
        message=f"Successfully ingested '{result.source}' into {result.chunk_count} chunk(s).",
    )


@router.delete("/{source:path}", response_model=DeleteResponse)
async def delete_document(
    source: str,
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> DeleteResponse:
    """Remove all chunks for a document from the knowledge base.

    Deletes every chunk whose source matches the given identifier.
    The source must match exactly what was used when ingesting.

    Example:
        DELETE /api/v1/ingest/policy.txt
        DELETE /api/v1/ingest/https://example.com/page
    """
    removed = await service.delete_document(source)

    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source '{source}' not found. Available sources: {service.list_sources()}",
        )

    return DeleteResponse(
        source=source,
        chunks_removed=removed,
        message=f"Removed {removed} chunk(s) for '{source}'.",
    )


@router.get("/sources", response_model=ListSourcesResponse)
async def list_sources(
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> ListSourcesResponse:
    """List all document sources ingested in this session.

    Returns the source identifiers of documents currently in the knowledge
    base (as tracked by this process).  Note: this list is in-memory and
    resets when the server restarts.  For persistent tracking, extend
    IngestionService to record sources in the database.
    """
    sources = service.list_sources()
    return ListSourcesResponse(sources=sources, count=len(sources))
