"""Endpoints to add documents to the knowledge base and remove them again.

The knowledge base is what the QA agent searches before it answers (this is
RAG: retrieval-augmented generation). Ingesting a document splits it into
chunks (small pieces of text), turns each into an embedding (a list of
numbers that captures its meaning) and saves them in the vector store.

    POST   /ingest            add a document's text
    DELETE /ingest/{source}   remove every chunk of one document
    GET    /ingest/sources    list the documents in the knowledge base

Example, under the default /api/v1 prefix:

    POST /api/v1/ingest  {"text": "Refunds within 30 days...", "source": "refund_policy.txt"}
    POST /api/v1/chat    {"message": "What is the refund policy?"}
    DELETE /api/v1/ingest/refund_policy.txt

There is no "ingest a file from a server path" endpoint on purpose: it would
let a caller read any file the server can read. Read the file on your side
and send its text. For chunk_strategy, chunk_size and chunk_overlap advice,
see rag/chunker.py.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from pydantic import BaseModel, ConfigDict, Field

from genai_template.api.deps import CurrentUser, RequestId
from genai_template.containers import ApplicationContainer
from genai_template.services.ingestion_service import IngestionService

router = APIRouter(prefix="/ingest", tags=["ingestion"])

# Size limits, so one request can't fill up the server's memory.
MAX_SOURCE_LENGTH = 500
MAX_METADATA_KEYS = 50


class IngestTextRequest(BaseModel):
    """Request body for POST /ingest: the text, its source name and chunk settings."""

    # Unknown fields are an error (422), so a typo such as "session_id"
    # instead of "conversation_id" is reported instead of silently ignored.
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=2_000_000,  # about 500k tokens, enough for a large document
        description="The full document text to ingest into the knowledge base",
    )
    source: str = Field(
        min_length=1,
        max_length=MAX_SOURCE_LENGTH,
        description=(
            "Unique identifier for this document (filename, URL, title, etc.). "
            "Used for filtering search results and deleting the document later. "
            "Re-ingesting the same source replaces the previous version."
        ),
    )
    metadata: dict[str, object] | None = Field(
        default=None,
        max_length=MAX_METADATA_KEYS,
        description=(
            "Optional key-value pairs stored with every chunk "
            f"(at most {MAX_METADATA_KEYS} keys). "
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


class IngestResponse(BaseModel):
    """Response from POST /ingest."""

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


def get_ingestion_service(request: Request) -> IngestionService:
    """Return the IngestionService from the app-wide container that main.py builds once."""
    container: ApplicationContainer = request.app.state.container
    return container.ingestion_service()


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_text(
    body: IngestTextRequest,
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Add a document's text to the knowledge base.

    The text is split into chunks, turned into embeddings and saved. The QA
    agent can search it right away; ask about it with POST /chat. Sending the
    same source again replaces the old version.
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


@router.delete("/{source:path}", response_model=DeleteResponse)
async def delete_document(
    source: Annotated[str, Path(min_length=1, max_length=MAX_SOURCE_LENGTH)],
    user: CurrentUser,
    request_id: RequestId,
    service: IngestionService = Depends(get_ingestion_service),
) -> DeleteResponse:
    """Remove a document from the knowledge base.

    Deletes every chunk whose source is exactly the one given when it was
    ingested. The source may contain slashes, for example:

        DELETE /api/v1/ingest/policy.txt
        DELETE /api/v1/ingest/https://example.com/page

    An unknown source gets a plain 404 that does not list other sources,
    because those may belong to other users.
    """
    removed = await service.delete_document(source)

    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source not found",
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
    """List the sources of all documents in the knowledge base, sorted.

    The list comes from the vector store itself. With the default in-memory
    store it is empty again after a restart, like the documents.
    """
    sources = await service.list_sources()
    return ListSourcesResponse(sources=sources, count=len(sources))
