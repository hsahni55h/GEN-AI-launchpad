"""Tests for the document (vector) store defaults.

With no settings at all, ingesting text must store it and searching must find
it again. Re-ingesting a source replaces it (bug 42) and deleting asks the
store by source, so it works from a new service instance (bug 24). The
unfinished azure_search skeleton must fail loudly, not pretend.
"""

from __future__ import annotations

import pytest

from genai_template.containers import _build_vector_store
from genai_template.rag.embedder import build_embedder
from genai_template.services.ingestion_service import IngestionService
from genai_template.settings import Settings, VectorStoreSettings
from genai_template.vectorstore.azure_search import AzureAISearchStore
from genai_template.vectorstore.in_memory import InMemoryVectorStore


def test_default_store_is_in_memory() -> None:
    """The default store is the one that works with no setup."""
    store = _build_vector_store(Settings().vector_store)
    assert isinstance(store, InMemoryVectorStore)


async def test_ingest_then_search_works_with_default_settings() -> None:
    """Ingest under the defaults returns real ids, and search finds the text."""
    settings = Settings()
    store = _build_vector_store(settings.vector_store)
    service = IngestionService(vector_store=store, embedder=build_embedder(settings.embedding))

    result = await service.ingest_text(
        "Our refund policy allows returns within 30 days of purchase.",
        source="refund_policy.txt",
    )

    assert result.chunk_count == 1
    assert len(result.document_ids) == 1
    assert all(result.document_ids)

    hits = await store.search("refund policy", top_k=3)  # type: ignore[attr-defined]
    assert [hit.id for hit in hits] == result.document_ids
    assert "30 days" in hits[0].content
    assert hits[0].metadata["source"] == "refund_policy.txt"
    assert "embedding" not in hits[0].metadata


LONG_TEXT = " ".join(f"Sentence {i} about refunds and returns." for i in range(60))


def _service(store: InMemoryVectorStore) -> IngestionService:
    return IngestionService(vector_store=store, embedder=build_embedder(Settings().embedding))


async def test_reingesting_the_same_source_keeps_one_copy() -> None:
    store = InMemoryVectorStore()
    first = await _service(store).ingest_text(LONG_TEXT, source="policy.txt", chunk_size=200)
    second = await _service(store).ingest_text(LONG_TEXT, source="policy.txt", chunk_size=200)

    assert first.chunk_count > 1
    assert second.document_ids == first.document_ids
    assert store.count() == first.chunk_count


async def test_reingesting_a_shorter_version_drops_the_leftover_chunks() -> None:
    store = InMemoryVectorStore()
    service = _service(store)
    await service.ingest_text(LONG_TEXT, source="policy.txt", chunk_size=200)
    await service.ingest_text("Refunds within 30 days.", source="other.txt")

    short = await service.ingest_text("Returns are free.", source="policy.txt")

    assert short.chunk_count == 1
    assert store.count() == 2
    hits = await store.search("refunds returns sentence", top_k=50)
    assert {h.metadata["source"] for h in hits} == {"policy.txt", "other.txt"}
    assert [h.content for h in hits if h.metadata["source"] == "policy.txt"] == [
        "Returns are free."
    ]


async def test_delete_works_from_a_fresh_service_instance() -> None:
    store = InMemoryVectorStore()
    ingested = await _service(store).ingest_text(LONG_TEXT, source="policy.txt", chunk_size=200)
    await _service(store).ingest_text("Keep me.", source="keep.txt")

    fresh = _service(store)
    assert await fresh.list_sources() == ["keep.txt", "policy.txt"]
    assert await fresh.delete_document("policy.txt") == ingested.chunk_count
    assert await fresh.delete_document("policy.txt") == 0
    assert await fresh.list_sources() == ["keep.txt"]
    assert store.count() == 1


async def test_extra_metadata_cannot_change_the_source() -> None:
    store = InMemoryVectorStore()
    await _service(store).ingest_text(
        "Some text.", source="real.txt", metadata={"source": "fake.txt", "author": "Legal"}
    )

    hits = await store.search("text")
    assert hits[0].metadata["source"] == "real.txt"
    assert hits[0].metadata["author"] == "Legal"


def test_azure_search_says_it_is_not_built() -> None:
    """Picking azure_search stops with a message that says what to do next."""
    with pytest.raises(NotImplementedError) as error:
        _build_vector_store(VectorStoreSettings(provider="azure_search"))

    message = str(error.value)
    assert "not built yet" in message
    assert "VECTOR_STORE__PROVIDER=in_memory" in message
    assert "vectorstore/azure_search.py" in message


def test_azure_search_cannot_be_created_directly() -> None:
    """Creating the class by hand fails too, so it can never return fake empty results."""
    with pytest.raises(NotImplementedError):
        AzureAISearchStore(settings=VectorStoreSettings())


def test_qdrant_says_it_is_not_built() -> None:
    """qdrant is also not built and says so."""
    with pytest.raises(NotImplementedError, match="not built yet"):
        _build_vector_store(VectorStoreSettings(provider="qdrant"))
