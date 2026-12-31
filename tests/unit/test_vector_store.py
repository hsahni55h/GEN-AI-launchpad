"""Tests for the document (vector) store defaults.

With no settings at all, ingesting text must store it and searching must find
it again. Re-ingesting a source replaces it (bug 42) and deleting asks the
store by source, so it works from a new service instance (bug 24). The
unfinished azure_search skeleton must fail loudly, not pretend.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from genai_template.containers import _build_vector_store
from genai_template.rag.embedder import build_embedder
from genai_template.services.ingestion_service import IngestionService
from genai_template.settings import Settings, VectorStoreSettings
from genai_template.vectorstore.azure_search import AzureAISearchStore
from genai_template.vectorstore.in_memory import InMemoryVectorStore, _tfidf_score, _tokenise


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


def test_unbuilt_provider_cannot_be_chosen() -> None:
    """A store with no code in the repo (e.g. qdrant) is rejected by the settings."""
    with pytest.raises(ValidationError):
        VectorStoreSettings(provider="qdrant")


def _brute_force_scores(store: InMemoryVectorStore, query: str) -> dict[str, float]:
    """Score every stored document the slow way, recounting the corpus for this query.

    This is how search worked before the word counts were kept up to date.
    """
    docs = list(store._documents.values())
    terms = _tokenise(query)
    idf = {
        t: math.log((len(docs) + 1) / (sum(t in d.terms for d in docs) + 1)) + 1.0 for t in terms
    }
    scores = {d.id: round(_tfidf_score(terms, d.terms, idf), 4) for d in docs}
    return {doc_id: score for doc_id, score in scores.items() if score > 0}


async def test_search_scores_stay_correct_after_adds_replaces_and_deletes() -> None:
    """The kept-up-to-date word counts give the same scores as recounting every time."""
    store = InMemoryVectorStore()
    await store.upsert(
        [
            {"id": "a", "content": "refund policy for returns", "source": "one"},
            {"id": "b", "content": "shipping policy and refund times", "source": "one"},
            {"id": "c", "content": "reset your password", "source": "two"},
            {"id": "d", "content": "the refund", "source": "three"},
        ]
    )
    await store.upsert([{"id": "b", "content": "free shipping", "source": "one"}])  # replace
    await store.delete(["c", "missing"])
    await store.delete_by_source("three")

    for query in ["refund policy", "shipping", "password", "free refund"]:
        hits = await store.search(query, top_k=10)
        assert {h.id: h.score for h in hits} == _brute_force_scores(store, query)

    # Words no document contains any more are dropped from the counts.
    assert "password" not in store._doc_freq
    assert store._doc_freq["refund"] == 1
