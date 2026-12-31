"""Azure AI Search store: an empty skeleton, NOT BUILT YET.

Picking it (VECTOR_STORE__PROVIDER=azure_search) stops with a
NotImplementedError that points here. It used to quietly return no results,
which looked like "nothing found" and hid the problem. Until you build it, use
the default in_memory store (vectorstore/in_memory.py).

───────────────────────────────────────────────────────────────────────────────
HOW TO BUILD IT
───────────────────────────────────────────────────────────────────────────────
1. Install the Azure client library:   uv sync --extra azure
2. In the Azure portal, create a search index (default name "knowledge-base")
   with these fields:
       id         string, key
       content    string, searchable
       source     string, filterable
       embedding  collection of single-precision numbers (a vector field) whose
                  size matches EMBEDDING__DIMENSIONS
3. Set AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY and a real embedding model
   (e.g. EMBEDDING__MODEL=azure:<deployment>; the fake one gives all-zero
   vectors, which a vector search cannot rank).
4. Fill in the methods below. Each one has the Azure calls to make.
   Ingestion already puts each chunk's vector in document["embedding"].
   search() only gets the query text, so it must embed the query itself: give
   this class an EmbeddingService and pass it in from containers.py.
5. Delete the `raise` in __init__ and build the client there (example below).
6. Check it with the same steps as tests/unit/test_vector_store.py.

Any other store (Qdrant, pgvector, Pinecone, ...) is built the same way: a
class with these async methods (see vectorstore/base.py), plus one
branch in _build_vector_store() in containers.py.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from genai_template.vectorstore.base import SearchResult

if TYPE_CHECKING:
    from genai_template.settings import VectorStoreSettings

NOT_BUILT_MESSAGE = (
    "The azure_search vector store is not built yet; it is an empty skeleton. "
    "Use VECTOR_STORE__PROVIDER=in_memory for now, or build it by following the "
    "steps at the top of src/genai_template/vectorstore/azure_search.py."
)


class AzureAISearchStore:
    """Skeleton of a VectorStore backed by Azure AI Search. Not built yet.

    Raises NotImplementedError as soon as it is created, so nobody mistakes it
    for a working store. See the module docstring for how to finish it.
    """

    def __init__(self, settings: VectorStoreSettings) -> None:
        """Keep the settings. Delete the `raise` once the methods are filled in.

        Building the client looks like this:

            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents.aio import SearchClient

            self._client = SearchClient(
                endpoint=settings.azure_search_endpoint,
                index_name=settings.index_name,
                credential=AzureKeyCredential(settings.azure_search_api_key),
            )
        """
        self._settings = settings
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, object] | None = None,
    ) -> list[SearchResult]:
        """Find the chunks that best match `query`. Not built yet.

        What to do:
            vector = await self._embedder.embed_text(query)
            results = await self._client.search(
                search_text=query,                       # keyword part
                vector_queries=[VectorizedQuery(          # meaning part
                    vector=vector, k_nearest_neighbors=top_k, fields="embedding")],
                query_type="semantic" if self._settings.use_semantic_ranker else "simple",
                filter=" and ".join(f"{k} eq '{v}'" for k, v in (filters or {}).items()) or None,
                top=top_k,
            )
            then turn each hit into SearchResult(id=..., content=..., score=..., metadata=...).
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def upsert(self, documents: list[dict[str, object]]) -> list[str]:
        """Add or replace chunks and return their ids. Not built yet.

        What to do: give every document an "id" if it has none, then call
        `await self._client.merge_or_upload_documents(documents)` and return the
        ids of the ones that succeeded.
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def delete(self, ids: list[str]) -> None:
        """Remove chunks by id. Not built yet.

        What to do: `await self._client.delete_documents([{"id": i} for i in ids])`.
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int:
        """Remove every chunk of one source (except keep_ids). Not built yet.

        What to do: find the ids with a filter on the "source" field, then
        delete them (escape a ' in the source by doubling it):

            found = await self._client.search(
                search_text="*", filter=f"source eq '{source}'", select=["id"]
            )
            ids = [doc["id"] async for doc in found if doc["id"] not in keep_ids]
            if ids:
                await self._client.delete_documents([{"id": i} for i in ids])
            return len(ids)
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def list_sources(self) -> list[str]:
        """Return the distinct sources in the index. Not built yet.

        What to do: ask for a facet on "source" (mark the field facetable):

            found = await self._client.search(search_text="*", facets=["source,count:1000"], top=0)
            return sorted(f["value"] for f in (await found.get_facets())["source"])
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)

    async def ping(self) -> None:
        """Check the index can be reached (for /ready). Not built yet.

        What to do: make the cheapest call there is, for example:

            await self._client.get_document_count()
        """
        raise NotImplementedError(NOT_BUILT_MESSAGE)
