"""Azure AI Search store: a skeleton showing how to add a cloud vector store.

What it is:
    A skeleton for a vector store (a database that finds the text chunks most
    related to a question) backed by Azure AI Search. The methods are empty:
    each one says which Azure calls to make. Azure is just one example; the
    same steps work for any cloud store.

When to use it:
    Only once you have finished it. Until then, picking it
    (VECTOR_STORE__PROVIDER=azure_search) stops the app with a
    NotImplementedError that points to this file, so it can never silently
    return no results. Use the default in_memory store (in_memory.py) instead.

How to use it (how to finish it):
    1. Install the Azure client library:   uv sync --extra azure
    2. In the Azure portal, create a search index (default name
       "knowledge-base") with these fields:
           id         string, key
           content    string, searchable
           source     string, filterable
           embedding  a vector field (list of single-precision numbers) whose
                      size matches EMBEDDING__DIMENSIONS
    3. Set AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY and a real embedding
       model (e.g. EMBEDDING__MODEL=azure:<deployment>). An embedding is a list
       of numbers that captures a text's meaning; the "fake" provider returns
       all zeros, which a vector search cannot rank.
    4. Fill in the methods below.
       Ingestion already puts each chunk's vector in document["embedding"].
       search() only gets the query text, so it must embed the query itself:
       give this class an EmbeddingService and pass it in from containers.py.
    5. Delete the `raise` in __init__ and create the client there (example
       below).
    6. Test it with the same checks as tests/unit/test_vector_store.py.

How to change it:
    You could add any other store (for example Qdrant, pgvector or Pinecone)
    the same way: a class with the async methods listed in base.py, plus one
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
    """A VectorStore backed by Azure AI Search. Not built yet.

    Creating it raises NotImplementedError, so nobody mistakes it for a
    working store. See the top of this file for how to finish it.
    """

    def __init__(self, settings: VectorStoreSettings) -> None:
        """Keep the settings. Delete the `raise` once the methods are filled in.

        Creating the client looks like this:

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
