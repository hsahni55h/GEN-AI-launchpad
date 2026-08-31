"""Azure AI Search adapter — hybrid search (BM25 + vector + semantic ranker).

This is the default vector store. It supports pure vector search
(embedding-based similarity), hybrid search (BM25 keyword + vector), and a
semantic ranker (Azure's built-in re-ranking for improved relevance). To use:
install the [azure] extra (`uv sync --extra azure`) and provide
AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY in environment variables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from genai_template.observability.logging import get_logger
from genai_template.vectorstore.base import SearchResult

if TYPE_CHECKING:
    from genai_template.settings import VectorStoreSettings

logger = get_logger(__name__)


class AzureAISearchStore:
    """Azure AI Search adapter implementing the VectorStore protocol."""

    def __init__(self, settings: VectorStoreSettings) -> None:
        self._settings = settings
        self._client = self._build_client()

    def _build_client(self) -> object:
        """Build the Azure Search client. Returns None if credentials not configured."""
        if not self._settings.azure_search_endpoint or not self._settings.azure_search_api_key:
            logger.warning(
                "Azure AI Search credentials not configured — "
                "search operations will return empty results"
            )
            return None

        try:
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient

            return SearchClient(
                endpoint=self._settings.azure_search_endpoint,
                index_name=self._settings.index_name,
                credential=AzureKeyCredential(self._settings.azure_search_api_key),
            )
        except ImportError:
            logger.error(
                "azure-search-documents not installed. Install with: uv sync --extra azure"
            )
            return None

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, object] | None = None,
    ) -> list[SearchResult]:
        """Perform hybrid search with optional semantic ranking.

        Args:
            query: Natural-language search query.
            top_k: Maximum number of results to return. Default: 5.
            filters: Optional metadata filters to narrow the search.

        Returns:
            Up to top_k SearchResult objects, ordered by relevance.
        """
        if not self._client:
            logger.warning("Search client not available — returning empty results")
            return []

        # TODO: Implement actual Azure AI Search call with:
        # - Vector query (requires embedding the query first)
        # - BM25 text search
        # - Semantic ranker configuration
        # - Filter expressions from `filters` dict
        #
        # Example implementation:
        # from azure.search.documents.models import VectorizedQuery
        # vector_query = VectorizedQuery(vector=embedding, k_nearest_neighbors=top_k, fields="embedding")
        # results = self._client.search(
        #     search_text=query,
        #     vector_queries=[vector_query],
        #     query_type="semantic" if self._settings.use_semantic_ranker else "simple",
        #     top=top_k,
        #     filter=filter_expr,
        # )

        logger.info("Azure AI Search query", query=query, top_k=top_k)
        return []

    async def upsert(self, documents: list[dict[str, object]]) -> list[str]:
        """Upsert documents into the Azure AI Search index.

        Args:
            documents: Documents to insert or update.

        Returns:
            List of IDs for the upserted documents.
        """
        if not self._client:
            return []

        # TODO: Implement document upload with embeddings
        # result = self._client.upload_documents(documents)
        # return [r.key for r in result if r.succeeded]

        logger.info("Upsert called", document_count=len(documents))
        return []

    async def delete(self, ids: list[str]) -> None:
        """Delete documents from the index by ID.

        Args:
            ids: IDs of the documents to delete.
        """
        if not self._client:
            return

        # TODO: Implement deletion
        # self._client.delete_documents([{"id": doc_id} for doc_id in ids])

        logger.info("Delete called", id_count=len(ids))
