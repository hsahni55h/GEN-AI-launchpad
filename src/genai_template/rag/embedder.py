"""Embedding service — converts text into vector representations.

Embeddings are the bridge between raw text and the vector store.  Every chunk
you ingest and every query you search with must pass through an embedding model
to become a list of floats that the vector store can compare by similarity.

───────────────────────────────────────────────────────────────────────────────
PROVIDERS
───────────────────────────────────────────────────────────────────────────────
  fake         — Returns zero vectors.  No API calls, no dependencies.
                 Use in dev (in_memory vector store doesn't need real embeddings)
                 and in tests.  DO NOT use with Azure Search or Qdrant.

  openai       — Uses OpenAI's text-embedding-3-small (or any other model).
                 Requires: LLM__OPENAI_API_KEY env var.

  azure_openai — Uses an Azure OpenAI embedding deployment.
                 Requires: LLM__AZURE_OPENAI_ENDPOINT and
                           LLM__AZURE_OPENAI_API_KEY env vars.
                 Set embedding.azure_deployment to your deployment name.

───────────────────────────────────────────────────────────────────────────────
CONFIGURATION
───────────────────────────────────────────────────────────────────────────────
Set with environment variables or the .env file:
    EMBEDDING__PROVIDER=fake        # fake | openai | azure_openai
    EMBEDDING__MODEL=text-embedding-3-small
    EMBEDDING__DIMENSIONS=1536
    EMBEDDING__BATCH_SIZE=100       # chunks per API call (cost efficiency)

The API key and endpoint are shared with the LLM settings, so these are enough:
    OPENAI_API_KEY=sk-...           (or LLM__OPENAI_API_KEY)
    AZURE_OPENAI_ENDPOINT=https://...
    AZURE_OPENAI_API_KEY=...
Set EMBEDDING__OPENAI_API_KEY etc. only if embeddings need different keys.

───────────────────────────────────────────────────────────────────────────────
ADDING A NEW PROVIDER
───────────────────────────────────────────────────────────────────────────────
1. Add your provider name to the Literal in EmbeddingSettings (settings.py)
2. Subclass EmbeddingService and implement _embed_batch_raw()
3. Add a branch for it in build_embedder() below
4. Wire it in containers.py

The base class handles batching, logging, and error handling — you only
need to implement the raw API call.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from genai_template.settings import EmbeddingSettings

logger = get_logger(__name__)

# Type alias — a single embedding is a list of floats
Embedding = list[float]


# ─── Abstract base ───────────────────────────────────────────────────────────
class EmbeddingService(ABC):
    """Base class for all embedding providers.

    Subclasses only need to implement _embed_batch_raw().
    The public API (embed_text / embed_batch) handles batching and logging.
    """

    def __init__(self, dimensions: int, batch_size: int = 100) -> None:
        self.dimensions = dimensions
        self.batch_size = batch_size

    async def embed_text(self, text: str) -> Embedding:
        """Embed a single string.

        Args:
            text: Any text string — a document chunk or a search query.

        Returns:
            A list of floats of length self.dimensions.
        """
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[Embedding]:
        """Embed multiple strings, automatically batching API calls.

        This is more efficient than calling embed_text() in a loop because
        embedding APIs accept multiple inputs per request, reducing latency
        and cost.

        Args:
            texts: List of strings to embed.  May be any length — batching
                is handled automatically based on self.batch_size.

        Returns:
            List of embeddings in the same order as the input list.
        """
        if not texts:
            return []

        all_embeddings: list[Embedding] = []

        # Split into batches of batch_size
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            logger.debug(
                "Embedding batch",
                batch_start=i,
                batch_size=len(batch),
                total=len(texts),
            )
            batch_results = await self._embed_batch_raw(batch)
            all_embeddings.extend(batch_results)

        return all_embeddings

    @abstractmethod
    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Implement this to call the underlying embedding API.

        Receives a batch of texts guaranteed to be <= self.batch_size in length.
        Must return exactly len(texts) embeddings in the same order.
        """
        ...


# ─── Fake provider (dev / testing) ───────────────────────────────────────────
class FakeEmbeddingService(EmbeddingService):
    """Returns zero vectors — no API calls, no external dependencies.

    Use this with the InMemoryVectorStore during local development.
    The in-memory store uses keyword search and ignores the embeddings,
    so fake embeddings don't affect search quality there.

    Do NOT use with real vector stores (Azure Search, Qdrant) — they rely
    on embeddings for similarity search, and zero vectors make every document
    look equally similar to every query.
    """

    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Return zero vectors of the configured dimension."""
        zero_vector = [0.0] * self.dimensions
        return [zero_vector for _ in texts]


# ─── OpenAI provider ─────────────────────────────────────────────────────────
class OpenAIEmbeddingService(EmbeddingService):
    """Calls the OpenAI Embeddings API (text-embedding-3-small by default).

    Supports any OpenAI embedding model.  The model is set with:
        EMBEDDING__PROVIDER=openai
        EMBEDDING__MODEL=text-embedding-3-small   # or text-embedding-3-large
        EMBEDDING__DIMENSIONS=1536

    Credentials are loaded from the LLM settings (same API key):
        LLM__OPENAI_API_KEY=sk-...
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = 100,
    ) -> None:
        super().__init__(dimensions=dimensions, batch_size=batch_size)
        self._api_key = api_key
        self._model = model

    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Call OpenAI embeddings API for a batch of texts."""
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAIEmbeddingService. "
                "It is included in pydantic-ai's dependencies — check your installation."
            ) from exc

        client = AsyncOpenAI(api_key=self._api_key)

        response = await client.embeddings.create(
            model=self._model,
            input=texts,
            dimensions=self.dimensions,
        )

        # OpenAI returns embeddings in the same order as inputs
        return [item.embedding for item in response.data]


# ─── Azure OpenAI provider ───────────────────────────────────────────────────
class AzureOpenAIEmbeddingService(EmbeddingService):
    """Calls an Azure OpenAI embedding deployment.

    Credentials from env vars:
        LLM__AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
        LLM__AZURE_OPENAI_API_KEY=...

    Deployment name set with:
        EMBEDDING__PROVIDER=azure_openai
        EMBEDDING__AZURE_DEPLOYMENT=text-embedding-3-small
        EMBEDDING__DIMENSIONS=1536
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str,
        api_version: str,
        dimensions: int,
        batch_size: int = 100,
    ) -> None:
        super().__init__(dimensions=dimensions, batch_size=batch_size)
        self._endpoint = endpoint
        self._api_key = api_key
        self._deployment = deployment
        self._api_version = api_version

    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Call Azure OpenAI embeddings API for a batch of texts."""
        try:
            from openai import AsyncAzureOpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for AzureOpenAIEmbeddingService."
            ) from exc

        client = AsyncAzureOpenAI(
            azure_endpoint=self._endpoint,
            api_key=self._api_key,
            api_version=self._api_version,
        )

        response = await client.embeddings.create(
            model=self._deployment,
            input=texts,
            dimensions=self.dimensions,
        )

        return [item.embedding for item in response.data]


# ─── Factory ─────────────────────────────────────────────────────────────────
def build_embedder(settings: EmbeddingSettings) -> EmbeddingService:
    """Build the appropriate EmbeddingService from configuration.

    This is the single wiring point — called once at startup by the DI
    container.  Swap providers by changing the EMBEDDING__PROVIDER setting.

    Args:
        settings: EmbeddingSettings from the root Settings object.

    Returns:
        A configured EmbeddingService ready to use.

    Raises:
        ValueError: If provider is unrecognised.
    """
    provider = settings.provider

    if provider == "fake":
        logger.info(
            "Embedding service: fake (zero vectors — dev/test mode only)",
            dimensions=settings.dimensions,
        )
        return FakeEmbeddingService(
            dimensions=settings.dimensions,
            batch_size=settings.batch_size,
        )

    elif provider == "openai":
        if not settings.openai_api_key:
            logger.warning(
                "OpenAI embedding: LLM__OPENAI_API_KEY is not set. Embeddings will fail at runtime."
            )
        logger.info("Embedding service: OpenAI", model=settings.model)
        return OpenAIEmbeddingService(
            api_key=settings.openai_api_key,
            model=settings.model,
            dimensions=settings.dimensions,
            batch_size=settings.batch_size,
        )

    elif provider == "azure_openai":
        logger.info("Embedding service: Azure OpenAI", deployment=settings.azure_deployment)
        return AzureOpenAIEmbeddingService(
            endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            deployment=settings.azure_deployment,
            api_version=settings.azure_openai_api_version,
            dimensions=settings.dimensions,
            batch_size=settings.batch_size,
        )

    else:
        raise ValueError(
            f"Unknown embedding provider: {provider!r}. Use 'fake', 'openai', or 'azure_openai'."
        )
