"""Embedding service: turns text into vectors (lists of numbers) for search.

Every chunk you ingest and every query you search with passes through an
embedding model to become a list of floats that the vector store can compare.

CHOOSING A MODEL
Set EMBEDDING__MODEL:
    fake                              Zero vectors. No API calls, no key. Fine
                                      with the in_memory store (it searches by
                                      keyword). Do NOT use with a real vector
                                      store such as Azure AI Search or Qdrant.
    openai:text-embedding-3-small     OpenAI.
    azure:<embedding deployment>      Azure OpenAI.
    google-gla:gemini-embedding-001   Google (needs `uv sync --extra google`).
    bedrock:amazon.titan-embed-text-v2:0   AWS Bedrock (needs the bedrock extra).
Any embedding model string pydantic-ai understands works. Keys and addresses
are read the same way as for the chat model (see llm/factory.py), and are
shared with LLM__ when both use the same provider.

Other settings:
    EMBEDDING__DIMENSIONS=1536      length of each vector; must match the model
    EMBEDDING__BATCH_SIZE=100       texts sent per API call

ADDING YOUR OWN EMBEDDING CODE
If pydantic-ai does not support your model, subclass EmbeddingService, write
_embed_batch_raw(), and return it from build_embedder() below. The base class
already does batching and logging.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic_ai.embeddings import Embedder, infer_embedding_model
from pydantic_ai.exceptions import UserError

from genai_template.llm.factory import ModelConfigError, build_provider
from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.providers import Provider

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


# ─── Real models, through pydantic-ai ───────────────────────────────────────
class PydanticAIEmbeddingService(EmbeddingService):
    """Calls a real embedding model through pydantic-ai's Embedder.

    pydantic-ai already speaks to OpenAI, Azure OpenAI, Google, Bedrock,
    Cohere and more, so one small class covers them all.
    """

    def __init__(self, embedder: Embedder, dimensions: int, batch_size: int = 100) -> None:
        """Wrap a ready pydantic-ai Embedder (see build_embedder)."""
        super().__init__(dimensions=dimensions, batch_size=batch_size)
        self._embedder = embedder

    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Send one batch of texts to the model and return their vectors."""
        result = await self._embedder.embed_documents(
            texts, settings={"dimensions": self.dimensions}
        )
        return [list(vector) for vector in result.embeddings]


# ─── Factory ─────────────────────────────────────────────────────────────────
def build_embedder(settings: EmbeddingSettings) -> EmbeddingService:
    """Build the embedding service from the EMBEDDING__ settings.

    Called once at startup by the dependency container (containers.py).

    Args:
        settings: The embedding section of the settings.

    Returns:
        A ready EmbeddingService.

    Raises:
        ModelConfigError: If EMBEDDING__MODEL is malformed, a key or endpoint
            is missing, or the provider's extra is not installed.
    """
    model_string = settings.model.strip()

    if model_string == "fake":
        logger.info(
            "Embedding service: fake (zero vectors, dev/test only)",
            dimensions=settings.dimensions,
        )
        return FakeEmbeddingService(dimensions=settings.dimensions, batch_size=settings.batch_size)

    provider_name, sep, model_name = model_string.partition(":")
    if not sep or not provider_name or not model_name:
        raise ModelConfigError(
            f"EMBEDDING__MODEL must look like '<provider>:<model>', e.g. "
            f"'openai:text-embedding-3-small', or be 'fake'. Got: {settings.model!r}"
        )

    def provider_factory(name: str) -> Provider[Any]:
        return build_provider(
            name,
            api_key=settings.api_key,
            base_url=settings.base_url,
            azure_endpoint=settings.azure_endpoint,
            azure_api_version=settings.azure_api_version,
            settings_prefix="EMBEDDING",
        )

    try:
        model = infer_embedding_model(model_string, provider_factory=provider_factory)
    except ModelConfigError:
        raise
    except UserError as exc:
        raise ModelConfigError(f"EMBEDDING__MODEL={settings.model!r} is not valid: {exc}") from exc

    logger.info("Embedding service", provider=provider_name, model=model_name)
    return PydanticAIEmbeddingService(
        Embedder(model), dimensions=settings.dimensions, batch_size=settings.batch_size
    )
