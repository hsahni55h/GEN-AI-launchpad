"""Turn text into embeddings so documents can be searched by meaning.

What it is:
    An embedding is a list of numbers that captures the meaning of a text.
    Texts with similar meaning get similar numbers, which is how a vector store
    finds chunks related to a question. This file gives one EmbeddingService
    with two methods, embed_text() and embed_batch(), whatever model is behind it.

When to use it:
    When you add chunks to a vector store that searches by meaning, and when
    you search it. The default in_memory store matches words, not meaning, so
    the "fake" model is enough there.

How to use it:
    Pick the model with EMBEDDING__MODEL ("<provider>:<model>", as pydantic-ai
    understands it):
        fake                             zero vectors, no API calls (default)
        openai:text-embedding-3-small    OpenAI
        azure:<embedding deployment>     Azure OpenAI
    Other settings: EMBEDDING__DIMENSIONS (vector length, must match the model)
    and EMBEDDING__BATCH_SIZE (texts per API call). Keys are copied from LLM__
    when both use the same provider. containers.py builds the service:

        embedder = build_embedder(settings.embedding)
        vector = await embedder.embed_text("How do refunds work?")

How to change it:
    If pydantic-ai doesn't support your model, subclass EmbeddingService, write
    _embed_batch_raw(), and return your class from build_embedder(). Batching
    and logging are already done by the base class.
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

# One embedding: a list of numbers.
Embedding = list[float]


class EmbeddingService(ABC):
    """Base class for every embedding service.

    Subclasses only write _embed_batch_raw(); embed_text() and embed_batch()
    handle batching and logging.
    """

    def __init__(self, dimensions: int, batch_size: int = 100) -> None:
        """Keep the vector length and how many texts to send per API call."""
        self.dimensions = dimensions
        self.batch_size = batch_size

    async def embed_text(self, text: str) -> Embedding:
        """Return the embedding of one text (a chunk or a search question).

        Example:
            vector = await embedder.embed_text("How do refunds work?")
        """
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[Embedding]:
        """Return the embeddings of many texts, in the same order.

        Texts are sent batch_size at a time, which is faster and cheaper than
        calling embed_text() in a loop. Any number of texts is fine.

        Example:
            vectors = await embedder.embed_batch([c.text for c in chunks])
        """
        if not texts:
            return []

        all_embeddings: list[Embedding] = []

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
        """Call the embedding model for one batch (at most batch_size texts).

        Must return one embedding per text, in the same order.
        """
        ...


class FakeEmbeddingService(EmbeddingService):
    """Return vectors of zeros, with no API calls and no key needed.

    Fine with the in_memory store, which matches words and ignores embeddings.
    Don't use it with a store that searches by meaning (such as an Azure AI
    Search store): every text would look equally close to every question.
    """

    async def _embed_batch_raw(self, texts: list[str]) -> list[Embedding]:
        """Return zero vectors of the configured dimension."""
        zero_vector = [0.0] * self.dimensions
        return [zero_vector for _ in texts]


class PydanticAIEmbeddingService(EmbeddingService):
    """Call a real embedding model through pydantic-ai's Embedder.

    pydantic-ai supports many providers (OpenAI, Azure OpenAI, Google, Bedrock
    and more), so this one class covers them all.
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


def build_embedder(settings: EmbeddingSettings) -> EmbeddingService:
    """Build the embedding service from the EMBEDDING__ settings.

    containers.py calls this once at startup.

    Example:
        embedder = build_embedder(settings.embedding)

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
        """Build the provider pydantic-ai asks for, using the EMBEDDING__ keys."""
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
