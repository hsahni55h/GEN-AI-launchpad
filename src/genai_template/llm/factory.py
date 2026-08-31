"""LLM model factory — builds the appropriate Pydantic AI model from configuration.

Supports Azure OpenAI (chapter default), OpenAI direct, and Anthropic.
The provider is selected via config; credentials come from environment variables.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from pydantic_ai.models import Model

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from genai_template.settings import LLMSettings

logger = get_logger(__name__)


def build_model(settings: LLMSettings) -> Model[Any]:
    """Construct a Pydantic AI Model instance based on the configured provider.

    This is the single point where we decide which LLM backend to use.
    Swap providers by changing `llm.provider` in config or the LLM_PROVIDER env var.

    Args:
        settings: LLM configuration, including the selected provider and its
            credentials/model name.

    Returns:
        A configured Pydantic AI Model instance for the selected provider.

    Raises:
        ValueError: If `settings.provider` is not one of azure_openai, openai,
            or anthropic.
    """
    provider = settings.provider

    if provider == "azure_openai":
        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider

        # Set Azure creds via env vars (Pydantic AI reads them from the provider)
        os.environ.setdefault("AZURE_OPENAI_API_KEY", settings.azure_openai_api_key)
        os.environ.setdefault("AZURE_OPENAI_ENDPOINT", settings.azure_openai_endpoint)

        model: Model[Any] = OpenAIModel(
            settings.azure_openai_deployment or settings.model_name,
            provider=OpenAIProvider(
                api_key=settings.azure_openai_api_key,
                base_url=f"{settings.azure_openai_endpoint.rstrip('/')}/openai/deployments/{settings.azure_openai_deployment}",
            ),
        )
        logger.info(
            "LLM configured",
            provider="azure_openai",
            deployment=settings.azure_openai_deployment,
        )
        return model

    elif provider == "openai":
        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider

        model = OpenAIModel(
            settings.model_name,
            provider=OpenAIProvider(api_key=settings.openai_api_key),
        )
        logger.info("LLM configured", provider="openai", model=settings.model_name)
        return model

    elif provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        model = AnthropicModel(
            settings.model_name,
            provider=AnthropicProvider(api_key=settings.anthropic_api_key),
        )
        logger.info("LLM configured", provider="anthropic", model=settings.model_name)
        return model

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider}. Use azure_openai, openai, or anthropic."
        )
