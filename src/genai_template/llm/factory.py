"""Builds the LLM ("model") that every agent talks to, from the LLM__ settings.

This is the one place that decides which AI service the app uses. Pick one
with LLM__PROVIDER:

    azure_openai  Azure OpenAI (needs AZURE_OPENAI_ENDPOINT, _API_KEY, _DEPLOYMENT)
    openai        OpenAI (needs OPENAI_API_KEY), or any OpenAI-compatible
                  server such as Ollama, vLLM or LM Studio: also set
                  OPENAI_BASE_URL, e.g. http://localhost:11434/v1 for Ollama
    anthropic     Anthropic Claude (needs ANTHROPIC_API_KEY)
    test          A fake model that runs offline and needs no key. It does not
                  understand anything: it calls each tool once and then fills
                  in the answer with placeholder values of the right shape.
                  Use it to try the app (`make demo`) and in automated tests.

To add another provider: add its name to LLMSettings.provider in settings.py,
then add one more `if` branch below that returns a pydantic-ai Model.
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
    Swap providers by changing the LLM__PROVIDER setting.

    Args:
        settings: LLM configuration, including the selected provider and its
            credentials/model name.

    Returns:
        A configured Pydantic AI Model instance for the selected provider.

    Raises:
        ValueError: If `settings.provider` is not one of azure_openai, openai,
            anthropic or test.
    """
    provider = settings.provider

    if provider == "test":
        from pydantic_ai.models.test import TestModel

        # TestModel is pydantic-ai's built-in fake. It never uses the network,
        # and seed=0 makes it give the same answer every time.
        logger.info("LLM configured", provider="test", note="offline fake model, no real AI")
        return TestModel(seed=0)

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

        # base_url=None means the real OpenAI API. Any other address points the
        # same code at an OpenAI-compatible server (Ollama, vLLM, LM Studio, ...).
        # An empty key becomes None, so local servers that need no key still work.
        base_url = settings.openai_base_url or None
        model = OpenAIModel(
            settings.model_name,
            provider=OpenAIProvider(api_key=settings.openai_api_key or None, base_url=base_url),
        )
        logger.info(
            "LLM configured",
            provider="openai",
            model=settings.model_name,
            base_url=base_url or "https://api.openai.com/v1",
        )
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
            f"Unknown LLM provider: {provider}. Use azure_openai, openai, anthropic or test."
        )
