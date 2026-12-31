"""Build the LLM that every agent talks to, from the LLM__ settings.

What it is:
    The one place that decides which AI service the app uses. You pick it with
    LLM__MODEL="<provider>:<model name>", the same model string pydantic-ai
    (the agent library we use) understands, so any provider it supports works.
    Examples: "openai:gpt-4o", "anthropic:claude-sonnet-4-5",
    "google-gla:gemini-2.5-flash", "groq:llama-3.3-70b-versatile",
    "azure:gpt-4o" (the part after ":" is your deployment name). "test" is a
    fake model that runs offline with no key (used by `make demo` and tests).

When to use it:
    You rarely call it yourself: containers.py builds the model once at
    startup, so a missing key stops the app at once with a clear message.
    rag/embedder.py reuses build_provider() for the embedding model.

How to use it:
    Set the settings, for example in .env:

        LLM__MODEL=openai:gpt-4o
        LLM__API_KEY=sk-...            # empty = use OPENAI_API_KEY etc.

    For a local OpenAI-compatible server (Ollama, vLLM, LM Studio):
    LLM__MODEL=openai:llama3.2 and LLM__BASE_URL=http://localhost:11434/v1.
    Providers other than OpenAI need their extra: `uv sync --extra anthropic`.

How to change it:
    The returned model is wrapped in ReliableModel (reliable_model.py) for
    timeouts, retries and clear errors. To add a provider that needs more
    than a key (like Azure needs an endpoint), add its settings to
    LLMSettings and one `if` branch to build_provider().
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class

from genai_template.llm.reliable_model import ReliableModel
from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.settings import ModelSettings

    from genai_template.settings import LLMSettings

logger = get_logger(__name__)

# Provider name (the part before ":") -> the pyproject extra that installs its
# client library. Used only to print a helpful message when it is missing.
EXTRA_FOR_PROVIDER: dict[str, str] = {
    "anthropic": "anthropic",
    "google-gla": "google",
    "google-vertex": "google",
    "bedrock": "bedrock",
    "groq": "groq",
}


class ModelConfigError(ValueError):
    """Raised when the LLM__ or EMBEDDING__ settings can't make a working model.

    The message always says which setting to change or what to install.
    """


def build_provider(
    provider_name: str,
    *,
    api_key: str = "",
    base_url: str = "",
    azure_endpoint: str = "",
    azure_api_version: str = "",
    settings_prefix: str = "LLM",
) -> Provider[Any]:
    """Build the provider: the client that holds the API key and the address.

    Used by build_model() and by rag/embedder.py, so the chat model and the
    embedding model read keys the same way. Nothing is written to os.environ;
    every value is passed straight to the provider.

    Args:
        provider_name: The part of the model string before ":", e.g. "openai".
        api_key: Key to use. Empty means the provider reads its usual
            environment variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, AWS_* for
            Bedrock, ...). Those must be real environment variables; the app
            does not copy them out of the .env file.
        base_url: Address of an OpenAI-compatible server. Only for "openai".
        azure_endpoint: Azure resource address. Only for "azure".
        azure_api_version: Azure API version. Only for "azure".
        settings_prefix: "LLM" or "EMBEDDING". Only used so error messages
            name the right setting.

    Raises:
        ModelConfigError: A setting is missing or wrong, or the provider's
            extra is not installed. The message says how to fix it.

    Example:
        provider = build_provider("anthropic", api_key="sk-ant-...")
    """
    try:
        if provider_name == "azure":
            # Azure OpenAI needs an endpoint and an API version as well as a key.
            # Empty values fall back to Azure's usual variables
            # (AZURE_OPENAI_ENDPOINT, OPENAI_API_VERSION, AZURE_OPENAI_API_KEY).
            from pydantic_ai.providers.azure import AzureProvider

            return AzureProvider(
                azure_endpoint=azure_endpoint or None,
                api_version=azure_api_version or None,
                api_key=api_key or None,
            )

        if base_url:
            if provider_name != "openai":
                raise ModelConfigError(
                    f"{settings_prefix}__BASE_URL only works with 'openai:' models (any "
                    f"OpenAI-compatible server), not '{provider_name}:'. "
                    f"Clear {settings_prefix}__BASE_URL or use 'openai:'."
                )
            from pydantic_ai.providers.openai import OpenAIProvider

            # Local servers such as Ollama need no key; the empty key is fine.
            return OpenAIProvider(base_url=base_url, api_key=api_key or None)

        if api_key:
            if provider_name in ("google-vertex", "vertexai"):
                # Vertex and the Gemini API share one provider class; without
                # vertexai=True the key would quietly go to the Gemini API.
                from pydantic_ai.providers.google import GoogleProvider

                return GoogleProvider(api_key=api_key, vertexai=True)
            # pydantic-ai types this as the base Provider class, which has no
            # api_key argument; every provider it returns here does accept one.
            return infer_provider_class(provider_name)(api_key=api_key)  # type: ignore[call-arg]
        return infer_provider(provider_name)

    except ImportError as exc:
        extra = EXTRA_FOR_PROVIDER.get(provider_name)
        how = f"uv sync --extra {extra}" if extra else f"uv add 'pydantic-ai-slim[{provider_name}]'"
        raise ModelConfigError(
            f"The '{provider_name}' provider is not installed. Install it with: {how}"
        ) from exc
    except ModelConfigError:
        raise
    except Exception as exc:
        # Usually a missing key or endpoint, or an unknown provider name. The
        # provider's own message names what it looked for; we add our settings.
        raise ModelConfigError(
            f"Could not set up the '{provider_name}' provider: {exc}. "
            f"Check {settings_prefix}__MODEL, and if a key is missing put it in "
            f"{settings_prefix}__API_KEY."
        ) from exc


def build_model(settings: LLMSettings) -> Model[Any]:
    """Build the model all agents use, wrapped in a ReliableModel.

    containers.py calls this once at startup (`llm_model`), so every agent
    shares one model.

    Args:
        settings: The LLM section of the settings (LLM__MODEL, LLM__API_KEY, ...).

    Raises:
        ModelConfigError: If LLM__MODEL is malformed, a key or endpoint is
            missing, or the provider's extra is not installed.

    Example:
        model = build_model(get_settings().llm)
        agent = Agent(model, instructions="Answer briefly.")
    """
    model_string = settings.model.strip()

    if model_string == "test":
        from pydantic_ai.models.test import TestModel

        # TestModel is pydantic-ai's built-in fake. It never uses the network,
        # and seed=0 makes it give the same answer every time.
        logger.info("LLM configured", model="test", note="offline fake model, no real AI")
        return _make_reliable(TestModel(seed=0), settings)

    provider_name, sep, model_name = model_string.partition(":")
    if not sep or not provider_name or not model_name:
        raise ModelConfigError(
            f"LLM__MODEL must look like '<provider>:<model>', e.g. 'openai:gpt-4o', "
            f"or be 'test'. Got: {settings.model!r}"
        )

    def provider_factory(name: str) -> Provider[Any]:
        provider = build_provider(
            name,
            api_key=settings.api_key,
            base_url=settings.base_url,
            azure_endpoint=settings.azure_endpoint,
            azure_api_version=settings.azure_api_version,
        )
        # The OpenAI, Azure, Anthropic and Groq client libraries quietly retry
        # on their own (2 times by default). Turn that off so ReliableModel is
        # the only place that retries, and LLM__MAX_RETRIES means what it says.
        client: Any = getattr(provider, "client", None)
        if hasattr(client, "max_retries"):
            client.max_retries = 0
        return provider

    try:
        model = infer_model(model_string, provider_factory=provider_factory)
    except ModelConfigError:
        raise
    except UserError as exc:
        # For example an unknown provider name.
        raise ModelConfigError(f"LLM__MODEL={settings.model!r} is not valid: {exc}") from exc

    logger.info(
        "LLM configured",
        provider=provider_name,
        model=model_name,
        base_url=settings.base_url or None,
    )
    return _make_reliable(model, settings)


def _make_reliable(model: Model[Any], settings: LLMSettings) -> ReliableModel:
    """Wrap the model with the timeout, retries and default settings from LLM__."""
    defaults: ModelSettings = {
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        # Also tell the provider's client, so a stream that stops halfway
        # times out too (ReliableModel only times the start of a stream).
        "timeout": settings.timeout,
    }
    return ReliableModel(
        model,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
        default_settings=defaults,
    )
