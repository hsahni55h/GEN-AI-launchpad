"""Builds the LLM ("model") that every agent talks to, from the LLM__ settings.

This is the one place that decides which AI service the app uses. You pick it
with one setting, LLM__MODEL, written as "<provider>:<model name>". This is the
same model string pydantic-ai uses everywhere, so any provider pydantic-ai
supports works here too. Some examples:

    openai:gpt-4o                       OpenAI
    azure:gpt-4o                        Azure OpenAI (the part after ":" is your
                                        deployment name; also set LLM__AZURE_ENDPOINT)
    anthropic:claude-sonnet-4-5         Anthropic Claude
    google-gla:gemini-2.5-flash         Google Gemini API
    google-vertex:gemini-2.5-flash      Google Vertex AI
    bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0    AWS Bedrock
    groq:llama-3.3-70b-versatile        Groq
    test                                A fake model that runs offline and needs
                                        no key. It calls each tool once and fills
                                        the answer with placeholder values. Used
                                        by `make demo` and the automated tests.

WHERE THE KEY COMES FROM
Put the key in LLM__API_KEY. If that is empty, each provider reads its own
usual environment variable instead (OPENAI_API_KEY, ANTHROPIC_API_KEY,
GOOGLE_API_KEY, AWS_* for Bedrock, ...). Note: those usual variables must be
real environment variables; the app does not copy them out of the .env file.

LOCAL AND SELF-HOSTED MODELS
Any server that speaks the OpenAI API (Ollama, vLLM, LM Studio, ...) works:
use an "openai:" model string and set LLM__BASE_URL to the server's address,
e.g. LLM__MODEL=openai:llama3.2 and LLM__BASE_URL=http://localhost:11434/v1.

The default install only includes the OpenAI client, which also covers Azure
and OpenAI-compatible servers. Other providers need their extra, e.g.
`uv sync --extra anthropic` (see pyproject.toml).

To add a provider that needs more than a key (like Azure needs an endpoint),
add its settings to LLMSettings and one `if` branch to build_provider() below.

RELIABILITY
The model is wrapped in a ReliableModel (llm/reliable_model.py), which adds
the LLM__TIMEOUT, retries (LLM__MAX_RETRIES), LLM__TEMPERATURE and
LLM__MAX_TOKENS, and turns provider failures into clear API errors.

MISSING KEYS
main.py builds the model once at startup, so a missing key or endpoint stops
the app straight away with a message naming the setting to fix, instead of
failing on the first chat. "test" and keyless OpenAI-compatible servers
(LLM__BASE_URL, e.g. Ollama) need no key and start fine.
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
    """The LLM__ / EMBEDDING__ settings can't be turned into a working model.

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
    """Build the pydantic-ai Provider (the client that holds the key and address).

    Shared by the chat model (build_model) and the embedding model
    (rag/embedder.py), so both read keys the same way. Nothing here changes
    os.environ: everything is passed straight to the provider.

    Args:
        provider_name: The part of the model string before ":", e.g. "openai".
        api_key: Key to use. Empty = let the provider read its usual
            environment variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...).
        base_url: Address of an OpenAI-compatible server. Only for "openai".
        azure_endpoint: Azure resource address. Only for "azure".
        azure_api_version: Azure API version. Only for "azure".
        settings_prefix: "LLM" or "EMBEDDING"; only used in error messages so
            they name the right setting.

    Returns:
        A ready Provider for the model to use.

    Raises:
        ModelConfigError: A setting is missing or wrong, or the provider's
            extra is not installed. The message says how to fix it.
    """
    try:
        if provider_name == "azure":
            # Azure OpenAI needs an endpoint and an API version as well as a key,
            # so it gets its own branch. Empty values fall back to Azure's usual
            # variables (AZURE_OPENAI_ENDPOINT, OPENAI_API_VERSION, AZURE_OPENAI_API_KEY).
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
    """Build the pydantic-ai Model that all agents use, from the LLM__ settings.

    Called once by the dependency container (containers.py, `llm_model`),
    at startup (see main.py). The model comes wrapped in a ReliableModel, see
    _make_reliable().

    Args:
        settings: The LLM section of the settings (LLM__MODEL, LLM__API_KEY, ...).

    Returns:
        A ready pydantic-ai Model.

    Raises:
        ModelConfigError: If LLM__MODEL is malformed, a key or endpoint is
            missing, or the provider's extra is not installed.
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
        # e.g. an unknown provider name.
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
