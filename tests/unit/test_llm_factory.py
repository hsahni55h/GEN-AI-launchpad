"""Tests for llm/factory.py: LLM__MODEL picks the right model and provider.

Nothing here uses the network: building a model only creates a client object.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.embeddings import Embedder, TestEmbeddingModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.azure import AzureProvider

from genai_template.llm.factory import ModelConfigError, build_model
from genai_template.llm.reliable_model import ReliableModel
from genai_template.rag.embedder import (
    FakeEmbeddingService,
    PydanticAIEmbeddingService,
    build_embedder,
)
from genai_template.settings import EmbeddingSettings, LLMSettings


def build(settings: LLMSettings) -> Any:
    """Build the model and return the provider model inside its ReliableModel wrapper."""
    model = build_model(settings)
    assert isinstance(model, ReliableModel)
    return model.wrapped


def test_model_gets_timeout_retries_and_settings_from_llm_settings() -> None:
    settings = LLMSettings(
        model="openai:gpt-4o", api_key="k", timeout=7, max_retries=1, temperature=0.5, max_tokens=99
    )
    model = build_model(settings)
    assert isinstance(model, ReliableModel)
    assert (model.timeout, model.max_retries) == (7, 1)
    assert model.settings == {"temperature": 0.5, "max_tokens": 99, "timeout": 7}
    # The OpenAI client's own hidden retries are off; ReliableModel retries instead.
    assert model.wrapped.client.max_retries == 0  # type: ignore[attr-defined]


async def test_test_model_answers_offline() -> None:
    """The "test" model needs no key and answers without using the network."""
    model = build_model(LLMSettings(model="test"))
    assert isinstance(model, ReliableModel)
    assert isinstance(model.wrapped, TestModel)

    result = await Agent(model).run("Hello?")
    assert isinstance(result.output, str)
    assert result.output


async def test_test_model_gives_the_same_answer_every_time() -> None:
    first = await Agent(build_model(LLMSettings(model="test"))).run("Hi")
    second = await Agent(build_model(LLMSettings(model="test"))).run("Hi")
    assert first.output == second.output


@pytest.mark.parametrize(
    ("model_string", "model_class", "system", "model_name"),
    [
        ("openai:gpt-4o", OpenAIChatModel, "openai", "gpt-4o"),
        ("anthropic:claude-sonnet-4-5", AnthropicModel, "anthropic", "claude-sonnet-4-5"),
        ("google:gemini-2.5-flash", GoogleModel, "google", "gemini-2.5-flash"),
        ("groq:llama-3.3-70b-versatile", GroqModel, "groq", "llama-3.3-70b-versatile"),
        # Bedrock model ids contain ":" themselves; only the first one splits.
        ("bedrock:amazon.nova-pro-v1:0", BedrockConverseModel, "bedrock", "amazon.nova-pro-v1:0"),
    ],
)
def test_model_string_picks_the_right_provider(
    monkeypatch: pytest.MonkeyPatch,
    model_string: str,
    model_class: type,
    system: str,
    model_name: str,
) -> None:
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")  # Bedrock needs a region
    model = build(LLMSettings(model=model_string, api_key="key"))
    assert isinstance(model, model_class)
    assert model.system == system
    assert model.model_name == model_name


@pytest.mark.parametrize(
    ("model_string", "vertex"),
    [
        ("google-cloud:gemini-2.5-flash", True),
        ("google-vertex:gemini-2.5-flash", True),  # older name, still accepted
        ("google:gemini-2.5-flash", False),
    ],
)
def test_google_key_goes_to_vertex_only_for_google_cloud(model_string: str, vertex: bool) -> None:
    """A key sent with a Google Cloud (Vertex AI) model must not go to the Gemini API."""
    model = build(LLMSettings(model=model_string, api_key="key"))
    assert isinstance(model, GoogleModel)
    assert model.client._api_client.vertexai is vertex


def test_openai_uses_the_real_openai_api_and_the_given_key() -> None:
    model = build(LLMSettings(model="openai:gpt-4o", api_key="sk-test"))
    assert isinstance(model, OpenAIChatModel)
    assert model.base_url.startswith("https://api.openai.com")
    assert model.client.api_key == "sk-test"


def test_azure_uses_azure_provider_with_endpoint_and_api_version() -> None:
    """The part after "azure:" is the deployment; the API version is sent too."""
    model = build(
        LLMSettings(
            model="azure:my-gpt4o",
            api_key="azure-key",
            azure_endpoint="https://my-resource.openai.azure.com",
            azure_api_version="2024-10-21",
        )
    )
    assert isinstance(model, OpenAIChatModel)
    assert isinstance(model._provider, AzureProvider)
    assert model.model_name == "my-gpt4o"
    assert model.base_url.startswith("https://my-resource.openai.azure.com/openai")
    assert model.client._api_version == "2024-10-21"  # type: ignore[attr-defined]


def test_building_a_model_never_changes_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    before = dict(os.environ)
    build_model(
        LLMSettings(
            model="azure:my-gpt4o",
            api_key="azure-key",
            azure_endpoint="https://my-resource.openai.azure.com",
        )
    )
    assert dict(os.environ) == before


def test_base_url_points_openai_models_at_a_compatible_server() -> None:
    """e.g. Ollama: no key needed."""
    model = build(LLMSettings(model="openai:llama3.2", base_url="http://localhost:11434/v1"))
    assert isinstance(model, OpenAIChatModel)
    assert model.base_url.startswith("http://localhost:11434/v1")
    assert model.model_name == "llama3.2"


def test_base_url_with_a_non_openai_model_is_a_clear_error() -> None:
    with pytest.raises(ModelConfigError, match="LLM__BASE_URL only works with 'openai:'"):
        build_model(LLMSettings(model="anthropic:claude-x", api_key="k", base_url="http://x/v1"))


def test_missing_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ModelConfigError, match="LLM__API_KEY") as caught:
        build_model(LLMSettings(model="anthropic:claude-x"))
    assert "ANTHROPIC_API_KEY" in str(caught.value)


def test_missing_extra_says_which_extra_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pretend the Anthropic client library is not installed.
    monkeypatch.setitem(sys.modules, "pydantic_ai.providers.anthropic", None)
    with pytest.raises(ModelConfigError, match="uv sync --extra anthropic"):
        build_model(LLMSettings(model="anthropic:claude-x", api_key="k"))


@pytest.mark.parametrize("bad", ["gpt-4o", "openai:", ":gpt-4o"])
def test_malformed_model_string_is_a_clear_error(bad: str) -> None:
    with pytest.raises(ModelConfigError, match="<provider>:<model>"):
        build_model(LLMSettings(model=bad))


def test_unknown_provider_is_a_clear_error() -> None:
    with pytest.raises(ModelConfigError, match="Unknown provider"):
        build_model(LLMSettings(model="no-such-provider:x", api_key="k"))


# ─── Embeddings use the same provider code ───────────────────────────────────


def test_fake_embedder_needs_nothing() -> None:
    assert isinstance(build_embedder(EmbeddingSettings()), FakeEmbeddingService)


def test_real_embedder_is_built_from_a_model_string() -> None:
    service = build_embedder(
        EmbeddingSettings(model="openai:text-embedding-3-small", api_key="sk-test")
    )
    assert isinstance(service, PydanticAIEmbeddingService)


async def test_pydantic_ai_embedding_service_returns_one_vector_per_text() -> None:
    service = PydanticAIEmbeddingService(Embedder(TestEmbeddingModel()), dimensions=8, batch_size=2)
    vectors = await service.embed_batch(["a", "b", "c"])  # two batches
    assert len(vectors) == 3
    assert all(isinstance(v, list) and v for v in vectors)
