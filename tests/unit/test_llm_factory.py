"""Tests for llm/factory.py: the right model is built for each LLM__PROVIDER."""

from __future__ import annotations

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.models.test import TestModel

from genai_template.llm.factory import build_model
from genai_template.settings import LLMSettings


async def test_test_provider_answers_offline() -> None:
    """The test provider needs no key and answers without using the network."""
    model = build_model(LLMSettings(provider="test"))
    assert isinstance(model, TestModel)

    result = await Agent(model).run("Hello?")
    assert isinstance(result.output, str)
    assert result.output


async def test_test_provider_gives_the_same_answer_every_time() -> None:
    """Two separate runs give identical answers, so demos and tests are repeatable."""
    first = await Agent(build_model(LLMSettings(provider="test"))).run("Hi")
    second = await Agent(build_model(LLMSettings(provider="test"))).run("Hi")
    assert first.output == second.output


def test_openai_provider_uses_real_openai_by_default() -> None:
    """With no base URL set, the openai provider talks to api.openai.com."""
    model = build_model(LLMSettings(provider="openai", openai_api_key="sk-test"))
    assert isinstance(model, OpenAIModel)
    assert model.base_url.startswith("https://api.openai.com")


def test_openai_provider_can_point_at_a_compatible_server() -> None:
    """Setting openai_base_url points the openai provider at e.g. Ollama."""
    settings = LLMSettings(
        provider="openai",
        model_name="llama3.2",
        openai_api_key="ollama",
        openai_base_url="http://localhost:11434/v1",
    )
    model = build_model(settings)
    assert isinstance(model, OpenAIModel)
    assert model.base_url.rstrip("/") == "http://localhost:11434/v1"
    assert model.model_name == "llama3.2"


def test_compatible_server_works_without_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local servers like Ollama need no key, so an empty key must not crash."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = LLMSettings(provider="openai", openai_base_url="http://localhost:11434/v1")
    assert isinstance(build_model(settings), OpenAIModel)


def test_openai_base_url_short_name_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENAI_BASE_URL (the name most tools use) fills in llm.openai_base_url."""
    from genai_template.settings import Settings

    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert Settings().llm.openai_base_url == "http://localhost:11434/v1"


def test_anthropic_provider() -> None:
    """The anthropic provider builds an Anthropic model."""
    model = build_model(LLMSettings(provider="anthropic", anthropic_api_key="key"))
    assert isinstance(model, AnthropicModel)
