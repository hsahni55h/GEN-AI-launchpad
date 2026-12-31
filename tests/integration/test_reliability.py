"""Reliability tests: break things on purpose and check the API answers clearly.

The QA agent's model is swapped for a FunctionModel wrapped in ReliableModel
(the same wrapper the app uses), so we can make the "LLM" fail, hang or be
rate limited, and count how often it was called.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from typing import Any

import pytest
from dependency_injector import providers
from httpx import AsyncClient
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from redis.exceptions import ConnectionError as RedisConnectionError
from tests.conftest import FakeVectorStore
from tests.integration.test_chat_turns import CHAT, FakeQAModel, _container, _sse_events

from genai_template.llm.factory import ModelConfigError
from genai_template.llm.reliable_model import ReliableModel
from genai_template.main import create_app
from genai_template.settings import Settings


class FlakyModel:
    """A fake LLM: fails with the given errors first, then answers."""

    def __init__(self, failures: list[Exception], delay: float = 0.0) -> None:
        self.failures = failures
        self.delay = delay
        self.calls = 0

    async def _next(self) -> None:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.calls <= len(self.failures):
            raise self.failures[self.calls - 1]

    async def run(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await self._next()
        tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool, {"answer": "Hi.", "confidence": 0.9})])

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[dict[int, DeltaToolCall]]:
        await self._next()
        tool = info.output_tools[0].name
        yield {0: DeltaToolCall(name=tool, json_args='{"answer": "Hi.", "confidence": 0.9}')}


def _http_error(status: int) -> ModelHTTPError:
    return ModelHTTPError(status_code=status, model_name="fake", body={"secret": "internal"})


def use_model(
    client: AsyncClient, fake: FlakyModel, *, timeout: float = 5, max_retries: int = 2
) -> AbstractContextManager[None]:
    """Put `fake` (inside ReliableModel, like the app does) behind the QA agent.

    Use it as `with use_model(...):` inside the test itself; the override is
    stored in a context variable, so it can't be set up in a fixture.
    """
    model = ReliableModel(
        FunctionModel(fake.run, stream_function=fake.stream),
        timeout=timeout,
        max_retries=max_retries,
        retry_base_delay=0,
    )
    return _container(client).qa_agent().override(model=model)  # type: ignore[no-any-return]


# ─── Provider errors become clear status codes (bug 8) ───────────────────────


@pytest.mark.parametrize(
    ("error", "status", "error_code"),
    [
        (_http_error(500), 502, "LLM_PROVIDER_ERROR"),
        (_http_error(429), 429, "RATE_LIMIT_EXCEEDED"),
    ],
)
async def test_provider_failure_gets_the_right_status(
    async_client: AsyncClient, error: Exception, status: int, error_code: str
) -> None:
    fake = FlakyModel(failures=[error] * 10)
    with use_model(async_client, fake, max_retries=2):
        response = await async_client.post(CHAT, json={"message": "Hi"})

    assert response.status_code == status
    assert response.json()["error_code"] == error_code
    assert "internal" not in response.text  # the provider's own text is not sent on
    assert fake.calls == 3  # one try and two retries


async def test_slow_model_times_out_with_504(async_client: AsyncClient) -> None:
    fake = FlakyModel(failures=[], delay=1)
    with use_model(async_client, fake, timeout=0.05, max_retries=0):
        response = await async_client.post(CHAT, json={"message": "Hi"})

    assert response.status_code == 504
    assert response.json()["error_code"] == "LLM_TIMEOUT"


async def test_temporary_failures_are_retried_until_it_works(async_client: AsyncClient) -> None:
    fake = FlakyModel(failures=[_http_error(503), _http_error(429)])
    with use_model(async_client, fake, max_retries=2):
        response = await async_client.post(CHAT, json={"message": "Hi"})

    assert response.status_code == 200
    assert fake.calls == 3


async def test_client_errors_are_not_retried(async_client: AsyncClient) -> None:
    """A 4xx like a bad key will fail the same way every time, so it is tried only once."""
    fake = FlakyModel(failures=[_http_error(401)] * 10)
    with use_model(async_client, fake, max_retries=3):
        response = await async_client.post(CHAT, json={"message": "Hi"})

    assert response.status_code == 502
    assert fake.calls == 1


async def test_stream_provider_error_ends_with_an_error_event(async_client: AsyncClient) -> None:
    with use_model(async_client, FlakyModel(failures=[_http_error(500)] * 10), max_retries=0):
        response = await async_client.post(f"{CHAT}/stream", json={"message": "Hi"})

    assert response.status_code == 200
    name, data = _sse_events(response.text)[-1]
    assert name == "error"
    assert json.loads(data) == {
        "error_code": "LLM_PROVIDER_ERROR",
        "detail": "The AI service returned an error.",
    }


async def test_stream_is_not_retried_once_text_was_sent(async_client: AsyncClient) -> None:
    """Retrying after part of the answer went out would send the user that part twice."""
    calls = 0

    async def breaks_halfway(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[dict[int, DeltaToolCall]]:
        nonlocal calls
        calls += 1
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"answer": "Half ')}
        raise _http_error(503)

    model = ReliableModel(
        FunctionModel(stream_function=breaks_halfway), timeout=5, max_retries=3, retry_base_delay=0
    )
    with _container(async_client).qa_agent().override(model=model):
        response = await async_client.post(f"{CHAT}/stream", json={"message": "Hi"})

    name, data = _sse_events(response.text)[-1]
    assert (name, json.loads(data)["error_code"]) == ("error", "LLM_PROVIDER_ERROR")
    assert calls == 1


# ─── Fan-out and router errors (bug 45) ──────────────────────────────────────


async def test_fan_out_with_an_unknown_agent_is_a_422(async_client: AsyncClient) -> None:
    response = await async_client.post(
        f"{CHAT}/fan-out", json={"message": "Hi", "agent_names": ["nope"]}
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_FAILED"
    assert "nope" in body["message"]
    assert body["details"]["unknown"] == ["nope"]


async def test_router_picking_an_unknown_agent_is_a_502(async_client: AsyncClient) -> None:
    def route_to_billing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        decision = {"intent": "b", "delegate_to": "billing", "confidence": 1.0, "reasoning": "r"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

    router = _container(async_client).router_agent()
    with router.override(model=FunctionModel(route_to_billing)):
        response = await async_client.post(f"{CHAT}/orchestrate", json={"message": "Invoice?"})

    assert response.status_code == 502
    assert response.json()["error_code"] == "AGENT_ROUTING_ERROR"


async def test_unknown_fallback_agent_is_a_422(async_client: AsyncClient) -> None:
    response = await async_client.post(
        f"{CHAT}/orchestrate", json={"message": "Hi", "fallback_agent": "nope"}
    )

    assert response.status_code == 422


# ─── Vector store failures become a 502 (bug 8) ──────────────────────────────


class FailingVectorStore(FakeVectorStore):
    """A vector store whose reads fail."""

    async def list_sources(self) -> list[str]:
        raise ConnectionError("connection refused by 10.0.0.5")


async def test_vector_store_failure_is_a_502(async_client: AsyncClient) -> None:
    _container(async_client).vector_store.override(providers.Object(FailingVectorStore()))

    response = await async_client.get("/api/v1/ingest/sources")

    assert response.status_code == 502
    assert response.json()["error_code"] == "VECTOR_STORE_ERROR"
    assert "10.0.0.5" not in response.text


# ─── Redis down: chat still works (bug 44) ───────────────────────────────────


class BrokenRedis:
    """A Redis client whose every call fails, like a Redis server that is down."""

    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise RedisConnectionError("Redis is down")

        return fail


async def test_chat_works_when_redis_is_down(
    async_client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    container = _container(async_client)
    container.redis_client.override(providers.Object(BrokenRedis()))
    fake = FakeQAModel(answers=["First.", "Second."])

    with container.qa_agent().override(model=fake.model()):
        first = await async_client.post(CHAT, json={"message": "One"})
        conversation_id = first.json()["conversation_id"]
        second = await async_client.post(
            CHAT, json={"message": "Two", "conversation_id": conversation_id}
        )

    assert first.status_code == 200
    assert second.status_code == 200
    # The second turn still got the first turn as history, from the database.
    assert "One" in str(fake.calls[1])
    assert any(
        r.levelname == "WARNING" and "Redis cache read failed" in r.getMessage()
        for r in caplog.records
    )


class FlappingRedis:
    """A Redis client that can be switched off and on, like a Redis that restarts."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.down = False

    def __getattr__(self, name: str) -> Any:
        if not self.down:
            return getattr(self.real, name)

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise RedisConnectionError("Redis is down")

        return fail


async def test_redis_coming_back_mid_turn_does_not_hide_older_history(
    async_client: AsyncClient,
) -> None:
    """Redis is down when a turn loads its history and back up when it saves.

    The save must not start a new cached list holding only that turn: the
    next turn would read it as the whole conversation and lose the rest.
    """
    container = _container(async_client)
    redis = FlappingRedis(container.redis_client())
    container.redis_client.override(providers.Object(redis))
    fake = FakeQAModel(answers=["First.", "Second.", "Third."])

    def run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        redis.down = False  # Redis is back while the model is answering.
        return fake.run(messages, info)

    with container.qa_agent().override(model=FunctionModel(run)):
        first = await async_client.post(CHAT, json={"message": "One"})
        conversation_id = first.json()["conversation_id"]
        # The cached copy has expired and Redis is down when turn 2 starts.
        await redis.real.flushall()
        redis.down = True
        await async_client.post(CHAT, json={"message": "Two", "conversation_id": conversation_id})
        third = await async_client.post(
            CHAT, json={"message": "Three", "conversation_id": conversation_id}
        )

    assert third.status_code == 200
    assert "One" in str(fake.calls[2])


# ─── /ready really checks its dependencies (bug 17) ──────────────────────────


async def test_ready_is_200_when_everything_answers(async_client: AsyncClient) -> None:
    response = await async_client.get("/api/v1/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": "ok", "redis": "ok", "vector_store": "ok"},
    }


class DownVectorStore(FakeVectorStore):
    """A vector store that can't be reached."""

    async def ping(self) -> None:
        raise ConnectionError("store is down")


@pytest.mark.parametrize(
    ("dependency", "broken"),
    [("redis_client", BrokenRedis()), ("vector_store", DownVectorStore())],
)
async def test_ready_is_503_and_names_the_failed_dependency(
    async_client: AsyncClient, dependency: str, broken: Any
) -> None:
    getattr(_container(async_client), dependency).override(providers.Object(broken))

    response = await async_client.get("/api/v1/ready")

    assert response.status_code == 503
    checks = response.json()["checks"]
    failed = "redis" if dependency == "redis_client" else "vector_store"
    assert checks[failed] == "failed"
    assert [name for name, result in checks.items() if result == "failed"] == [failed]


async def test_health_stays_cheap_when_a_dependency_is_down(async_client: AsyncClient) -> None:
    _container(async_client).redis_client.override(providers.Object(BrokenRedis()))

    response = await async_client.get("/api/v1/health")

    assert response.status_code == 200


# ─── Missing LLM credentials stop the app at startup (bug 8) ─────────────────


def _settings(llm: dict[str, str]) -> Settings:
    return Settings.model_validate(
        {"ENV": "dev", "auth": {"mode": "dev"}, "phoenix": {"enabled": False}, "llm": llm}
    )


def test_missing_llm_key_stops_the_app_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ModelConfigError, match="LLM__API_KEY"):
        create_app(_settings({"model": "openai:gpt-4o"}))


@pytest.mark.parametrize(
    "llm",
    [
        {"model": "test"},
        {"model": "openai:llama3.2", "base_url": "http://localhost:11434/v1"},  # e.g. Ollama
    ],
)
def test_models_without_a_key_still_start(llm: dict[str, str]) -> None:
    create_app(_settings(llm))


async def test_orchestrate_works_with_the_fake_llm_and_no_fallback(
    async_client: AsyncClient,
) -> None:
    # With LLM__MODEL=test the router must still pick a registered agent.
    response = await async_client.post(f"{CHAT}/orchestrate", json={"message": "Hi"})

    assert response.status_code == 200
    assert response.json()["agent_name"] == "qa"
