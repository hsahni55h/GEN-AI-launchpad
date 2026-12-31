"""Integration tests for chat turns: memory, streaming and saving.

Each test swaps the app's LLM for a pydantic-ai FunctionModel, so we can see
exactly which messages the model received and decide what it answers (or
make it fail).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from httpx import AsyncClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

CHAT = "/api/v1/chat"


def _container(client: AsyncClient) -> Any:
    return client._transport.app.state.container  # type: ignore[attr-defined]


def _user_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for m in messages
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, UserPromptPart)
    ]


def _sse_events(body: str) -> list[tuple[str, str]]:
    """Parse an SSE body into (event name, data) pairs."""
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].removeprefix(" "))
        if data:
            events.append((name, "\n".join(data)))
    return events


class FakeQAModel:
    """Answers like the QA agent would, and remembers what it was sent."""

    def __init__(self, answers: list[str], fail: bool = False) -> None:
        self.answers = answers
        self.fail = fail
        self.calls: list[list[ModelMessage]] = []

    def _next(self, messages: list[ModelMessage]) -> str:
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("LLM is down")
        return self.answers[len(self.calls) - 1]

    def run(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answer = self._next(messages)
        tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool, {"answer": answer, "confidence": 0.9})])

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[dict[int, DeltaToolCall]]:
        answer = self._next(messages)
        tool = info.output_tools[0].name
        yield {0: DeltaToolCall(name=tool, json_args='{"answer": "')}
        for word in answer.split(" "):
            yield {0: DeltaToolCall(json_args=word + " ")}
        if self.answers[-1] == "BREAK":
            raise RuntimeError("connection lost mid-stream")
        yield {0: DeltaToolCall(json_args='", "confidence": 0.9}')}

    def model(self) -> FunctionModel:
        return FunctionModel(self.run, stream_function=self.stream)


@pytest.fixture
def qa_model(async_client: AsyncClient) -> Iterator[FakeQAModel]:
    fake = FakeQAModel(answers=["Paris is the capital of France.", "About 2 million people."])
    with _container(async_client).qa_agent().override(model=fake.model()):
        yield fake


async def _messages(client: AsyncClient, conversation_id: str) -> list[tuple[str, str]]:
    response = await client.get(f"/api/v1/sessions/{conversation_id}/messages")
    assert response.status_code == 200
    return [(m["role"], m["content"]) for m in response.json()]


async def _sessions(client: AsyncClient) -> list[dict[str, Any]]:
    response = await client.get("/api/v1/sessions")
    assert response.status_code == 200
    return response.json()  # type: ignore[no-any-return]


# ─── /chat ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_second_turn_sends_the_first_turn_to_the_model(
    async_client: AsyncClient, qa_model: FakeQAModel
) -> None:
    first = await async_client.post(CHAT, json={"message": "What is the capital of France?"})
    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]

    second = await async_client.post(
        CHAT, json={"message": "How many people live there?", "conversation_id": conversation_id}
    )
    assert second.status_code == 200
    assert second.json()["answer"]["answer"] == "About 2 million people."

    sent = qa_model.calls[1]
    assert _user_prompts(sent) == ["What is the capital of France?", "How many people live there?"]
    # The model also got its own first answer back, as the tool call it made.
    first_answer = [
        p.args_as_dict()["answer"]
        for m in sent
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    ]
    assert first_answer == ["Paris is the capital of France."]
    # Instructions are sent on every turn, not only the first.
    assert sent[-1].instructions  # type: ignore[union-attr]

    assert await _messages(async_client, conversation_id) == [
        ("user", "What is the capital of France?"),
        ("assistant", "Paris is the capital of France."),
        ("user", "How many people live there?"),
        ("assistant", "About 2 million people."),
    ]


@pytest.mark.asyncio
async def test_failed_agent_saves_nothing(async_client: AsyncClient) -> None:
    fake = FakeQAModel(answers=["First answer."])
    with _container(async_client).qa_agent().override(model=fake.model()):
        first = await async_client.post(CHAT, json={"message": "Hello"})
        conversation_id = first.json()["conversation_id"]

        fake.fail = True
        with pytest.raises(RuntimeError, match="LLM is down"):
            await async_client.post(CHAT, json={"message": "Brand new chat"})
        with pytest.raises(RuntimeError, match="LLM is down"):
            await async_client.post(
                CHAT, json={"message": "Second turn", "conversation_id": conversation_id}
            )

    # No empty conversation, and no question without an answer.
    assert [s["id"] for s in await _sessions(async_client)] == [conversation_id]
    assert await _messages(async_client, conversation_id) == [
        ("user", "Hello"),
        ("assistant", "First answer."),
    ]


# ─── /chat/stream ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_sends_text_pieces_and_saves_the_reply(
    async_client: AsyncClient, qa_model: FakeQAModel
) -> None:
    response = await async_client.post(f"{CHAT}/stream", json={"message": "Capital of France?"})
    assert response.status_code == 200
    events = _sse_events(response.text)

    deltas = [data for name, data in events if name == "message"]
    assert len(deltas) > 1
    assert all(deltas)
    assert "".join(deltas).strip() == "Paris is the capital of France."

    name, data = events[-1]
    assert name == "done"
    done = json.loads(data)
    assert done["answer"].strip() == "Paris is the capital of France."

    messages = await _messages(async_client, done["conversation_id"])
    assert [(role, text.strip()) for role, text in messages] == [
        ("user", "Capital of France?"),
        ("assistant", "Paris is the capital of France."),
    ]

    # The streamed turn is remembered on the next turn too.
    await async_client.post(
        CHAT, json={"message": "And its size?", "conversation_id": done["conversation_id"]}
    )
    assert _user_prompts(qa_model.calls[1]) == ["Capital of France?", "And its size?"]


@pytest.mark.asyncio
async def test_stream_failure_sends_error_event_and_saves_nothing(
    async_client: AsyncClient,
) -> None:
    fake = FakeQAModel(answers=["Half an answer", "BREAK"])
    with _container(async_client).qa_agent().override(model=fake.model()):
        response = await async_client.post(f"{CHAT}/stream", json={"message": "Tell me"})

    assert response.status_code == 200
    events = _sse_events(response.text)
    name, data = events[-1]
    assert name == "error"
    assert json.loads(data) == {
        "error_code": "INTERNAL_ERROR",
        "detail": "The answer could not be generated.",
    }
    assert "connection lost" not in response.text
    assert not any(name == "done" for name, _ in events)
    assert await _sessions(async_client) == []


# ─── /chat/orchestrate ───────────────────────────────────────────────────────


class FakeRouterModel:
    """Always routes to "qa", and remembers what it was sent."""

    def __init__(self) -> None:
        self.calls: list[list[ModelMessage]] = []

    def run(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(messages)
        decision = {"intent": "q", "delegate_to": "qa", "confidence": 1.0, "reasoning": "r"}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])


@pytest.mark.asyncio
async def test_orchestrate_titles_the_conversation_and_gives_the_router_history(
    async_client: AsyncClient, qa_model: FakeQAModel
) -> None:
    router = FakeRouterModel()
    with _container(async_client).router_agent().override(model=FunctionModel(router.run)):
        first = await async_client.post(
            f"{CHAT}/orchestrate", json={"message": "What is the capital of France?"}
        )
        conversation_id = first.json()["conversation_id"]
        second = await async_client.post(
            f"{CHAT}/orchestrate",
            json={"message": "Tell me more", "conversation_id": conversation_id},
        )
    assert second.status_code == 200

    sessions = await _sessions(async_client)
    assert [(s["id"], s["title"]) for s in sessions] == [
        (conversation_id, "What is the capital of France?")
    ]

    # The router saw the first turn as plain text (it has no tools to replay).
    router_saw = router.calls[1]
    assert _user_prompts(router_saw) == ["What is the capital of France?", "Tell me more"]
    replies = [p for m in router_saw if isinstance(m, ModelResponse) for p in m.parts]
    assert replies == [TextPart(content="Paris is the capital of France.")]

    # The specialist got the first turn as text too (it may not be the agent
    # that answered it).
    assert not any(isinstance(p, ToolCallPart) for m in qa_model.calls[1] for p in m.parts)
    assert _user_prompts(qa_model.calls[1]) == ["What is the capital of France?", "Tell me more"]
    assert await _messages(async_client, conversation_id) == [
        ("user", "What is the capital of France?"),
        ("assistant", "Paris is the capital of France."),
        ("user", "Tell me more"),
        ("assistant", "About 2 million people."),
    ]
