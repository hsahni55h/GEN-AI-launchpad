"""Tests for the MCP server.

Covers:
- the server builds and lists its tools and resources (bug 6);
- the server is built from the app's container, so its tools use the app's
  configured QA agent, prompt store and vector store (bug 36);
- search_knowledge_base uses the app's configured vector store;
- conversation:// only returns conversations owned by the server's user;
- tool and resource errors never send internal details to the client;
- the HTTP transport (which has no login yet) refuses to start outside dev/test.
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from dependency_injector import providers

from genai_template.containers import ApplicationContainer
from genai_template.mcp import server as mcp_server
from genai_template.settings import Settings

ALICE_CONVERSATION = uuid.uuid4()


@dataclass
class FakeMessage:
    role: str
    content: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class FakeConversation:
    id: uuid.UUID
    user_id: str


class FakeConversationRepo:
    """Holds one conversation that belongs to "alice"."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._conversations = {ALICE_CONVERSATION: FakeConversation(ALICE_CONVERSATION, "alice")}
        self._messages = {ALICE_CONVERSATION: [FakeMessage("user", "alice's secret plan")]}

    async def get_conversation(self, conversation_id: uuid.UUID) -> FakeConversation | None:
        return self._conversations.get(conversation_id)

    async def get_messages(self, conversation_id: uuid.UUID) -> list[FakeMessage]:
        return self._messages.get(conversation_id, [])


# ─── Ownership ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_owner_can_read_their_conversation() -> None:
    text = await mcp_server.read_owned_conversation(
        FakeConversationRepo(),  # type: ignore[arg-type]
        str(ALICE_CONVERSATION),
        user_id="alice",
    )
    assert "alice's secret plan" in text


@pytest.mark.asyncio
async def test_other_user_cannot_read_the_conversation() -> None:
    repo = FakeConversationRepo()
    as_bob = await mcp_server.read_owned_conversation(
        repo,  # type: ignore[arg-type]
        str(ALICE_CONVERSATION),
        user_id="bob",
    )
    missing_id = str(uuid.uuid4())
    missing = await mcp_server.read_owned_conversation(
        repo,  # type: ignore[arg-type]
        missing_id,
        user_id="bob",
    )

    assert "alice's secret plan" not in as_bob
    # "Someone else's" must look exactly like "doesn't exist".
    assert as_bob == missing.replace(missing_id, str(ALICE_CONVERSATION))


# ─── Through the real MCP server ─────────────────────────────────────────────


def _container(server_user_id: str = "alice") -> ApplicationContainer:
    """The app's real container, with the offline test model and a fake conversation store."""
    settings = Settings(ENV="test", llm={"model": "test"}, mcp={"server_user_id": server_user_id})
    container = ApplicationContainer()
    container.settings.override(providers.Object(settings))
    container.conversation_repo.override(providers.Object(FakeConversationRepo()))
    return container


def _build_server(monkeypatch: pytest.MonkeyPatch, server_user_id: str) -> Any:
    """Build the real FastMCP server with fake storage and the given server user."""
    return mcp_server._create_mcp_server(container=_container(server_user_id))


async def _read_resource_text(server: Any, uri: str) -> str:
    contents = list(await server.read_resource(uri))
    return "".join(str(c.content) for c in contents)


@pytest.mark.asyncio
async def test_resource_enforces_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    uri = f"conversation://{ALICE_CONVERSATION}"

    as_alice = await _read_resource_text(_build_server(monkeypatch, "alice"), uri)
    as_bob = await _read_resource_text(_build_server(monkeypatch, "bob"), uri)

    assert "alice's secret plan" in as_alice
    assert "alice's secret plan" not in as_bob
    assert "not found" in as_bob


@pytest.mark.asyncio
async def test_resource_error_is_generic(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _build_server(monkeypatch, "alice")

    async def broken_get(*_: Any) -> Any:
        raise RuntimeError("could not connect to db.internal:5432 as admin")

    monkeypatch.setattr(FakeConversationRepo, "get_conversation", broken_get)
    text = await _read_resource_text(server, f"conversation://{ALICE_CONVERSATION}")

    assert text == mcp_server.GENERIC_ERROR_MESSAGE
    assert "db.internal" not in text


@pytest.mark.asyncio
async def test_tool_error_is_generic(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _build_server(monkeypatch, "alice")

    async def broken_search(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("search.internal api-key=abc123 refused")

    monkeypatch.setattr(
        "genai_template.vectorstore.in_memory.InMemoryVectorStore.search", broken_search
    )
    result = await server.call_tool("search_knowledge_base", {"query": "hello"})
    text = str(result)

    assert mcp_server.GENERIC_ERROR_MESSAGE in text
    assert "abc123" not in text
    assert "search.internal" not in text


# ─── Building the server (bug 6) ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_server_builds_and_lists_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _build_server(monkeypatch, "alice")

    tool_names = {tool.name for tool in await server.list_tools()}
    templates = {t.uriTemplate for t in await server.list_resource_templates()}

    assert tool_names == {"chat", "search_knowledge_base"}
    assert "conversation://{conversation_id}" in templates


def test_http_host_and_port_are_set_on_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(ENV="test")
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)

    server = mcp_server._create_mcp_server(host="127.0.0.1", port=9123)

    assert server.settings.host == "127.0.0.1"
    assert server.settings.port == 9123


@pytest.mark.asyncio
async def test_search_uses_the_configured_vector_store(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_search(self: Any, query: str, top_k: int = 5, **kwargs: Any) -> list[Any]:
        seen.append(query)
        return []

    monkeypatch.setattr(
        "genai_template.vectorstore.in_memory.InMemoryVectorStore.search", fake_search
    )
    server = _build_server(monkeypatch, "alice")

    result = await server.call_tool("search_knowledge_base", {"query": "refund policy"})

    assert seen == ["refund policy"]
    assert "No relevant documents" in str(result)


@pytest.mark.asyncio
async def test_search_top_k_is_held_to_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client asking for 10000 results gets at most VECTOR_STORE__SEARCH_TOP_K (bug 51)."""
    seen: list[int] = []

    async def fake_search(self: Any, query: str, top_k: int = 5, **kwargs: Any) -> list[Any]:
        seen.append(top_k)
        return []

    monkeypatch.setattr(
        "genai_template.vectorstore.in_memory.InMemoryVectorStore.search", fake_search
    )
    server = _build_server(monkeypatch, "alice")

    await server.call_tool("search_knowledge_base", {"query": "refunds", "top_k": 10_000})

    assert seen == [20]


# ─── Built from the app's container (bug 36) ──────────────────────────────────


@pytest.mark.asyncio
async def test_chat_runs_the_apps_qa_agent() -> None:
    """The chat tool uses the container's QA agent, with the app's stores and the server user."""
    container = _container("mcp-alice")
    calls: list[tuple[str, Any]] = []

    class FakeOutput:
        confidence = 0.9

        def to_text(self) -> str:
            return "Refunds take 5 days."

    class FakeAgent:
        async def run(self, message: str, deps: Any) -> Any:
            calls.append((message, deps))
            return type("Result", (), {"output": FakeOutput()})()

    container.qa_agent.override(providers.Object(FakeAgent()))
    server = mcp_server._create_mcp_server(container=container)

    result = await server.call_tool("chat", {"message": "How long do refunds take?"})

    assert "Refunds take 5 days." in str(result)
    assert "[confidence: 90%]" in str(result)
    message, deps = calls[0]
    assert message == "How long do refunds take?"
    assert deps.user_id == "mcp-alice"
    assert deps.vector_store is container.vector_store()
    assert deps.prompt_store is container.prompt_store()


@pytest.mark.asyncio
async def test_chat_end_to_end_with_test_model_searches_the_in_memory_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real QA agent answers through chat and searches the in_memory store.

    Uses the offline test model, so no key or network is needed.
    """
    container = _container()
    store = container.vector_store()
    searched: list[str] = []
    original_search = type(store).search

    async def recording_search(self: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        searched.append(query)
        return await original_search(self, query, *args, **kwargs)

    monkeypatch.setattr(type(store), "search", recording_search)
    server = mcp_server._create_mcp_server(container=container)

    result = await server.call_tool("chat", {"message": "hello"})

    assert type(store).__name__ == "InMemoryVectorStore"
    assert searched, "the QA agent's search tool should use the app's vector store"
    assert "[confidence:" in str(result)
    assert mcp_server.GENERIC_ERROR_MESSAGE not in str(result)


# ─── HTTP transport ──────────────────────────────────────────────────────────


def test_http_transport_refused_outside_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(ENV="prod")
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["mcp-server", "--transport", "http"])

    with pytest.raises(SystemExit, match="no authentication"):
        mcp_server.main()
