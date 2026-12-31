"""Tests for listing conversations and for strict request bodies (bug 40).

- GET /api/v1/sessions lists only the caller's own conversations, with paging.
- Request bodies with an unknown field (for example a typo) get a 422.
- The chat endpoints only continue the caller's own conversations: someone
  else's conversation_id and an unknown one both get the same 404.
- The chat request's metadata is saved on the conversation and merged over
  turns (bug 23), and a new message moves its conversation to the top (bug 54).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from genai_template.main import create_app
from genai_template.settings import Settings

ALICE_KEY = "alice-test-key-0123456789"
BOB_KEY = "bob-test-key-9876543210"
ALICE = {"Authorization": f"Bearer {ALICE_KEY}"}
BOB = {"Authorization": f"Bearer {BOB_KEY}"}


@pytest.fixture
async def client(migrated_database_url: str) -> AsyncIterator[AsyncClient]:
    """The app with two API-key users (alice, bob), the fake LLM and a temp database."""
    settings = Settings.model_validate(
        {
            "ENV": "test",
            "auth": {"mode": "api_key", "api_keys": {"alice": ALICE_KEY, "bob": BOB_KEY}},
            "llm": {"model": "test"},
            "database": {"url": migrated_database_url},
            "redis": {"url": "memory://"},
            "phoenix": {"enabled": False},
        }
    )
    app = create_app(settings)
    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    await app.state.container.db_engine().dispose()


async def _start_conversation(client: AsyncClient, headers: dict[str, str]) -> str:
    """Send one chat message as a new conversation and return its id."""
    response = await client.post("/api/v1/chat", json={"message": "Hello"}, headers=headers)
    assert response.status_code == 200, response.text
    return str(response.json()["conversation_id"])


async def test_list_shows_only_my_conversations(client: AsyncClient) -> None:
    alice_ids = {await _start_conversation(client, ALICE) for _ in range(2)}
    bob_id = await _start_conversation(client, BOB)

    as_alice = await client.get("/api/v1/sessions", headers=ALICE)
    as_bob = await client.get("/api/v1/sessions", headers=BOB)

    assert as_alice.status_code == 200
    assert {s["id"] for s in as_alice.json()} == alice_ids
    assert {s["user_id"] for s in as_alice.json()} == {"alice"}
    assert [s["id"] for s in as_bob.json()] == [bob_id]


async def test_list_pages_with_limit_and_offset(client: AsyncClient) -> None:
    created = {await _start_conversation(client, ALICE) for _ in range(3)}

    first = (await client.get("/api/v1/sessions?limit=2", headers=ALICE)).json()
    second = (await client.get("/api/v1/sessions?limit=2&offset=2", headers=ALICE)).json()

    assert len(first) == 2
    assert len(second) == 1
    assert {s["id"] for s in first + second} == created


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1"])
async def test_list_rejects_bad_paging_values(client: AsyncClient, query: str) -> None:
    response = await client.get(f"/api/v1/sessions?{query}", headers=ALICE)
    assert response.status_code == 422


async def test_list_needs_a_login(client: AsyncClient) -> None:
    response = await client.get("/api/v1/sessions")
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("url", "body"),
    [
        # The old README sent "session_id"; it used to be silently ignored.
        ("/api/v1/chat", {"message": "Hi", "session_id": "user-123"}),
        ("/api/v1/chat/orchestrate", {"message": "Hi", "unknown": 1}),
        ("/api/v1/chat/fan-out", {"message": "Hi", "agent_names": ["qa"], "unknown": 1}),
        ("/api/v1/ingest", {"text": "Some text", "source": "a.txt", "unknown": 1}),
    ],
)
async def test_unknown_fields_are_rejected(
    client: AsyncClient, url: str, body: dict[str, object]
) -> None:
    response = await client.post(url, json=body, headers=ALICE)

    assert response.status_code == 422
    assert "extra" in response.text.lower() or "not permitted" in response.text.lower()


# ─── Continuing a conversation: owner only ───────────────────────────────────

CHAT_URLS = [
    ("/api/v1/chat", {}),
    ("/api/v1/chat/stream", {}),
    ("/api/v1/chat/orchestrate", {}),
    ("/api/v1/chat/fan-out", {"agent_names": ["qa"]}),
]


@pytest.mark.parametrize(("url", "extra"), CHAT_URLS)
async def test_chat_refuses_someone_elses_conversation(
    client: AsyncClient, url: str, extra: dict[str, object]
) -> None:
    alice_conversation = await _start_conversation(client, ALICE)

    body = {"message": "Show me alice's chat", "conversation_id": alice_conversation, **extra}
    as_bob = await client.post(url, json=body, headers=BOB)
    unknown = await client.post(
        url, json={**body, "conversation_id": str(uuid.uuid4())}, headers=BOB
    )

    assert as_bob.status_code == 404
    assert unknown.status_code == 404
    # "Someone else's" looks exactly like "doesn't exist".
    for key in ("error_code", "message"):
        assert as_bob.json()[key] == unknown.json()[key]
    # Bob's attempt added nothing to alice's conversation.
    messages = await client.get(f"/api/v1/sessions/{alice_conversation}/messages", headers=ALICE)
    assert len(messages.json()) == 2


async def test_owner_can_continue_their_conversation(client: AsyncClient) -> None:
    conversation = await _start_conversation(client, ALICE)

    response = await client.post(
        "/api/v1/chat",
        json={"message": "And again", "conversation_id": conversation},
        headers=ALICE,
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == conversation


async def test_chat_metadata_is_saved_and_merged(client: AsyncClient) -> None:
    first = await client.post(
        "/api/v1/chat",
        json={"message": "Hello", "metadata": {"channel": "web", "lang": "en"}},
        headers=ALICE,
    )
    conversation_id = first.json()["conversation_id"]
    await client.post(
        "/api/v1/chat",
        json={"message": "Again", "conversation_id": conversation_id, "metadata": {"lang": "de"}},
        headers=ALICE,
    )

    session = (await client.get(f"/api/v1/sessions/{conversation_id}", headers=ALICE)).json()

    assert session["metadata"] == {"channel": "web", "lang": "de"}


async def test_latest_chat_lists_first(client: AsyncClient) -> None:
    older = await _start_conversation(client, ALICE)
    newer = await _start_conversation(client, ALICE)

    await client.post(
        "/api/v1/chat", json={"message": "Back", "conversation_id": older}, headers=ALICE
    )

    listed = (await client.get("/api/v1/sessions", headers=ALICE)).json()
    assert [s["id"] for s in listed] == [older, newer]
    messages = (await client.get(f"/api/v1/sessions/{older}/messages", headers=ALICE)).json()
    assert len(messages) == 4
    assert not any(m["archived"] for m in messages)
