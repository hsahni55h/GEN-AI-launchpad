"""Unit tests for the conversation repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from genai_template.memory.conversation_repo import ConversationRepo
from genai_template.persistence.models import Base


@pytest.fixture
async def session_factory() -> async_sessionmaker[AsyncSession]:
    """Create an in-memory SQLite database for testing."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory

    await engine.dispose()


@pytest.fixture
def repo(session_factory: async_sessionmaker[AsyncSession]) -> ConversationRepo:
    """Create a conversation repo with in-memory database."""
    return ConversationRepo(session_factory=session_factory)


@pytest.mark.asyncio
async def test_create_conversation(repo: ConversationRepo) -> None:
    """Verify conversation creation."""
    conversation = await repo.create_conversation(user_id="user-1", title="Test Chat")
    assert conversation.id is not None
    assert conversation.user_id == "user-1"
    assert conversation.title == "Test Chat"


@pytest.mark.asyncio
async def test_add_and_get_messages(repo: ConversationRepo) -> None:
    """Verify message persistence and retrieval."""
    conversation = await repo.create_conversation(user_id="user-1")

    await repo.add_message(
        conversation_id=conversation.id,
        role="user",
        content="Hello!",
    )
    await repo.add_message(
        conversation_id=conversation.id,
        role="assistant",
        content="Hi there!",
        model="gpt-4o",
        tokens_in=10,
        tokens_out=5,
    )

    messages = await repo.get_messages(conversation.id)
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[1].role == "assistant"
    assert messages[1].model == "gpt-4o"


@pytest.mark.asyncio
async def test_delete_conversation(repo: ConversationRepo) -> None:
    """Verify conversation deletion cascades to messages."""
    conversation = await repo.create_conversation(user_id="user-1")
    await repo.add_message(conversation.id, role="user", content="Test")

    deleted = await repo.delete_conversation(conversation.id)
    assert deleted is True

    # Should not exist anymore
    result = await repo.get_conversation(conversation.id)
    assert result is None


@pytest.mark.asyncio
async def test_delete_nonexistent_conversation(repo: ConversationRepo) -> None:
    """Verify deleting a non-existent conversation returns False."""
    deleted = await repo.delete_conversation(uuid.uuid4())
    assert deleted is False


@pytest.mark.asyncio
async def test_get_messages_returns_the_newest_rows_oldest_first(repo: ConversationRepo) -> None:
    conversation = await repo.create_conversation(user_id="user-1")
    start = datetime.now(UTC)
    await repo.add_turn(
        conversation.id,
        [
            {"role": "user", "content": f"m{i}", "created_at": start + timedelta(seconds=i)}
            for i in range(5)
        ],
    )

    messages = await repo.get_messages(conversation.id, limit=3)

    assert [m.content for m in messages] == ["m2", "m3", "m4"]


@pytest.mark.asyncio
async def test_archive_messages_keeps_the_originals(repo: ConversationRepo) -> None:
    """Summarising hides old rows from the model but never deletes them."""
    conversation = await repo.create_conversation(user_id="user-1")
    start = datetime.now(UTC)
    await repo.add_turn(
        conversation.id,
        [
            {"role": "user", "content": f"m{i}", "created_at": start + timedelta(seconds=i)}
            for i in range(5)
        ],
    )
    rows = await repo.get_messages(conversation.id)

    await repo.archive_messages(
        conversation.id,
        [r.id for r in rows[:3]],
        {"role": "summary", "content": "s"},
        rows[3].created_at - timedelta(microseconds=1),
    )

    live = await repo.get_messages(conversation.id)
    assert [m.content for m in live] == ["s", "m3", "m4"]
    assert await repo.count_messages(conversation.id) == 3
    everything = await repo.get_messages(conversation.id, include_archived=True)
    assert [(m.content, m.archived) for m in everything] == [
        ("m0", True),
        ("m1", True),
        ("m2", True),
        ("s", False),
        ("m3", False),
        ("m4", False),
    ]


@pytest.mark.asyncio
async def test_count_messages_is_not_capped(repo: ConversationRepo) -> None:
    conversation = await repo.create_conversation(user_id="user-1")
    await repo.add_turn(conversation.id, [{"role": "user", "content": f"m{i}"} for i in range(60)])

    assert await repo.count_messages(conversation.id) == 60
    assert len(await repo.get_messages(conversation.id)) == 50


@pytest.mark.asyncio
async def test_new_message_moves_conversation_to_the_top(repo: ConversationRepo) -> None:
    """updated_at follows the latest message, so lists show the latest chat first."""
    older = await repo.create_conversation(user_id="user-1", title="older")
    newer = await repo.create_conversation(user_id="user-1", title="newer")
    await repo.add_turn(newer.id, [{"role": "user", "content": "hi"}])
    before = (await repo.get_conversation(older.id)).updated_at  # type: ignore[union-attr]

    await repo.add_turn(older.id, [{"role": "user", "content": "back again"}])

    after = (await repo.get_conversation(older.id)).updated_at  # type: ignore[union-attr]
    assert after > before
    listed = await repo.get_conversations_for_user("user-1")
    assert [c.title for c in listed] == ["older", "newer"]

    await repo.add_message(newer.id, role="user", content="and me")
    listed = await repo.get_conversations_for_user("user-1")
    assert [c.title for c in listed] == ["newer", "older"]


@pytest.mark.asyncio
async def test_add_turn_saves_and_merges_metadata(repo: ConversationRepo) -> None:
    conversation_id = uuid.uuid4()
    await repo.add_turn(
        conversation_id,
        [{"role": "user", "content": "hi"}],
        create_for_user_id="user-1",
        metadata={"channel": "web", "lang": "en"},
    )
    await repo.add_turn(
        conversation_id,
        [{"role": "user", "content": "again"}],
        metadata={"lang": "de", "ticket": 7},
    )
    await repo.add_turn(conversation_id, [{"role": "user", "content": "no metadata"}])

    conversation = await repo.get_conversation(conversation_id)
    assert conversation is not None
    assert conversation.metadata_ == {"channel": "web", "lang": "de", "ticket": 7}
