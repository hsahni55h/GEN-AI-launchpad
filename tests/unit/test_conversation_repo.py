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
async def test_replace_messages_keeps_the_order(repo: ConversationRepo) -> None:
    conversation = await repo.create_conversation(user_id="user-1")
    new_messages = [{"role": "summary", "content": "s"}] + [
        {"role": "user", "content": f"m{i}"} for i in range(20)
    ]

    await repo.replace_messages(conversation.id, new_messages)  # type: ignore[arg-type]

    messages = await repo.get_messages(conversation.id)
    assert [m.content for m in messages] == ["s"] + [f"m{i}" for i in range(20)]
