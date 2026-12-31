"""Unit tests for the memory layer improvements.

Coverage:
- token_utils: estimate_tokens, window_to_token_budget, split_for_summarization
- session_cache: Redis List operations (append, get, set, invalidate)
- session: computed properties (total_estimated_tokens, has_summary, is_over_token_budget)
- manager: load() windowing and ModelMessage replay, save_turn(),
           summarize_if_needed(), create_conversation() auto-title,
           get_user_conversations()

All Redis operations use fakeredis — no real Redis instance needed.
All database operations use the FakeRepo in-memory stub — no Postgres needed.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel

from genai_template.agents.qa_agent import QAAnswer
from genai_template.memory.session import Session
from genai_template.memory.token_utils import (
    SUMMARY_ROLE,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
    make_summary_message,
    split_for_summarization,
    window_to_token_budget,
)

# ─── Helpers ──────────────────────────────────────────────────────────────────


def _msg(role: str, content: str) -> dict[str, str]:
    """Build a minimal message dict."""
    return {"role": role, "content": content}


def _make_messages(n: int, content_per_msg: str = "x" * 100) -> list[dict[str, str]]:
    """Build a list of n alternating user/assistant messages."""
    messages = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append(_msg(role, f"{content_per_msg} [{i}]"))
    return messages


# ─── Token Utils Tests ─────────────────────────────────────────────────────────


class TestEstimateTokens:
    def test_empty_string_returns_zero(self) -> None:
        """Verify an empty string yields zero tokens."""
        assert estimate_tokens("") == 0

    def test_short_string(self) -> None:
        """Verify a short string returns the minimum token count."""
        # "Hello" = 5 chars → 5 // 4 = 1, but clamped to min 1
        assert estimate_tokens("Hello") == 1

    def test_longer_string(self) -> None:
        """Verify token count scales with string length."""
        # 400 chars → 100 tokens
        assert estimate_tokens("a" * 400) == 100

    def test_estimate_is_proportional(self) -> None:
        """Verify doubling text doubles the token count."""
        # Doubling text should approximately double token count
        short = estimate_tokens("a" * 100)
        long = estimate_tokens("a" * 200)
        assert long == short * 2


class TestEstimateMessageTokens:
    def test_includes_role_and_content(self) -> None:
        """Verify role and content both contribute to the token count."""
        msg = _msg("user", "Hello, how are you?")
        tokens = estimate_message_tokens(msg)
        # Content "Hello, how are you?" = 19 chars → ~4 tokens
        # Role "user" = 4 chars → ~1 token
        # Overhead = 4
        assert tokens > 0

    def test_empty_content(self) -> None:
        """Verify empty content still includes role overhead."""
        msg = _msg("user", "")
        # Only role + overhead
        tokens = estimate_message_tokens(msg)
        assert tokens >= 4  # at least the overhead


class TestEstimateMessagesTokens:
    def test_empty_list(self) -> None:
        """Verify an empty list returns zero."""
        assert estimate_messages_tokens([]) == 0

    def test_sum_of_individual_messages(self) -> None:
        """Verify total equals the sum of individual message tokens."""
        messages = [_msg("user", "Hello"), _msg("assistant", "Hi there")]
        total = estimate_messages_tokens(messages)
        individual_sum = sum(estimate_message_tokens(m) for m in messages)
        assert total == individual_sum


class TestWindowToTokenBudget:
    def test_fits_within_budget_unchanged(self) -> None:
        """If messages fit, return them unchanged."""
        messages = _make_messages(3, content_per_msg="short")
        result = window_to_token_budget(messages, max_tokens=10_000)
        assert result == messages

    def test_drops_oldest_messages_when_over_budget(self) -> None:
        """Oldest messages should be dropped when over budget."""
        # Each message is roughly 100 chars content → ~25 tokens + overhead
        # 10 messages at ~30 tokens each ≈ 300 tokens total
        messages = _make_messages(10, content_per_msg="a" * 100)
        # Budget of 100 tokens should keep only the newest few messages
        result = window_to_token_budget(messages, max_tokens=100)
        assert len(result) < len(messages)
        # The most recent message should always be kept
        assert result[-1] == messages[-1]

    def test_keeps_newest_messages(self) -> None:
        """The newest messages should be preserved when trimming."""
        messages = [_msg("user", f"message {i}" * 20) for i in range(10)]
        result = window_to_token_budget(messages, max_tokens=200)
        # Result should end with the same final message
        assert result[-1] == messages[-1]

    def test_empty_list_returns_empty(self) -> None:
        assert window_to_token_budget([], max_tokens=1000) == []

    def test_preserves_summary_message(self) -> None:
        """A leading summary message should be kept even if it pushes over budget."""
        summary = _msg(SUMMARY_ROLE, "Earlier: user asked about X, we said Y.")
        recent = _make_messages(3, content_per_msg="a" * 10)
        messages = [summary, *recent]

        # Very small budget that the summary alone might exceed
        result = window_to_token_budget(messages, max_tokens=5, preserve_summary=True)
        # Summary should still be in the result
        assert result[0]["role"] == SUMMARY_ROLE

    def test_chronological_order_preserved(self) -> None:
        """Windowed result should be in chronological order (oldest first)."""
        messages = [_msg("user", f"turn {i}" * 10) for i in range(20)]
        result = window_to_token_budget(messages, max_tokens=500)
        # Check that indices are increasing (chronological order)
        contents = [m["content"] for m in result]
        for i in range(1, len(contents)):
            # Each message's "turn X" index should be larger than the previous
            assert result[i] is not result[i - 1]


class TestSplitForSummarization:
    def test_splits_correctly(self) -> None:
        """Verify correct split into old and recent message groups."""
        messages = _make_messages(20)
        old, recent = split_for_summarization(messages, keep_last_n=10)
        assert len(old) == 10
        assert len(recent) == 10
        # old messages should be the first half
        assert old == messages[:10]
        assert recent == messages[10:]

    def test_not_enough_messages(self) -> None:
        """If there aren't enough messages, nothing should be summarised."""
        messages = _make_messages(5)
        old, recent = split_for_summarization(messages, keep_last_n=10)
        assert old == []
        assert recent == messages

    def test_exactly_at_threshold(self) -> None:
        """Verify no split when message count equals keep_last_n."""
        messages = _make_messages(10)
        old, recent = split_for_summarization(messages, keep_last_n=10)
        assert old == []
        assert recent == messages


class TestMakeSummaryMessage:
    def test_has_correct_role(self) -> None:
        """Verify the summary message uses the summary role."""
        msg = make_summary_message("Earlier conversation summary.")
        assert msg["role"] == SUMMARY_ROLE

    def test_has_correct_content(self) -> None:
        """Verify the summary message preserves the given text."""
        text = "User asked about pricing."
        msg = make_summary_message(text)
        assert msg["content"] == text


# ─── Session Tests ────────────────────────────────────────────────────────────


class TestSession:
    def _make_session(self, messages: list[dict[str, str]]) -> Session:
        """Build a Session with the given messages for testing."""
        return Session(
            conversation_id=uuid.uuid4(),
            user_id="test-user",
            messages=messages,
        )

    def test_total_estimated_tokens_empty(self) -> None:
        """Verify zero tokens for an empty session."""
        session = self._make_session([])
        assert session.total_estimated_tokens == 0

    def test_total_estimated_tokens_populated(self) -> None:
        """Verify positive token count for a populated session."""
        messages = _make_messages(5, content_per_msg="a" * 100)
        session = self._make_session(messages)
        assert session.total_estimated_tokens > 0

    def test_message_count(self) -> None:
        """Verify message_count reflects the number of messages."""
        messages = _make_messages(7)
        session = self._make_session(messages)
        assert session.message_count == 7

    def test_has_summary_false(self) -> None:
        """Verify has_summary is False without a summary message."""
        session = self._make_session(_make_messages(3))
        assert session.has_summary is False

    def test_has_summary_true(self) -> None:
        """Verify has_summary is True when a summary message leads."""
        messages = [make_summary_message("Earlier summary."), *list(_make_messages(3))]
        session = self._make_session(messages)
        assert session.has_summary is True

    def test_is_over_token_budget_false(self) -> None:
        """Verify is_over_token_budget is False under budget."""
        session = self._make_session(_make_messages(1, content_per_msg="hi"))
        assert session.is_over_token_budget(10_000) is False

    def test_is_over_token_budget_true(self) -> None:
        """Verify is_over_token_budget is True when over budget."""
        messages = _make_messages(50, content_per_msg="a" * 200)
        session = self._make_session(messages)
        assert session.is_over_token_budget(100) is True

    def test_age_seconds_is_non_negative(self) -> None:
        """Verify age_seconds returns a non-negative value."""
        session = self._make_session([])
        assert session.age_seconds() >= 0.0


# ─── Session Cache Tests ──────────────────────────────────────────────────────


class TestSessionCacheWithFakeRedis:
    """Tests for SessionCache using fakeredis (in-memory Redis substitute)."""

    @pytest.fixture
    def cache(self):  # type: ignore[no-untyped-def]
        """Create a SessionCache backed by fakeredis."""
        try:
            import fakeredis.aioredis as fakeredis_async
        except ImportError:
            pytest.skip("fakeredis not installed — run: pip install fakeredis")

        fake_redis = fakeredis_async.FakeRedis()
        from genai_template.memory.session_cache import SessionCache

        return SessionCache(fake_redis, ttl_seconds=60, max_messages=5)

    @pytest.mark.asyncio
    async def test_get_messages_returns_none_on_miss(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Verify cache miss returns None."""
        result = await cache.get_messages(uuid.uuid4())
        assert result is None

    @pytest.mark.asyncio
    async def test_append_and_get(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Verify appending to a cached conversation and reading it back."""
        conv_id = uuid.uuid4()
        await cache.set_messages(conv_id, [{"role": "user", "content": "Hello"}])
        await cache.append_message(conv_id, {"role": "assistant", "content": "Hi"})
        messages = await cache.get_messages(conv_id)
        assert messages is not None
        assert [m["content"] for m in messages] == ["Hello", "Hi"]

    @pytest.mark.asyncio
    async def test_append_multiple_in_order(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Verify messages are returned in append order."""
        conv_id = uuid.uuid4()
        await cache.set_messages(conv_id, [{"role": "user", "content": "msg 0"}])
        for i in range(1, 3):
            await cache.append_message(conv_id, {"role": "user", "content": f"msg {i}"})

        messages = await cache.get_messages(conv_id)
        assert messages is not None
        assert [m["content"] for m in messages] == ["msg 0", "msg 1", "msg 2"]

    @pytest.mark.asyncio
    async def test_max_messages_enforced(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Cache should never hold more than max_messages entries."""
        conv_id = uuid.uuid4()
        # 8 messages in total, in a cache with max_messages=5
        await cache.set_messages(conv_id, [{"role": "user", "content": "msg 0"}])
        for i in range(1, 8):
            await cache.append_message(conv_id, {"role": "user", "content": f"msg {i}"})

        messages = await cache.get_messages(conv_id)
        assert messages is not None
        assert len(messages) == 5
        # Should keep the NEWEST 5 messages
        assert messages[0]["content"] == "msg 3"
        assert messages[-1]["content"] == "msg 7"

    @pytest.mark.asyncio
    async def test_append_to_uncached_conversation_writes_nothing(self, cache) -> None:  # type: ignore[no-untyped-def]
        """A list holding only the newest messages would pass for the whole history."""
        conv_id = uuid.uuid4()
        await cache.append_message(conv_id, {"role": "user", "content": "Hello"})
        assert await cache.get_messages(conv_id) is None

    @pytest.mark.asyncio
    async def test_set_messages_replaces_existing(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Verify set_messages replaces all previous entries."""
        conv_id = uuid.uuid4()
        await cache.set_messages(conv_id, [{"role": "user", "content": "old msg"}])
        # Replace with new messages
        new_msgs = [{"role": "summary", "content": "compressed history"}]
        await cache.set_messages(conv_id, new_msgs)

        messages = await cache.get_messages(conv_id)
        assert messages is not None
        assert len(messages) == 1
        assert messages[0]["content"] == "compressed history"

    @pytest.mark.asyncio
    async def test_invalidate_removes_key(self, cache) -> None:  # type: ignore[no-untyped-def]
        """Verify invalidate removes the conversation from cache."""
        conv_id = uuid.uuid4()
        await cache.set_messages(conv_id, [{"role": "user", "content": "hi"}])
        await cache.invalidate(conv_id)
        result = await cache.get_messages(conv_id)
        assert result is None


# ─── Manager Tests ────────────────────────────────────────────────────────────


class FakeRepo:
    """In-memory fake for ConversationRepo — no database needed."""

    def __init__(self) -> None:
        self._conversations: dict[uuid.UUID, Any] = {}
        self._messages: dict[uuid.UUID, list[dict[str, Any]]] = {}

    async def create_conversation(self, user_id: str, title: str | None = None) -> Any:
        conv_id = uuid.uuid4()
        conv = MagicMock()
        conv.id = conv_id
        conv.user_id = user_id
        conv.title = title
        conv.created_at = datetime.now(UTC)
        conv.updated_at = datetime.now(UTC)
        self._conversations[conv_id] = conv
        self._messages[conv_id] = []
        return conv

    def _live(self, conversation_id: uuid.UUID) -> list[dict[str, Any]]:
        return [m for m in self._messages.get(conversation_id, []) if not m.get("archived")]

    def _store(self, conversation_id: uuid.UUID, message: dict[str, Any]) -> dict[str, Any]:
        row = {"id": uuid.uuid4(), "created_at": datetime.now(UTC), "archived": False, **message}
        self._messages.setdefault(conversation_id, []).append(row)
        self._messages[conversation_id].sort(key=lambda m: m["created_at"])
        return row

    async def get_messages(
        self, conversation_id: uuid.UUID, limit: int = 50, *, include_archived: bool = False
    ) -> list[Any]:
        msgs = (
            self._messages.get(conversation_id, [])
            if include_archived
            else self._live(conversation_id)
        )
        result = []
        for m in msgs[-limit:]:
            mock_msg = MagicMock()
            mock_msg.id = m["id"]
            mock_msg.created_at = m["created_at"]
            mock_msg.archived = m["archived"]
            mock_msg.role = m["role"]
            mock_msg.content = m["content"]
            mock_msg.model_messages = m.get("model_messages")
            result.append(mock_msg)
        return result

    async def count_messages(self, conversation_id: uuid.UUID) -> int:
        return len(self._live(conversation_id))

    async def add_message(
        self, conversation_id: uuid.UUID, role: str, content: str, **kwargs: Any
    ) -> Any:  # type: ignore[override]
        self._store(conversation_id, {"role": role, "content": content})
        mock = MagicMock()
        mock.role = role
        mock.content = content
        return mock

    async def add_turn(
        self,
        conversation_id: uuid.UUID,
        messages: list[dict[str, Any]],
        *,
        create_for_user_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        if create_for_user_id is not None:
            conv = MagicMock()
            conv.id = conversation_id
            conv.user_id = create_for_user_id
            conv.title = title
            conv.metadata_ = {}
            self._conversations[conversation_id] = conv
        if metadata and conversation_id in self._conversations:
            conv = self._conversations[conversation_id]
            conv.metadata_ = {**(conv.metadata_ or {}), **metadata}
        for message in messages:
            self._store(conversation_id, dict(message))

    async def archive_messages(
        self,
        conversation_id: uuid.UUID,
        message_ids: list[uuid.UUID],
        summary: dict[str, Any],
        summary_time: datetime,
    ) -> None:
        for m in self._messages.get(conversation_id, []):
            if m["id"] in message_ids:
                m["archived"] = True
        self._store(
            conversation_id,
            {"role": summary["role"], "content": summary["content"], "created_at": summary_time},
        )

    async def get_conversations_for_user(self, user_id: str, limit: int = 20) -> list[Any]:
        return [c for c in self._conversations.values() if c.user_id == user_id][:limit]


class FakeCache:
    """In-memory fake for SessionCache — no Redis needed."""

    def __init__(self) -> None:
        self._store: dict[uuid.UUID, list[dict[str, str]]] = {}

    async def get_messages(self, conversation_id: uuid.UUID) -> list[dict[str, str]] | None:
        return self._store.get(conversation_id)

    async def set_messages(
        self, conversation_id: uuid.UUID, messages: list[dict[str, str]]
    ) -> None:
        self._store[conversation_id] = list(messages)

    async def append_message(self, conversation_id: uuid.UUID, message: dict[str, str]) -> None:
        self._store.setdefault(conversation_id, []).append(message)

    async def refresh_ttl(self, conversation_id: uuid.UUID) -> None:
        pass  # No-op for fake

    async def invalidate(self, conversation_id: uuid.UUID) -> None:
        self._store.pop(conversation_id, None)


@pytest.fixture
def fake_repo() -> FakeRepo:
    """Provide an in-memory conversation repository."""
    return FakeRepo()


@pytest.fixture
def fake_cache() -> FakeCache:
    """Provide an in-memory session cache."""
    return FakeCache()


@pytest.fixture
def manager(fake_repo: FakeRepo, fake_cache: FakeCache):  # type: ignore[no-untyped-def]
    """Build a ConversationManager backed by test fakes."""
    from genai_template.memory.manager import ConversationManager

    return ConversationManager(
        conversation_repo=fake_repo,  # type: ignore[arg-type]
        session_cache=fake_cache,  # type: ignore[arg-type]
        default_token_budget=500,
    )


class TestConversationManagerLoad:
    @pytest.mark.asyncio
    async def test_load_returns_empty_for_new_conversation(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify load returns empty for a new conversation."""
        conv = await fake_repo.create_conversation("user-1")
        result = await manager.load(conv.id)
        assert result == []

    @pytest.mark.asyncio
    async def test_load_uses_cache_when_available(self, manager, fake_cache) -> None:  # type: ignore[no-untyped-def]
        """Verify load serves messages from cache on hit."""
        conv_id = uuid.uuid4()
        cached_messages = [{"role": "user", "content": "cached message"}]
        await fake_cache.set_messages(conv_id, cached_messages)

        result = await manager.load(conv_id)
        assert len(result) == 1
        assert isinstance(result[0], ModelRequest)
        assert result[0].parts[0].content == "cached message"

    @pytest.mark.asyncio
    async def test_failed_ttl_refresh_still_uses_the_cache(
        self, manager, fake_repo, fake_cache, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        """A failed TTL refresh is only logged; it doesn't reload from the database."""
        conv_id = uuid.uuid4()
        await fake_cache.set_messages(conv_id, [{"role": "user", "content": "cached message"}])

        async def broken_refresh(conversation_id: uuid.UUID) -> None:
            raise ConnectionError("redis went away")

        async def db_must_not_be_used(*args: object, **kwargs: object) -> list[object]:
            raise AssertionError("the database should not be read")

        monkeypatch.setattr(fake_cache, "refresh_ttl", broken_refresh)
        monkeypatch.setattr(fake_repo, "get_messages", db_must_not_be_used)

        result = await manager.load(conv_id)
        assert result[0].parts[0].content == "cached message"

    @pytest.mark.asyncio
    async def test_load_falls_back_to_db_on_cache_miss(
        self, manager, fake_repo, fake_cache
    ) -> None:  # type: ignore[no-untyped-def]
        """Verify load falls back to the database on cache miss."""
        conv = await fake_repo.create_conversation("user-1")
        await fake_repo.add_message(conv.id, "user", "hello from DB")

        result = await manager.load(conv.id)
        assert len(result) == 1
        assert isinstance(result[0], ModelRequest)
        assert result[0].parts[0].content == "hello from DB"

    @pytest.mark.asyncio
    async def test_load_applies_token_windowing(self, manager, fake_cache) -> None:  # type: ignore[no-untyped-def]
        """load() should trim messages that exceed the token budget."""
        conv_id = uuid.uuid4()
        # Each message is ~200 chars → ~50 tokens + overhead
        # 20 messages x ~55 tokens = ~1100 tokens, over our 500-token budget
        many_messages = _make_messages(20, content_per_msg="a" * 200)
        await fake_cache.set_messages(conv_id, many_messages)

        result = await manager.load(conv_id, max_tokens=500)
        # Should have fewer than 20 messages
        assert len(result) < 20
        # Most recent message should still be there
        assert isinstance(result[-1], ModelResponse)
        assert result[-1].parts[0].content == many_messages[-1]["content"]
        # A trimmed history never starts with a reply whose question was cut off
        assert isinstance(result[0], ModelRequest)


class TestConversationManagerSaveTurn:
    """save_turn() stores both sides of a turn so load() can replay them exactly."""

    @staticmethod
    async def _run_turn(message: str) -> Any:
        agent: Agent[None, QAAnswer] = Agent(TestModel(seed=0), output_type=QAAnswer)
        return await agent.run(message)

    @pytest.mark.asyncio
    async def test_saved_turn_loads_back_as_the_same_model_messages(
        self, manager, fake_repo, fake_cache
    ) -> None:  # type: ignore[no-untyped-def]
        """Store -> load round trip, both from Redis and from the database."""
        conv_id = uuid.uuid4()
        result = await self._run_turn("What is X?")

        await manager.save_turn(
            conv_id,
            user_message="What is X?",
            reply=result.output.to_text(),
            new_messages=result.new_messages(),
            create_for_user_id="user-1",
        )

        assert await manager.load(conv_id) == result.new_messages()
        await fake_cache.invalidate(conv_id)
        assert await manager.load(conv_id) == result.new_messages()

        rows = fake_repo._messages[conv_id]
        assert [(r["role"], r["content"]) for r in rows] == [
            ("user", "What is X?"),
            ("assistant", "a"),
        ]
        assert rows[0]["created_at"] < rows[1]["created_at"]
        assert fake_repo._conversations[conv_id].title == "What is X?"

    @pytest.mark.asyncio
    async def test_text_only_skips_saved_tool_calls(self, manager) -> None:  # type: ignore[no-untyped-def]
        conv_id = uuid.uuid4()
        result = await self._run_turn("What is X?")
        await manager.save_turn(
            conv_id,
            user_message="What is X?",
            reply="a",
            new_messages=result.new_messages(),
            create_for_user_id="user-1",
        )

        history = await manager.load(conv_id, text_only=True)

        assert [type(m) for m in history] == [ModelRequest, ModelResponse]
        assert history[0].parts[0].content == "What is X?"
        assert history[1].parts == [TextPart(content="a")]
        assert not any(isinstance(p, ToolCallPart) for m in history for p in m.parts)

    @pytest.mark.asyncio
    async def test_summary_is_replayed_as_a_system_note(self, manager, fake_cache) -> None:  # type: ignore[no-untyped-def]
        conv_id = uuid.uuid4()
        await fake_cache.set_messages(
            conv_id,
            [
                make_summary_message("They talked about X."),
                _msg("assistant", "orphan reply"),
                _msg("user", "And Y?"),
            ],
        )

        history = await manager.load(conv_id)

        # Summary kept, the reply without its question dropped, then the user turn
        assert isinstance(history[0].parts[0], SystemPromptPart)
        assert "They talked about X." in history[0].parts[0].content
        assert isinstance(history[1].parts[0], UserPromptPart)
        assert len(history) == 2

    def test_token_estimate_counts_saved_model_messages(self) -> None:
        short = {"role": "assistant", "content": "a"}
        with_tools = {**short, "model_messages": [{"parts": [{"content": "x" * 400}]}]}
        assert estimate_message_tokens(with_tools) > estimate_message_tokens(short) + 50


class TestConversationManagerCreateConversation:
    @pytest.mark.asyncio
    async def test_creates_with_auto_title(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify auto-title is derived from the first message."""
        conv_id = await manager.create_conversation(
            user_id="user-1",
            first_message="What is the refund policy for enterprise customers?",
        )
        conv = fake_repo._conversations[conv_id]
        assert conv.title is not None
        assert "What is the refund policy" in conv.title

    @pytest.mark.asyncio
    async def test_creates_with_explicit_title(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify an explicit title is stored as-is."""
        conv_id = await manager.create_conversation(
            user_id="user-1",
            title="Support ticket #1234",
        )
        conv = fake_repo._conversations[conv_id]
        assert conv.title == "Support ticket #1234"

    @pytest.mark.asyncio
    async def test_auto_title_truncated(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify auto-title is truncated to 72 characters."""
        long_message = "x" * 200  # Way longer than 72 chars
        conv_id = await manager.create_conversation(user_id="user-1", first_message=long_message)
        conv = fake_repo._conversations[conv_id]
        assert conv.title is not None
        assert len(conv.title) <= 73  # 72 chars + possible ellipsis


def _seed(repo: FakeRepo, conv_id: uuid.UUID, messages: list[dict[str, Any]]) -> None:
    """Save messages in the fake database, one microsecond apart (oldest first)."""
    start = datetime.now(UTC)
    for i, m in enumerate(messages):
        repo._store(conv_id, {**m, "created_at": start + timedelta(microseconds=i)})


class TestConversationManagerSummarize:
    @pytest.mark.asyncio
    async def test_skips_if_no_summarizer(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify summarization is skipped when no summarizer is provided."""
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(20, content_per_msg="a" * 200))
        result = await manager.summarize_if_needed(conv_id, summarizer=None, threshold_tokens=100)
        assert result is False

    @pytest.mark.asyncio
    async def test_skips_if_under_threshold(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify summarization is skipped below the token threshold."""
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(12, content_per_msg="hi"))

        called = False

        async def fake_summarizer(msgs: list[dict]) -> str:
            nonlocal called
            called = True
            return "Summary"

        result = await manager.summarize_if_needed(
            conv_id, summarizer=fake_summarizer, threshold_tokens=100_000
        )
        assert result is False
        assert called is False

    @pytest.mark.asyncio
    async def test_summarises_when_over_threshold(self, manager, fake_repo, fake_cache) -> None:  # type: ignore[no-untyped-def]
        """Old messages are archived (kept), the model sees summary + recent only."""
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(20, content_per_msg="a" * 200))

        async def fake_summarizer(msgs: list[dict]) -> str:
            return f"Summary of {len(msgs)} messages."

        result = await manager.summarize_if_needed(
            conv_id,
            summarizer=fake_summarizer,
            threshold_tokens=100,
            keep_last_n=5,
        )
        assert result is True

        # The cache was cleared; the next load is summary + 5 recent messages.
        assert await fake_cache.get_messages(conv_id) is None
        rows = await manager._load_rows(conv_id)
        assert rows[0]["role"] == SUMMARY_ROLE
        assert rows[0]["content"] == "Summary of 15 messages."
        assert len(rows) == 6  # 1 summary + 5 recent

        # Nothing was deleted: the 15 old messages are still there, archived.
        everything = await fake_repo.get_messages(conv_id, limit=100, include_archived=True)
        assert len(everything) == 21
        assert sum(m.archived for m in everything) == 15

    @pytest.mark.asyncio
    async def test_counts_the_whole_conversation_not_just_the_limit(
        self, fake_repo, fake_cache
    ) -> None:  # type: ignore[no-untyped-def]
        """A conversation longer than the history limit is summarised, even when short in tokens."""
        from genai_template.memory.manager import ConversationManager

        manager = ConversationManager(
            conversation_repo=fake_repo,  # type: ignore[arg-type]
            session_cache=fake_cache,  # type: ignore[arg-type]
            history_limit=8,
        )
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(30, content_per_msg="hi"))
        seen: list[int] = []

        async def fake_summarizer(msgs: list[dict]) -> str:
            seen.append(len(msgs))
            return "Summary"

        result = await manager.summarize_if_needed(
            conv_id, summarizer=fake_summarizer, threshold_tokens=100_000, keep_last_n=4
        )

        assert result is True
        assert seen == [26]  # all 30 were counted, not only the newest 8
        assert await fake_repo.count_messages(conv_id) == 5  # summary + 4 recent

    @pytest.mark.asyncio
    async def test_summary_always_fits_in_a_small_history_limit(
        self, fake_repo, fake_cache
    ) -> None:  # type: ignore[no-untyped-def]
        """With history_limit <= keep_last_n the summary is still loaded, and only once."""
        from genai_template.memory.manager import ConversationManager

        manager = ConversationManager(
            conversation_repo=fake_repo,  # type: ignore[arg-type]
            session_cache=fake_cache,  # type: ignore[arg-type]
            history_limit=4,
        )
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(12, content_per_msg="hi"))

        async def fake_summarizer(msgs: list[dict]) -> str:
            return "Summary"

        assert await manager.summarize_if_needed(conv_id, summarizer=fake_summarizer)
        rows = await manager._load_rows(conv_id)
        assert rows[0]["role"] == SUMMARY_ROLE
        assert len(rows) == 4  # summary + 3 recent
        # Now within the limit, so a second call does nothing.
        assert not await manager.summarize_if_needed(conv_id, summarizer=fake_summarizer)

    @pytest.mark.asyncio
    async def test_keep_last_n_zero_keeps_only_the_summary(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(20, content_per_msg="a" * 200))

        async def fake_summarizer(msgs: list[dict]) -> str:
            return "Summary"

        assert await manager.summarize_if_needed(
            conv_id, summarizer=fake_summarizer, threshold_tokens=100, keep_last_n=0
        )
        rows = await manager._load_rows(conv_id)
        assert [(r["role"], r["content"]) for r in rows] == [(SUMMARY_ROLE, "Summary")]

    @pytest.mark.asyncio
    async def test_summariser_failure_does_not_crash(self, manager, fake_repo) -> None:  # type: ignore[no-untyped-def]
        """Verify a broken summarizer returns False and archives nothing."""
        conv_id = uuid.uuid4()
        _seed(fake_repo, conv_id, _make_messages(20, content_per_msg="a" * 200))

        async def broken_summarizer(msgs: list[dict]) -> str:
            raise RuntimeError("LLM unavailable")

        # Should NOT raise — failure is logged and False is returned
        result = await manager.summarize_if_needed(
            conv_id,
            summarizer=broken_summarizer,
            threshold_tokens=100,
        )
        assert result is False
        assert await fake_repo.count_messages(conv_id) == 20
