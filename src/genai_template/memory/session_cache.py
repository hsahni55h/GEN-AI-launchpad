"""Keep the recent messages of each conversation in Redis for fast reads.

Redis is a fast in-memory store. Each conversation is one Redis list under
the key "session:<conversation id>", one JSON message per item. It holds at
most MEMORY__HISTORY_LIMIT messages and expires after REDIS__SESSION_TTL_SECONDS
without use (TTL means "time to live"). Postgres always has the full history;
ConversationManager reads from there when a conversation is not cached. Only
ConversationManager should use this class.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable
from typing import TYPE_CHECKING, cast

from genai_template.memory.session import Session
from genai_template.memory.token_utils import MessageDict
from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from redis.asyncio import Redis

logger = get_logger(__name__)

_KEY_PREFIX = "session:"


def _awaitable[T](result: Awaitable[T] | T) -> Awaitable[T]:
    """Tell mypy that a redis-py command result can be awaited.

    redis-py types each command as "a value or an awaitable" because the
    normal and async clients share type hints. With the async client it is
    always awaitable. Nothing changes at runtime.
    """
    return cast(Awaitable[T], result)


class SessionCache:
    """Cache the recent messages of each conversation in a Redis list.

    A list makes adding one message cheap: no need to read and rewrite the
    whole history. Each Redis command runs as one step, so requests can add
    messages at the same time without extra locks.
    """

    def __init__(
        self,
        redis_client: Redis,
        ttl_seconds: int = 1800,
        max_messages: int = 50,
    ) -> None:
        """Keep the Redis client and the cache limits.

        Args:
            redis_client: An async Redis client (redis.asyncio).
            ttl_seconds: How long an unused conversation stays cached. Reads
                and writes restart the clock.
            max_messages: The most messages kept per conversation; adding
                one more drops the oldest from the cache (not the database).
        """
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    def _key(self, conversation_id: uuid.UUID) -> str:
        """Return the Redis key for a conversation's message list."""
        return f"{_KEY_PREFIX}{conversation_id}"

    async def get_messages(self, conversation_id: uuid.UUID) -> list[MessageDict] | None:
        """Return the cached messages, oldest first, or None if not cached.

        None (not []) tells "not cached" apart from "cached with no messages".
        """
        key = self._key(conversation_id)

        # LRANGE gives [] for a missing key too, so check that it exists first.
        exists = await self._redis.exists(key)
        if not exists:
            logger.debug("Cache miss", conversation_id=str(conversation_id))
            return None

        # The client is built with decode_responses=True, so items are str.
        raw_messages: list[str] = await _awaitable(self._redis.lrange(key, 0, -1))
        messages: list[MessageDict] = [json.loads(raw) for raw in raw_messages]

        logger.debug(
            "Cache hit",
            conversation_id=str(conversation_id),
            message_count=len(messages),
        )
        return messages

    async def get_session(self, conversation_id: uuid.UUID) -> Session | None:
        """Return the cached conversation as a Session, or None if not cached."""
        messages = await self.get_messages(conversation_id)
        if messages is None:
            return None

        return Session(
            conversation_id=conversation_id,
            user_id="",  # The cache doesn't store the user; read it from the database.
            messages=messages,
        )

    async def append_message(
        self,
        conversation_id: uuid.UUID,
        message: MessageDict,
    ) -> None:
        """Add one message to the end of the cached list, if the conversation is cached.

        If it isn't cached, nothing is written. A new list would hold only
        the newest messages, and the next load would take that as the whole
        history. Instead, the next load reads the full history from the
        database.
        """
        key = self._key(conversation_id)

        serialised = json.dumps(message, default=str)

        # RPUSHX adds only to an existing list; it returns 0 if there is none.
        length: int = await _awaitable(self._redis.rpushx(key, serialised))
        if length == 0:
            logger.debug("Not cached, append skipped", conversation_id=str(conversation_id))
            return

        # Keep only the newest max_messages items.
        await _awaitable(self._redis.ltrim(key, -self._max_messages, -1))

        # Restart the expiry clock, so an active chat doesn't expire.
        await self._redis.expire(key, self._ttl)

        logger.debug(
            "Message appended to cache",
            conversation_id=str(conversation_id),
            role=message.get("role"),
        )

    async def set_messages(
        self,
        conversation_id: uuid.UUID,
        messages: list[MessageDict],
    ) -> None:
        """Replace the cached messages with `messages` (only the newest max_messages are kept).

        Used to fill the cache from the database after a cache miss. The old
        list is replaced in one step, so no reader sees a half-written list.
        """
        key = self._key(conversation_id)

        trimmed = messages[-self._max_messages :]

        # A transaction pipeline runs delete + push + expire as one step.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            if trimmed:
                pipe.rpush(key, *[json.dumps(m, default=str) for m in trimmed])
            pipe.expire(key, self._ttl)
            await pipe.execute()

        logger.debug(
            "Cache repopulated",
            conversation_id=str(conversation_id),
            message_count=len(trimmed),
        )

    async def refresh_ttl(self, conversation_id: uuid.UUID) -> None:
        """Restart the expiry clock, so a conversation that is only read stays cached."""
        await self._redis.expire(self._key(conversation_id), self._ttl)

    async def invalidate(self, conversation_id: uuid.UUID) -> None:
        """Remove a conversation from the cache, so the next load reads the database."""
        await self._redis.delete(self._key(conversation_id))
        logger.debug("Cache invalidated", conversation_id=str(conversation_id))

    async def message_count(self, conversation_id: uuid.UUID) -> int:
        """Return how many messages are cached for the conversation (0 if not cached)."""
        length: int = await _awaitable(self._redis.llen(self._key(conversation_id)))
        return length
