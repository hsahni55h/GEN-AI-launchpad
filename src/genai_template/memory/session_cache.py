"""Redis-backed session cache for fast hot-path reads.

───────────────────────────────────────────────────────────────────────────────
WHY THIS FILE EXISTS
───────────────────────────────────────────────────────────────────────────────
Every chat turn requires loading the conversation history so the agent has
context about what was said before.  Loading from Postgres on every turn
would work but is unnecessary — conversations that are actively in-flight
only need a fast, short-lived store.

Redis fills this role: it keeps the recent messages for active conversations
in memory so the hot path (active conversation, same Redis instance) never
touches the database.  If Redis is cold (cache miss, restart, TTL expired),
we fall back to Postgres transparently.  See ConversationManager.load() for
the fallback logic.

───────────────────────────────────────────────────────────────────────────────
WHY WE USE REDIS LISTS
───────────────────────────────────────────────────────────────────────────────
The original implementation stored all messages as a single JSON blob:

    PREVIOUS (inefficient):
        get_messages()   → GET key → json.loads(all_messages)
        append_message() → GET key → json.loads → append → json.dumps → SET key

    This is O(n) for every append — reading and rewriting ALL messages
    just to add one.  For a 50-message conversation, each new message meant
    deserialising and re-serialising 50 message objects.

We now use a Redis List, where each message is one element:

    CURRENT (efficient):
        get_messages()   → LRANGE key 0 -1   → O(n) but unavoidable for a read
        append_message() → RPUSHX key msg
                           LTRIM key -max -1  → O(1) per append
                           EXPIRE key ttl

    RPUSHX appends to the right end of the list in O(1), but only if the
    list already exists (a missing list is filled from the database on the
    next load, never started with just the newest messages).
    LTRIM removes elements outside the window in O(n_removed).  Since we
    trim to keep the last N messages, it only removes the single oldest
    message once the list is full — effectively O(1) in steady state.

───────────────────────────────────────────────────────────────────────────────
REDIS KEY SCHEMA
───────────────────────────────────────────────────────────────────────────────
    session:{conversation_uuid}  →  Redis List of JSON strings
    Each element:  '{"role": "user", "content": "..."}'

    TTL: configured via settings.redis.session_ttl_seconds (default 30 min)
    Max size: configured via settings.memory.history_limit (MEMORY__HISTORY_LIMIT, default 50)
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

    redis-py shares its type hints between the normal and the async client,
    so each command is typed as "a value or an awaitable". With the async
    client it is always an awaitable. This only changes the type mypy sees;
    nothing happens at runtime.
    """
    return cast(Awaitable[T], result)


class SessionCache:
    """Redis cache for active conversation sessions.

    Uses a Redis List per conversation.  Each list element is one message
    serialised as a JSON string.  This allows O(1) appends via RPUSH and
    cheap TTL management via EXPIRE.

    Thread-safety: Redis commands are atomic, so concurrent appends from
    multiple async tasks are safe without additional locking.
    """

    def __init__(
        self,
        redis_client: Redis,
        ttl_seconds: int = 1800,
        max_messages: int = 50,
    ) -> None:
        """Configure the cache's Redis client, TTL, and message-count limits.

        Args:
            redis_client: Async Redis client (from redis.asyncio).
            ttl_seconds: How long an idle session stays in Redis before
                expiry.  The TTL is refreshed on every read and write, so
                active conversations never expire mid-session.
                Default: 1800 seconds (30 minutes).
            max_messages: Maximum number of messages kept in the cache.
                When this limit is reached, the oldest message is evicted
                automatically on each new append.  The full history remains
                in Postgres.
                Default: 50 messages.
        """
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    # ─── Key Helpers ─────────────────────────────────────────────────────────
    def _key(self, conversation_id: uuid.UUID) -> str:
        """Return the Redis key for a conversation's message list."""
        return f"{_KEY_PREFIX}{conversation_id}"

    # ─── Read ────────────────────────────────────────────────────────────────
    async def get_messages(self, conversation_id: uuid.UUID) -> list[MessageDict] | None:
        """Retrieve cached messages for a conversation.

        Returns None (not an empty list) on a cache miss so callers can
        distinguish "conversation not cached" from "conversation has no
        messages yet".

        Args:
            conversation_id: The conversation to look up.

        Returns:
            List of message dicts in chronological order (oldest first),
            or None if the conversation is not in cache.
        """
        key = self._key(conversation_id)

        # LRANGE returns all elements from index 0 to -1 (end of list).
        # Returns an empty list if the key doesn't exist — we need to
        # differentiate between "key not present" and "key with 0 messages",
        # so we check key existence separately.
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
        """Return a typed Session object for a cached conversation.

        Use this when you need the full session metadata (token estimates,
        last_active timestamp) rather than just the raw message list.

        Returns None if the conversation is not in the cache.
        """
        messages = await self.get_messages(conversation_id)
        if messages is None:
            return None

        return Session(
            conversation_id=conversation_id,
            user_id="",  # User ID is not stored in cache; load from DB if needed
            messages=messages,
        )

    # ─── Write ───────────────────────────────────────────────────────────────
    async def append_message(
        self,
        conversation_id: uuid.UUID,
        message: MessageDict,
    ) -> None:
        """Append a single message to the cached session, if it is cached.

        Uses RPUSHX to add the message to the end of the Redis List (O(1)),
        then LTRIM to enforce the max_messages window, then EXPIRE to
        refresh the session TTL.

        If the conversation is not in the cache (never loaded, expired, or
        Redis was down when it was loaded), nothing is written. A new list
        here would hold only the newest messages, and the next load would
        take it as the whole history. Instead, the next load misses and
        reads the full history from the database.

        Args:
            conversation_id: The conversation to append to.
            message: Message dict with at least "role" and "content".
        """
        key = self._key(conversation_id)

        # Serialise the message to a JSON string (one list element)
        serialised = json.dumps(message, default=str)

        # RPUSHX: append to the right end of the list, only if it exists.
        length: int = await _awaitable(self._redis.rpushx(key, serialised))
        if length == 0:
            logger.debug("Not cached, append skipped", conversation_id=str(conversation_id))
            return

        # LTRIM: keep only the last max_messages elements.
        # Once the list is at capacity (max_messages), each new RPUSH is
        # followed by a LTRIM that removes exactly the oldest element — O(1).
        await _awaitable(self._redis.ltrim(key, -self._max_messages, -1))

        # EXPIRE: refresh the TTL so active sessions never expire mid-use.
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
        """Replace all cached messages for a conversation.

        Used when repopulating the cache from Postgres (cache miss path)
        or after summarization (the summary replaces several old messages).

        Performs an atomic replacement: deletes the old list and pushes
        all new messages in a pipeline so no partial state is visible.

        Args:
            conversation_id: The conversation to replace.
            messages: The new message list (will be trimmed to max_messages).
        """
        key = self._key(conversation_id)

        # Trim to max size before writing (don't cache more than we need)
        trimmed = messages[-self._max_messages :]

        # Use a pipeline for atomicity: DEL + RPUSH happens as one unit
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

    # ─── TTL Management ──────────────────────────────────────────────────────
    async def refresh_ttl(self, conversation_id: uuid.UUID) -> None:
        """Refresh the TTL on an active session without changing its content.

        Call this on cache hits so conversations that are being read but not
        written to don't expire during a long read-heavy session.
        """
        await self._redis.expire(self._key(conversation_id), self._ttl)

    async def invalidate(self, conversation_id: uuid.UUID) -> None:
        """Remove a conversation from the cache entirely.

        Call this after a conversation is deleted from Postgres, or when
        you want to force a fresh load from the database on the next request.
        """
        await self._redis.delete(self._key(conversation_id))
        logger.debug("Cache invalidated", conversation_id=str(conversation_id))

    async def message_count(self, conversation_id: uuid.UUID) -> int:
        """Return the number of messages currently in the cache for a conversation.

        Returns 0 if the conversation is not cached.
        Useful for monitoring and deciding when to trigger summarization.
        """
        length: int = await _awaitable(self._redis.llen(self._key(conversation_id)))
        return length
