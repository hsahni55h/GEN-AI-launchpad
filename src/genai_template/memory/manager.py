"""ConversationManager: load, save and summarise chat history.

What it is:
    The one class the services (ChatService, OrchestrateService) use for
    conversation memory. It loads earlier messages so the LLM knows what was
    said, saves each new turn, and can fold old messages into a short summary.
    It keeps recent messages in Redis (a fast in-memory cache) and everything
    in Postgres (the database that is the source of truth). If Redis is down,
    it falls back to the database, so chat keeps working.

When to use it:
    Any time an agent needs earlier messages of a conversation, or a finished
    turn must be saved. Don't call ConversationRepo or SessionCache directly.

How to use it:
    The app builds one instance in containers.py.

        history = await manager.load(conversation_id)
        result = await agent.run(message, message_history=history)
        await manager.save_turn(conversation_id, user_message=message,
                                reply=result.output.to_text(),
                                new_messages=result.new_messages())

How to change it:
    - MEMORY__HISTORY_LIMIT (default 50) sets how many of the newest messages
      are loaded. Older ones stay in the database.
    - To keep long chats short, call summarize_if_needed() after each turn
      with your own summarizer (see Summarizer below and the commented-out
      example in services/chat_service.py). Nothing is deleted: old messages
      are marked archived and replaced by one summary message.
    - For exact token counts, change estimate_tokens() in token_utils.py.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from genai_template.exceptions import ConversationNotFoundError
from genai_template.memory.conversation_repo import ConversationRepo
from genai_template.memory.model_messages import (
    dump_model_messages,
    split_turn,
    to_model_messages,
)
from genai_template.memory.session_cache import SessionCache
from genai_template.memory.token_utils import (
    SUMMARY_ROLE,
    MessageDict,
    estimate_messages_tokens,
    make_summary_message,
    split_for_summarization,
    window_to_token_budget,
)
from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage

    from genai_template.persistence.models import Message

logger = get_logger(__name__)

# A summarizer is any async function you write that turns a list of messages
# into a short summary text. You pick the LLM (a cheap, fast one is fine):
#
#   async def summarizer(messages: list[MessageDict]) -> str:
#       result = await fast_agent.run(
#           "Summarise this conversation in 2-3 sentences.",
#           message_history=to_model_messages(messages),
#       )
#       return result.output.answer
Summarizer = Callable[[list[MessageDict]], Awaitable[str]]


class ConversationManager:
    """Load and save conversations, using Redis as a cache and Postgres as the store.

    One instance is shared by the whole app (built in containers.py). It is
    safe to call from many requests at the same time.
    """

    def __init__(
        self,
        conversation_repo: ConversationRepo,
        session_cache: SessionCache,
        default_token_budget: int = 4000,
        history_limit: int = 50,
    ) -> None:
        """Keep the database repo, the cache and the size limits.

        Args:
            conversation_repo: Saves and reads conversations in Postgres.
            session_cache: Keeps recent messages in Redis.
            default_token_budget: The most tokens (a token is a piece of a
                word; LLMs count and charge by tokens) that load() returns.
                Older messages are left out of what the LLM sees, but stay
                saved.
            history_limit: How many of the newest messages load() reads
                (MEMORY__HISTORY_LIMIT).
        """
        self._repo = conversation_repo
        self._cache = session_cache
        self._default_token_budget = default_token_budget
        self._history_limit = history_limit

    async def ensure_owned(self, conversation_id: uuid.UUID, user_id: str) -> None:
        """Check that the conversation exists and belongs to `user_id`.

        Call this before continuing a conversation whose id came from the
        client. Someone else's conversation gets the same error as a missing
        one, so callers can't guess which ids exist.

        Raises:
            ConversationNotFoundError: Missing or owned by another user. The
                API turns this into a 404.
        """
        conversation = await self._repo.get_conversation(conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise ConversationNotFoundError("Conversation not found")

    async def load(
        self,
        conversation_id: uuid.UUID,
        max_tokens: int | None = None,
        *,
        text_only: bool = False,
    ) -> list[ModelMessage]:
        """Return the conversation's recent history, ready for agent.run().

        Reads from Redis, or from Postgres if the cache is empty. Then drops
        the oldest messages until the rest fit in `max_tokens`, so the
        history always fits in the LLM's context window (the most text it
        can read at once). Dropped messages stay saved.

        Args:
            conversation_id: The conversation to load.
            max_tokens: Token limit. None uses default_token_budget; 0 means
                no limit (risky for long chats).
            text_only: Replay only the text of each message, without saved
                tool calls. Use this for an agent with different tools, such
                as the router in orchestrator.py.

        Returns:
            pydantic-ai messages, oldest first.

        Example:
            history = await manager.load(conversation_id)
            result = await agent.run(message, message_history=history)
        """
        budget = max_tokens if max_tokens is not None else self._default_token_budget
        rows = _apply_window(await self._load_rows(conversation_id), budget)
        return to_model_messages(rows, text_only=text_only)

    async def _load_rows(self, conversation_id: uuid.UUID) -> list[MessageDict]:
        """Return the newest non-archived messages, from Redis or else the database.

        Returns at most history_limit messages. If Redis fails, log a warning
        and use the database, so chat keeps working without the cache.
        """
        cached: list[MessageDict] | None = None
        try:
            cached = await self._cache.get_messages(conversation_id)
        except Exception as exc:
            logger.warning(
                "Redis cache read failed — loading from Postgres",
                conversation_id=str(conversation_id),
                error=str(exc),
            )
        if cached is not None:
            logger.debug("Cache hit", conversation_id=str(conversation_id))
            # The messages are already read, so a failure to extend the
            # cache's lifetime is only logged.
            try:
                await self._cache.refresh_ttl(conversation_id)
            except Exception as exc:
                logger.warning(
                    "Redis TTL refresh failed — using the cached messages anyway",
                    conversation_id=str(conversation_id),
                    error=str(exc),
                )
            return cached

        logger.debug("Cache miss, loading from DB", conversation_id=str(conversation_id))
        db_messages = await self._repo.get_messages(conversation_id, limit=self._history_limit)
        messages = [_to_message_dict(msg) for msg in db_messages]

        # Fill the cache so the next turn is fast. A failure is only logged.
        if messages:
            try:
                await self._cache.set_messages(conversation_id, messages)
            except Exception as exc:
                logger.warning(
                    "Redis cache write failed — data is safe in Postgres",
                    conversation_id=str(conversation_id),
                    error=str(exc),
                )

        return messages

    async def get_full_history(
        self, conversation_id: uuid.UUID, limit: int = 200
    ) -> list[MessageDict]:
        """Return up to `limit` of the newest messages, oldest first, with no token limit.

        Includes archived messages (ones folded into a summary). Use it to
        show or export a conversation, not as history for agent.run(): it can
        be too long for the LLM. Use load() for that.
        """
        db_messages = await self._repo.get_messages(
            conversation_id, limit=limit, include_archived=True
        )
        return [MessageDict(role=msg.role, content=msg.content) for msg in db_messages]

    async def append(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        *,
        model: str | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        cost: float | None = None,
        latency_ms: int | None = None,
        prompt_version: str | None = None,
    ) -> None:
        """Save one message to Postgres, then add it to the Redis cache.

        For a normal chat turn use save_turn() instead, which saves the
        question and the reply together. If Redis fails, the message is still
        saved. The usage fields (model, tokens, cost, latency, prompt
        version) are saved in Postgres only; they are for reporting, not for
        the LLM.

        Args:
            conversation_id: The conversation to add to.
            role: "user", "assistant", "system" or "summary".
            content: The message text.
            model: The LLM that wrote the reply.
            tokens_in: Input tokens, from result.usage().input_tokens.
            tokens_out: Output tokens, from result.usage().output_tokens.
            cost: Estimated cost in USD.
            latency_ms: How long the LLM call took.
            prompt_version: Which version of the prompt was used.
        """
        # Postgres first: it is the source of truth.
        await self._repo.add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency_ms,
            prompt_version=prompt_version,
        )

        # A cache failure must not fail the request; the data is already saved.
        try:
            await self._cache.append_message(
                conversation_id,
                MessageDict(role=role, content=content),
            )
        except Exception as exc:
            logger.warning(
                "Redis cache append failed — data is safe in Postgres",
                conversation_id=str(conversation_id),
                error=str(exc),
            )

    async def save_turn(
        self,
        conversation_id: uuid.UUID,
        *,
        user_message: str,
        reply: str,
        new_messages: list[ModelMessage] | None = None,
        started_at: datetime | None = None,
        create_for_user_id: str | None = None,
        model: str | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        latency_ms: int | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Save a finished turn: the user's message and the reply, together.

        Call this only after the agent has answered. Both messages (and the
        conversation, if it is new) are saved in one database transaction,
        so a failed agent call leaves no question without an answer and no
        empty conversation. The conversation then lists first for the user.

        Args:
            conversation_id: The conversation this turn belongs to.
            user_message: The user's text.
            reply: The reply as plain text (the output's to_text()).
            new_messages: result.new_messages() from the agent run, saved so
                the next turn can replay tool calls exactly. Leave out when
                no single agent run made the reply (e.g. fan-out); then only
                the text is replayed.
            started_at: When the user sent the message. Defaults to now.
            create_for_user_id: Set when the conversation is new. It is then
                created too, titled from user_message.
            model: The LLM that wrote the reply.
            tokens_in: Input tokens, from result.usage().input_tokens.
            tokens_out: Output tokens, from result.usage().output_tokens.
            latency_ms: How long the agent call took.
            metadata: The chat request's "metadata". Merged into what earlier
                turns saved; a repeated key gets the new value.

        Example:
            result = await agent.run(message, deps=deps, message_history=history)
            await manager.save_turn(
                conversation_id,
                user_message=message,
                reply=result.output.to_text(),
                new_messages=result.new_messages(),
            )
        """
        user_row = MessageDict(role="user", content=user_message)
        reply_row = MessageDict(role="assistant", content=reply)
        if new_messages:
            user_part, reply_part = split_turn(new_messages)
            user_row["model_messages"] = dump_model_messages(user_part)
            reply_row["model_messages"] = dump_model_messages(reply_part)

        # Set the times here, not in the database: inside one transaction the
        # database would give both rows the same time, and the question and
        # answer could then load in the wrong order.
        asked_at = started_at or datetime.now(UTC)
        answered_at = max(datetime.now(UTC), asked_at + timedelta(microseconds=1))

        await self._repo.add_turn(
            conversation_id,
            [
                {**user_row, "created_at": asked_at},
                {
                    **reply_row,
                    "created_at": answered_at,
                    "model": model,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "latency_ms": latency_ms,
                },
            ],
            create_for_user_id=create_for_user_id,
            title=_auto_title(user_message) if create_for_user_id is not None else None,
            metadata=metadata,
        )
        if create_for_user_id is not None:
            logger.info(
                "Conversation created",
                conversation_id=str(conversation_id),
                user_id=create_for_user_id,
            )

        # A cache failure must not fail the request; the data is already saved.
        try:
            await self._cache.append_message(conversation_id, user_row)
            await self._cache.append_message(conversation_id, reply_row)
        except Exception as exc:
            logger.warning(
                "Redis cache append failed — data is safe in Postgres",
                conversation_id=str(conversation_id),
                error=str(exc),
            )
            # A half-updated cache would replay a question without its answer.
            await self._invalidate_cache_quietly(conversation_id)

    async def _invalidate_cache_quietly(self, conversation_id: uuid.UUID) -> None:
        """Remove a conversation from the cache; if Redis is down, only log it."""
        try:
            await self._cache.invalidate(conversation_id)
        except Exception:
            logger.warning("Redis cache invalidate failed", conversation_id=str(conversation_id))

    async def create_conversation(
        self,
        user_id: str,
        title: str | None = None,
        first_message: str | None = None,
    ) -> uuid.UUID:
        """Create an empty conversation and return its id.

        save_turn() can create the conversation together with its first
        turn, which is usually better. Use this when you need the id first.

        Args:
            user_id: The user who owns the conversation.
            title: The title to show. If None, the first 72 characters of
                `first_message` are used. To have an LLM write the title,
                pass its result here.
            first_message: Only used to make the title; it is not saved.
        """
        resolved_title = title
        if resolved_title is None and first_message:
            resolved_title = _auto_title(first_message)

        conversation = await self._repo.create_conversation(user_id, resolved_title)
        logger.info(
            "Conversation created",
            conversation_id=str(conversation.id),
            user_id=user_id,
            title=resolved_title,
        )
        return conversation.id

    async def get_user_conversations(
        self,
        user_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return the user's most recently used conversations, without their messages.

        Each item has "id", "title", "created_at" and "updated_at". Use it
        for a conversation list; load the messages only when one is opened.
        """
        conversations = await self._repo.get_conversations_for_user(user_id=user_id, limit=limit)
        return [
            {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
            }
            for conv in conversations
        ]

    async def summarize_if_needed(
        self,
        conversation_id: uuid.UUID,
        summarizer: Summarizer | None = None,
        threshold_tokens: int = 4000,
        keep_last_n: int = 10,
    ) -> bool:
        """Fold old messages into one summary message when the conversation gets long.

        Safe to call after every turn; it does nothing while the chat is
        short. It runs when the conversation has more messages than
        history_limit, or more than `threshold_tokens`. Then the newest
        `keep_last_n` messages stay as they are, the older ones go to your
        summarizer, and they are marked archived (kept, never deleted). From
        then on the LLM sees: [summary, newest messages...].

        Args:
            conversation_id: The conversation to check.
            summarizer: Your async function that turns messages into a short
                text (see Summarizer). If None, nothing happens.
            threshold_tokens: Summarise above this many tokens.
            keep_last_n: How many recent messages to keep as they are.
                Lowered to history_limit - 1 if bigger, so the summary and
                the kept messages always fit in what load() reads.

        Returns:
            True if a summary was made.

        Example:
            await manager.save_turn(...)
            await manager.summarize_if_needed(conversation_id, my_summarizer)
        """
        if summarizer is None:
            logger.debug(
                "summarize_if_needed called without a summarizer — skipping",
                conversation_id=str(conversation_id),
            )
            return False

        # The summary plus the kept messages must fit in the history window,
        # otherwise the summary itself would be cut off when loading.
        keep_last_n = max(0, min(keep_last_n, self._history_limit - 1))

        # Count in the database: the cache holds at most history_limit
        # messages, so it can't tell how long the conversation really is.
        live_count = await self._repo.count_messages(conversation_id)
        if live_count <= keep_last_n:
            return False

        # Load every live message. This is cheap: either the conversation is
        # within the history limit, or it is over it and gets summarised now.
        rows = await self._repo.get_messages(conversation_id, limit=live_count)
        messages = [_to_message_dict(m) for m in rows]

        total_tokens = estimate_messages_tokens(messages)
        over_limit = live_count > self._history_limit
        if total_tokens <= threshold_tokens and not over_limit:
            logger.debug(
                "Conversation short enough — no summarisation needed",
                conversation_id=str(conversation_id),
                total_tokens=total_tokens,
                threshold=threshold_tokens,
                message_count=live_count,
            )
            return False

        logger.info(
            "Conversation too long — summarising",
            conversation_id=str(conversation_id),
            total_tokens=total_tokens,
            threshold=threshold_tokens,
            message_count=live_count,
            history_limit=self._history_limit,
            keep_last_n=keep_last_n,
        )

        to_summarise, to_keep = split_for_summarization(messages, keep_last_n)
        if not to_summarise:
            return False
        old_rows, kept_rows = rows[: len(to_summarise)], rows[len(to_summarise) :]

        try:
            summary_text = await summarizer(to_summarise)
        except Exception as exc:
            # Don't fail the request; the chat just goes on without a summary.
            logger.error(
                "Summarisation failed",
                conversation_id=str(conversation_id),
                error=str(exc),
            )
            return False

        summary_message = make_summary_message(summary_text)
        # Date the summary just before the first kept message, so it loads
        # first (or now, if no messages are kept).
        summary_time = (
            kept_rows[0].created_at - timedelta(microseconds=1) if kept_rows else datetime.now(UTC)
        )
        await self._repo.archive_messages(
            conversation_id,
            [row.id for row in old_rows],
            summary_message,
            summary_time,
        )

        # Clear the cache instead of rebuilding it from `messages`: a turn
        # saved while the summarizer was running would be missing from it.
        await self._invalidate_cache_quietly(conversation_id)

        logger.info(
            "Summarisation complete",
            conversation_id=str(conversation_id),
            archived_count=len(old_rows),
            live_message_count=len(to_keep) + 1,
            tokens_before=total_tokens,
            tokens_after=estimate_messages_tokens([summary_message, *to_keep]),
        )

        return True


def _apply_window(messages: list[MessageDict], budget: int) -> list[MessageDict]:
    """Trim messages to the token budget (if budget > 0), keeping whole turns.

    If trimming cut off a question, its reply is dropped too: a reply with no
    question before it confuses the model, and some providers reject it. A
    leading summary message is always kept.
    """
    if budget > 0:
        messages = window_to_token_budget(messages, max_tokens=budget)
    start = 1 if messages and messages[0].get("role") == SUMMARY_ROLE else 0
    end = start
    while end < len(messages) and messages[end].get("role") == "assistant":
        end += 1
    return messages[:start] + messages[end:]


def _to_message_dict(message: Message) -> MessageDict:
    """Turn a saved Message row into a MessageDict (with its model messages, if any)."""
    row = MessageDict(role=message.role, content=message.content)
    if message.model_messages:
        row["model_messages"] = message.model_messages
    return row


def _auto_title(first_message: str, max_length: int = 72) -> str:
    """Make a title from the first message: its first `max_length` characters, plus "…" if cut."""
    stripped = first_message.strip()
    if len(stripped) <= max_length:
        return stripped
    return stripped[:max_length].rstrip() + "…"
