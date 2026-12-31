"""Conversation manager — coordinates loading, persisting, windowing, and summarising
conversation history.

───────────────────────────────────────────────────────────────────────────────
WHAT THIS CLASS DOES
───────────────────────────────────────────────────────────────────────────────
ConversationManager is the single entry point for all conversation state
operations.  The services (ChatService, OrchestrateService) only talk to
this class — they never touch the cache or repo directly.

Responsibilities:
  1. LOAD    — fetch history (Redis first, Postgres fallback) and return it as
               pydantic-ai ModelMessages, ready for agent.run(message_history=...)
  2. WINDOW  — trim the loaded history to a token budget before returning it
  3. SAVE    — save_turn() writes a user message and its reply together, in one
               transaction, only after the agent has answered (write-through
               to both Redis and Postgres)
  4. SUMMARISE — compress old messages into a rolling summary when the
                  conversation gets too long to fit in the context window
  5. CREATE  — create new conversations with optional auto-generated titles
  6. LIST    — fetch a user's conversation list for display

───────────────────────────────────────────────────────────────────────────────
ARCHITECTURE — WHY TWO STORES?
───────────────────────────────────────────────────────────────────────────────
               ┌──────────────┐         ┌──────────────┐
  requests ──▶ │ SessionCache │ ──miss──▶│ConversationRepo│
               │   (Redis)    │         │  (Postgres)  │
               └──────────────┘         └──────────────┘
                fast, volatile            slow, durable

Redis is the hot path.  Active conversations are served entirely from Redis
without touching Postgres.  This matters at scale because a busy app could
have hundreds of concurrent conversations — if each turn hit Postgres, the
DB would become the bottleneck.

Postgres is the source of truth.  If Redis restarts or a key expires, the
full history is always recoverable from the database.

───────────────────────────────────────────────────────────────────────────────
LONG CONVERSATIONS: THE HISTORY LIMIT AND ROLLING SUMMARISATION
───────────────────────────────────────────────────────────────────────────────
Without a limit, passing a long conversation to an LLM is risky:
  - Past a certain length, the API call fails (context window exceeded).
  - Even before that limit, very long contexts are slower and more expensive.

This launchpad handles it in two simple steps:

1. HISTORY LIMIT. Only the newest MEMORY__HISTORY_LIMIT messages (default 50)
   are loaded and sent to the model; the Redis cache holds the same number.
   50 is just an example; change it to suit your app. Older messages are
   not deleted, they stay in the database.

2. ROLLING SUMMARY (opt-in). summarize_if_needed() folds the older messages
   into one "summary" message, so their gist is not lost. It runs when the
   live history is over a token threshold, or has more messages than the
   history limit (counted with a COUNT query, so a very long conversation is
   counted fully, not just its newest 50):

    Before:  [msg1, msg2, ..., msg40, msg41, ..., msg50]   all live
    After:   msg1 ... msg40 are marked archived (kept, never deleted)
             [summary("earlier: user asked X, we said Y..."), msg41, ..., msg50]
             is what the model sees from now on: 1 summary + last 10 messages

   Nothing is deleted: archived messages keep all their data, and
   GET /sessions/{id}/messages still shows them (with "archived": true).

How you could make it smarter later (not needed for a launchpad):
  - count real tokens with the provider's tokenizer instead of the estimate
    in token_utils.py;
  - run summarisation in a background job instead of after the reply;
  - keep a summary per topic, or search old messages (RAG over history)
    instead of one rolling summary.

Summarisation is opt-in.  You call summarize_if_needed() explicitly from
the service layer rather than having it happen automatically on load.  This
keeps the load path fast and predictable, and gives you full control over
when (and with which LLM) summarisation happens.

───────────────────────────────────────────────────────────────────────────────
HOW TO TRIGGER SUMMARISATION FROM YOUR SERVICE
───────────────────────────────────────────────────────────────────────────────
    from genai_template.memory.manager import Summarizer

    from genai_template.memory.model_messages import to_model_messages

    async def my_summarizer(messages: list[MessageDict]) -> str:
        # Use whatever LLM you prefer — a cheap/fast model is ideal
        result = await cheap_agent.run(
            "Summarise this conversation in 2-3 sentences:",
            message_history=to_model_messages(messages),
        )
        return result.output.summary  # or .answer, .text, etc.

    # In your service, after each turn:
    was_summarised = await manager.summarize_if_needed(
        conversation_id=conversation_id,
        summarizer=my_summarizer,
        threshold_tokens=4000,   # trigger when history exceeds 4k tokens
        keep_last_n=10,          # always keep the 10 most recent messages
    )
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

# ─── Type Aliases ────────────────────────────────────────────────────────────
# A summarizer is any async callable that takes a list of messages and returns
# a string summary.  This keeps ConversationManager decoupled from any specific
# LLM library — the caller decides how summarisation is performed.
#
# Example summarizer that uses a Pydantic AI agent:
#   async def summarizer(messages: list[MessageDict]) -> str:
#       result = await fast_agent.run(
#           "Summarise:", message_history=to_model_messages(messages)
#       )
#       return result.output.summary
Summarizer = Callable[[list[MessageDict]], Awaitable[str]]


class ConversationManager:
    """Manages conversation state across Redis (hot cache) and Postgres (durable store).

    Instantiate once as a singleton (wired in containers.py).  All methods
    are async-safe and can be called concurrently from multiple requests.
    """

    def __init__(
        self,
        conversation_repo: ConversationRepo,
        session_cache: SessionCache,
        default_token_budget: int = 4000,
        history_limit: int = 50,
    ) -> None:
        """Wire the manager's Postgres repo, Redis cache, token budget and history limit.

        Args:
            conversation_repo: Postgres repository for durable storage.
            session_cache: Redis cache for fast hot-path reads.
            default_token_budget: Default maximum tokens to include in
                message history returned by load().  Messages older than
                this budget are silently dropped on the way to the LLM.
                Does NOT delete them from storage — they remain in Postgres.
                Default: 4000 tokens (leaves room for the LLM response in
                an 8k-context-window model).
            history_limit: How many of the newest messages are loaded for
                the model (MEMORY__HISTORY_LIMIT). Default 50, which is just
                an example; see the module docstring.
        """
        self._repo = conversation_repo
        self._cache = session_cache
        self._default_token_budget = default_token_budget
        self._history_limit = history_limit

    # ─── Ownership ───────────────────────────────────────────────────────────
    async def ensure_owned(self, conversation_id: uuid.UUID, user_id: str) -> None:
        """Check that a conversation exists and belongs to `user_id`.

        Call this before continuing a conversation whose id came from a
        client. A conversation that belongs to someone else gets exactly the
        same error as one that doesn't exist, so a caller can't find out which
        ids are real (the same rule as the /sessions endpoints).

        Args:
            conversation_id: The conversation the client wants to continue.
            user_id: The logged-in user.

        Raises:
            ConversationNotFoundError: The conversation doesn't exist or
                belongs to another user. The API turns this into a 404.
        """
        conversation = await self._repo.get_conversation(conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise ConversationNotFoundError("Conversation not found")

    # ─── Load ────────────────────────────────────────────────────────────────
    async def load(
        self,
        conversation_id: uuid.UUID,
        max_tokens: int | None = None,
        *,
        text_only: bool = False,
    ) -> list[ModelMessage]:
        """Load conversation history, ready to pass to agent.run().

        1. Check Redis first (O(1) lookup).
        2. On cache miss, load from Postgres and repopulate Redis.
        3. Apply token windowing — trim oldest messages if the history
           would exceed max_tokens. Whole turns are kept together: the
           history never starts with a reply whose question was trimmed.
        4. Turn the saved rows into pydantic-ai ModelMessages (see
           memory/model_messages.py).

        The windowing step ensures that what you pass to agent.run() as
        message_history always fits within the LLM's context window, even
        for very long conversations.  Old messages are NOT deleted — they
        remain in Postgres and can be retrieved with get_full_history().

        Args:
            conversation_id: UUID of the conversation to load.
            max_tokens: Maximum tokens to return.  Defaults to the
                instance-level default_token_budget set at construction.
                Pass 0 or None for unlimited (not recommended for
                production, can cause context window overflows).
            text_only: Replay only the readable text of each message, not
                the saved tool calls. Use this for an agent that does not
                have the same tools, such as the router in orchestrator.py.

        Returns:
            pydantic-ai messages in chronological order (oldest first),
            trimmed to fit within max_tokens.  Ready to pass directly to
            agent.run(..., message_history=history).
        """
        budget = max_tokens if max_tokens is not None else self._default_token_budget
        rows = _apply_window(await self._load_rows(conversation_id), budget)
        return to_model_messages(rows, text_only=text_only)

    async def _load_rows(self, conversation_id: uuid.UUID) -> list[MessageDict]:
        """Get the newest live messages of a conversation: Redis first, then the database.

        At most history_limit messages, never archived ones (the summary row
        stands in for those). If Redis is down, this logs a warning and uses
        the database, so chat keeps working without the cache.
        """
        # ── Try Redis first (fast path) ──────────────────────────────────────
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
            # Keeping the cache alive longer is best-effort: the messages are
            # already read, so a failure here must not send us to the database.
            try:
                await self._cache.refresh_ttl(conversation_id)
            except Exception as exc:
                logger.warning(
                    "Redis TTL refresh failed — using the cached messages anyway",
                    conversation_id=str(conversation_id),
                    error=str(exc),
                )
            return cached

        # ── Cache miss (or Redis down) — load from Postgres ──────────────────
        logger.debug("Cache miss, loading from DB", conversation_id=str(conversation_id))
        db_messages = await self._repo.get_messages(conversation_id, limit=self._history_limit)
        messages = [_to_message_dict(msg) for msg in db_messages]

        # Repopulate Redis so the next turn is fast (best-effort).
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
        """Load the complete message history without any token windowing.

        Use this for:
        - Displaying the full conversation in a UI
        - Exporting conversation history
        - Running analytics over past messages

        Archived messages (folded into a summary) are included, so this is
        everything that was said.

        Do NOT use this as message_history for agent.run() — it could
        include thousands of tokens and overflow the context window.
        Use load() for agent calls.

        Args:
            conversation_id: UUID of the conversation.
            limit: Maximum messages to fetch from Postgres.  Default 200.

        Returns:
            Full message list, oldest first, up to `limit` messages.
        """
        db_messages = await self._repo.get_messages(
            conversation_id, limit=limit, include_archived=True
        )
        return [MessageDict(role=msg.role, content=msg.content) for msg in db_messages]

    # ─── Append ──────────────────────────────────────────────────────────────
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
        """Persist a new message to both Postgres and Redis (write-through).

        The write-through pattern keeps both stores in sync after an append.
        If the conversation is not cached, only Postgres is written and the
        next load fills the cache from it.  If Redis is unavailable, the
        Postgres write still succeeds (you just lose the cache hit on the
        next load).

        Metadata fields (tokens_in, tokens_out, cost, latency_ms) are stored
        in Postgres only — they're not cached in Redis because they're for
        analytics, not for passing to the LLM.  See the Message ORM model in
        persistence/models.py for the full schema.

        Args:
            conversation_id: The conversation to append to.
            role: Message role — "user", "assistant", "system", or "summary".
            content: The message text.
            model: LLM model name used for this response (assistant only).
            tokens_in: Prompt token count from result.usage().input_tokens.
            tokens_out: Response token count from result.usage().output_tokens.
            cost: Estimated cost in USD (tokens x per-token price).
            latency_ms: End-to-end latency for the LLM call.
            prompt_version: Which prompt template version was used.
        """
        # Persist to Postgres first (source of truth)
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

        # Update Redis cache (best-effort — don't fail the request if cache is down)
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

        Call this only after the agent has answered. Both rows (and the
        conversation itself, if it is new) are written in one database
        transaction, so a failed agent call leaves nothing behind: no
        question without an answer, and no empty conversation.

        Args:
            conversation_id: The conversation this turn belongs to.
            user_message: The user's text.
            reply: The reply as plain text (the output's to_text()).
            new_messages: result.new_messages() from the agent run. Saved so
                the next turn can replay them. Leave out when the reply has
                no single agent run behind it (e.g. fan-out); then the text
                is replayed instead.
            started_at: When the user sent the message. Defaults to now.
            create_for_user_id: Set when the conversation is new; it is
                created in the same transaction, titled from user_message.
            model: LLM model name that produced the reply.
            tokens_in: Input tokens, from result.usage().input_tokens.
            tokens_out: Output tokens, from result.usage().output_tokens.
            latency_ms: How long the agent call took.
            metadata: The chat request's "metadata". Saved on the
                conversation and merged with what an earlier turn sent (new
                keys added, repeated keys get the new value).

        The conversation's updated_at moves to this turn, so it lists first.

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

        # Set the times here rather than in the database. Both rows are saved
        # in one transaction, where the database clock would give them the
        # same time, and then the question and answer could load in the
        # wrong order.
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

        # Update the Redis cache (best-effort — the data is safe in Postgres).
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
        """Drop a conversation from the cache, ignoring a cache that is down."""
        try:
            await self._cache.invalidate(conversation_id)
        except Exception:
            logger.warning("Redis cache invalidate failed", conversation_id=str(conversation_id))

    # ─── Create ──────────────────────────────────────────────────────────────
    async def create_conversation(
        self,
        user_id: str,
        title: str | None = None,
        first_message: str | None = None,
    ) -> uuid.UUID:
        """Create a new conversation and return its UUID.

        If no explicit title is provided but a first_message is given,
        a title is auto-generated from the first 72 characters of the message.
        This gives conversations a human-readable name in the database without
        requiring an extra LLM call.

        For smarter AI-generated titles (e.g., "User asking about refund policy"),
        pass title=await generate_title_with_llm(first_message) instead.

        Args:
            user_id: The authenticated user creating this conversation.
            title: Optional explicit title.  If None and first_message is
                provided, an auto-title is generated.
            first_message: The user's first message.  Used for auto-titling
                only — it is NOT persisted here; the caller must call
                append() separately.

        Returns:
            UUID of the newly created conversation.
        """
        # Auto-generate a title from the first message if none provided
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

    # ─── List ────────────────────────────────────────────────────────────────
    async def get_user_conversations(
        self,
        user_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Fetch a list of a user's recent conversations.

        Returns lightweight conversation summaries (no messages) for use in
        conversation list UIs.  Messages are not loaded here — use load()
        when the user opens a specific conversation.

        Args:
            user_id: The user whose conversations to fetch.
            limit: Maximum number of conversations to return, newest first.

        Returns:
            List of dicts with conversation metadata:
            [
                {
                    "id": uuid,
                    "title": str | None,
                    "created_at": datetime,
                    "updated_at": datetime,
                }
            ]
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

    # ─── Summarisation ───────────────────────────────────────────────────────
    async def summarize_if_needed(
        self,
        conversation_id: uuid.UUID,
        summarizer: Summarizer | None = None,
        threshold_tokens: int = 4000,
        keep_last_n: int = 10,
    ) -> bool:
        """Fold old messages into a rolling summary if the conversation is too long.

        Safe to call after every turn: it does nothing while the conversation
        is short. Steps:

        1. Count the live (not archived) messages with a COUNT query, so the
           true length is known even past the history limit.
        2. Summarise if there are more messages than the history limit (the
           model would otherwise silently lose the oldest ones), or if they
           are over threshold_tokens.
        3. Keep the newest keep_last_n messages as they are; pass the older
           ones to summarizer() to get a short summary text.
        4. Mark the older messages archived and add the summary row (one
           transaction). Nothing is deleted.
        5. Clear the Redis cache, so the next load reads [summary, *recent]
           from the database.

        Afterwards the model sees:
            [summary_message, msg41, msg42, ..., msg50]  ← summary + recent

        Recommended: call after the reply is saved, once per turn:

            was_summarised = await manager.summarize_if_needed(
                conversation_id=conversation_id,
                summarizer=my_summarizer,
            )

        The summarizer is an async function you provide — the manager stays
        decoupled from any specific LLM.  See the module docstring for an
        example implementation.  If summarizer=None, nothing happens.

        Args:
            conversation_id: The conversation to check and possibly summarise.
            summarizer: Async callable (messages → summary_text).
                If None, summarisation is skipped.
            threshold_tokens: Token count above which summarisation is
                triggered.  Default 4000.
            keep_last_n: Number of recent messages to keep as they are.
                The rest are summarised.
                Default 10 (5 turns = 5 user + 5 assistant messages).
                Lowered to history_limit - 1 if bigger, so the summary and
                the kept messages always fit in the history window.

        Returns:
            True if summarisation was performed, False otherwise.
        """
        if summarizer is None:
            # Summariser not provided — skip silently
            # (common during development when no LLM is available)
            logger.debug(
                "summarize_if_needed called without a summarizer — skipping",
                conversation_id=str(conversation_id),
            )
            return False

        # The summary plus the kept messages must fit in the history window,
        # otherwise the summary itself would be cut off when loading.
        keep_last_n = max(0, min(keep_last_n, self._history_limit - 1))

        # ── Step 1: Count the true length (not capped at the history limit) ──
        live_count = await self._repo.count_messages(conversation_id)
        if live_count <= keep_last_n:
            return False

        # Load every live message. This is cheap: either the conversation is
        # within the history limit, or it is over it and gets summarised now.
        rows = await self._repo.get_messages(conversation_id, limit=live_count)
        messages = [_to_message_dict(m) for m in rows]

        # ── Step 2: Decide ───────────────────────────────────────────────────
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

        # ── Step 3: Split into old (to summarise) and recent (to keep) ───────
        to_summarise, to_keep = split_for_summarization(messages, keep_last_n)
        if not to_summarise:
            return False
        old_rows, kept_rows = rows[: len(to_summarise)], rows[len(to_summarise) :]

        try:
            summary_text = await summarizer(to_summarise)
        except Exception as exc:
            # Summarisation failed — log but don't crash the request.
            # The conversation continues without a summary.
            logger.error(
                "Summarisation failed",
                conversation_id=str(conversation_id),
                error=str(exc),
            )
            return False

        # ── Step 4: Archive the old messages and save the summary ────────────
        summary_message = make_summary_message(summary_text)
        # Just before the first kept message, so the summary loads first
        # (or now, if no messages are kept).
        summary_time = (
            kept_rows[0].created_at - timedelta(microseconds=1) if kept_rows else datetime.now(UTC)
        )
        await self._repo.archive_messages(
            conversation_id,
            [row.id for row in old_rows],
            summary_message,
            summary_time,
        )

        # ── Step 5: Clear the cache; the next load reads summary + recent ────
        # Not rebuilt from `messages`: a turn saved while the summariser was
        # running would be missing from that list.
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


# ─── Private Helpers ─────────────────────────────────────────────────────────
def _apply_window(messages: list[MessageDict], budget: int) -> list[MessageDict]:
    """Trim messages to the token budget (if budget > 0), keeping whole turns.

    After trimming, the history may start with a reply whose question was cut
    off. That reply is dropped too: a model reply (or tool result) with no
    question before it confuses the model, and some providers reject it. A
    leading summary message is kept.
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
    """Generate a short conversation title from the first user message.

    Truncates to max_length characters and adds ellipsis if truncated.
    This avoids needing an LLM call just to name a conversation.

    For AI-generated titles, bypass this and call your LLM directly:
        title = await llm.generate_title(first_message)

    Args:
        first_message: The user's first message in the conversation.
        max_length: Maximum title length in characters. Default: 72.

    Returns:
        The truncated title, with a trailing ellipsis if it was cut short.
    """
    stripped = first_message.strip()
    if len(stripped) <= max_length:
        return stripped
    return stripped[:max_length].rstrip() + "…"
