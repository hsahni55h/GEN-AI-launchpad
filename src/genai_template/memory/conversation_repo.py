"""Conversation repository — durable storage of conversations and messages in Postgres.

───────────────────────────────────────────────────────────────────────────────
WHY THIS FILE EXISTS
───────────────────────────────────────────────────────────────────────────────
All conversation data that needs to survive a server restart, Redis eviction,
or deployment is stored in Postgres via this repository.  It is the single
point of contact between the memory layer and the database.

The ConversationManager calls this repo — application code should never call
it directly.  This keeps the data-access logic centralised and testable.

───────────────────────────────────────────────────────────────────────────────
CHANGES FROM THE ORIGINAL
───────────────────────────────────────────────────────────────────────────────
1. Added get_conversations_for_user() so conversation lists can be displayed
   in a UI without loading all the messages.
2. Added archive_messages() to support rolling summarisation (see 7).
3. Made the limit parameter in get_messages() explicit (was hardcoded to 50).
4. get_messages() returns the NEWEST `limit` messages (still oldest first),
   so a long conversation reloads its recent turns, not its first ones.
5. Every message gets its own increasing time from Python, so the order
   survives a reload.
6. Added add_turn() so a user message and its reply (and a new conversation)
   are saved together in one transaction, or not at all.
7. Nothing is ever deleted by summarisation. archive_messages() marks the old
   messages archived=True and adds the summary row; get_messages() leaves
   archived rows out unless you ask for them (include_archived=True).
8. Saving a message also moves the conversation's updated_at forward, so
   "most recent conversation first" lists really show the latest chat first.
9. add_turn() saves the chat request's metadata on the conversation.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import selectinload

from genai_template.exceptions import ConversationNotFoundError
from genai_template.memory.token_utils import MessageDict
from genai_template.observability.logging import get_logger
from genai_template.persistence.models import Conversation, Message

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

logger = get_logger(__name__)


class ConversationRepo:
    """SQLAlchemy async repository for conversations and their messages.

    All methods open and close their own database session.  We use the
    async_sessionmaker pattern (not a session singleton) so each operation
    gets a fresh connection from the pool — safe for concurrent requests.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    # ─── Conversations ───────────────────────────────────────────────────────
    async def create_conversation(self, user_id: str, title: str | None = None) -> Conversation:
        """Create a new conversation record and return it.

        Args:
            user_id: The authenticated user creating the conversation.
            title: Optional display title.  The ConversationManager auto-
                generates one from the first message if not provided.

        Returns:
            The newly created Conversation ORM object (with ID populated).
        """
        async with self._session_factory() as session:
            conversation = Conversation(user_id=user_id, title=title)
            session.add(conversation)
            await session.commit()
            await session.refresh(conversation)
            return conversation

    async def get_conversation(self, conversation_id: uuid.UUID) -> Conversation | None:
        """Fetch a conversation by ID, including its messages (eager-loaded).

        Use this when you need both conversation metadata AND messages in one
        query.  For messages-only (more common), use get_messages() instead.

        Args:
            conversation_id: UUID of the conversation.

        Returns:
            Conversation ORM object with .messages populated, or None.
        """
        async with self._session_factory() as session:
            stmt = (
                select(Conversation)
                .where(Conversation.id == conversation_id)
                .options(selectinload(Conversation.messages))
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def get_conversations_for_user(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Conversation]:
        """Fetch a user's conversations ordered by most recently updated.

        Returns lightweight conversation objects WITHOUT messages loaded.
        This is intentional — loading all messages for a list view would
        be expensive.  Use get_messages() to load messages when the user
        opens a specific conversation.

        Args:
            user_id: The user whose conversations to fetch.
            limit: Maximum number of conversations to return.  Default 20.
            offset: How many conversations to skip first, for paging.
                Default 0. Page 2 of 20 is limit=20, offset=20.

        Returns:
            List of Conversation objects (no .messages), newest first.

        Example — list conversations for a user:
            convs = await repo.get_conversations_for_user("user-123", limit=10)
            for c in convs:
                print(c.id, c.title, c.updated_at)
        """
        async with self._session_factory() as session:
            stmt = (
                select(Conversation)
                .where(Conversation.user_id == user_id)
                # id breaks ties, so paging is stable when two times are equal.
                .order_by(Conversation.updated_at.desc(), Conversation.id)
                .limit(limit)
                .offset(offset)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def delete_conversation(self, conversation_id: uuid.UUID) -> bool:
        """Delete a conversation and all its messages (cascade delete).

        Args:
            conversation_id: UUID of the conversation to delete.

        Returns:
            True if the conversation was found and deleted, False if not found.
        """
        async with self._session_factory() as session:
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()
            if not conversation:
                return False
            await session.delete(conversation)
            await session.commit()
            return True

    # ─── Messages ────────────────────────────────────────────────────────────
    async def get_messages(
        self,
        conversation_id: uuid.UUID,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[Message]:
        """Fetch the most recent messages of a conversation, oldest first.

        Args:
            conversation_id: UUID of the conversation.
            limit: How many of the newest messages to return.  Default 50
                (the app passes MEMORY__HISTORY_LIMIT).
            include_archived: False (default) gives what the model should see:
                the live messages, including any summary row. True also gives
                the messages that were folded into a summary (archived), for
                showing the full history to a person.

        Returns:
            List of Message ORM objects, oldest first.
        """
        async with self._session_factory() as session:
            # Take the newest rows, then put them back in time order.
            stmt = select(Message).where(Message.conversation_id == conversation_id)
            if not include_archived:
                stmt = stmt.where(Message.archived.is_(False))
            stmt = stmt.order_by(Message.created_at.desc()).limit(limit)
            result = await session.execute(stmt)
            return list(reversed(result.scalars().all()))

    async def count_messages(self, conversation_id: uuid.UUID) -> int:
        """Count the live (not archived) messages of a conversation.

        This is a COUNT query, so it gives the true length even when the
        conversation is much longer than the history limit that
        get_messages() loads.

        Args:
            conversation_id: UUID of the conversation.

        Returns:
            How many messages the conversation has, not counting archived ones.
        """
        async with self._session_factory() as session:
            stmt = (
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == conversation_id, Message.archived.is_(False))
            )
            return int((await session.execute(stmt)).scalar_one())

    async def add_message(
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
        tool_calls: dict | None = None,  # type: ignore[type-arg]
        tool_results: dict | None = None,  # type: ignore[type-arg]
    ) -> Message:
        """Persist a single message to the conversation.

        Args:
            conversation_id: The conversation this message belongs to.
            role: "user", "assistant", "system", or "summary".
            content: The message text.
            model: LLM model name (assistant messages only).
            tokens_in: Input token count from result.usage().input_tokens.
            tokens_out: Output token count from result.usage().output_tokens.
            cost: Estimated cost in USD (populate if you have per-token pricing).
            latency_ms: End-to-end latency of the LLM call in milliseconds.
            prompt_version: Prompt template version used (for A/B testing).
            tool_calls: Serialised tool call payloads (for debugging).
            tool_results: Serialised tool result payloads (for debugging).

        The conversation's updated_at is moved to this message's time.

        Returns:
            The newly created Message ORM object.
        """
        async with self._session_factory() as session:
            message = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                model=model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost=cost,
                latency_ms=latency_ms,
                prompt_version=prompt_version,
                tool_calls=tool_calls,
                tool_results=tool_results,
            )
            session.add(message)
            await session.flush()
            await _touch_conversation(session, conversation_id, message.created_at)
            await session.commit()
            await session.refresh(message)
            return message

    async def add_turn(
        self,
        conversation_id: uuid.UUID,
        messages: list[dict[str, Any]],
        *,
        create_for_user_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Save one chat turn (usually the user message and the reply) in one transaction.

        Either every row is saved or none is, so a failure can never leave a
        question without its answer. The conversation's updated_at moves to
        the time of the newest message, so it lists first in
        get_conversations_for_user().

        Args:
            conversation_id: The conversation the messages belong to.
            messages: One dict per message, with the same names as the
                Message columns, e.g.
                {"role": "user", "content": "Hi", "model_messages": [...]}.
            create_for_user_id: Set this when the conversation is new. The
                conversation row is then created in the same transaction,
                so a failed first turn leaves no empty conversation behind.
            title: Title for the new conversation (only used with
                create_for_user_id).
            metadata: Extra key-value data for the conversation (the chat
                request's "metadata"). It is merged into what is already
                saved: new keys are added, a key sent again gets the new
                value, and keys that are not sent are kept. None changes
                nothing.

        Raises:
            ConversationNotFoundError: The conversation does not exist (and
                create_for_user_id was not given).
        """
        async with self._session_factory() as session, session.begin():
            if create_for_user_id is not None:
                session.add(
                    Conversation(id=conversation_id, user_id=create_for_user_id, title=title)
                )
                # Write the conversation first, so the messages' foreign key
                # always finds it.
                await session.flush()
            rows = [Message(conversation_id=conversation_id, **fields) for fields in messages]
            session.add_all(rows)
            await session.flush()
            newest = max((row.created_at for row in rows), default=datetime.now(UTC))
            await _touch_conversation(session, conversation_id, newest, metadata)

    async def archive_messages(
        self,
        conversation_id: uuid.UUID,
        message_ids: list[uuid.UUID],
        summary: MessageDict,
        summary_time: datetime,
    ) -> None:
        """Mark messages as archived and add the summary that replaces them.

        This supports rolling summarisation (see summarize_if_needed() in
        memory/manager.py). Nothing is deleted: the old messages keep all
        their data (times, tokens, cost, tool calls) and stay in the table
        with archived=True. Only the summary row and the recent messages are
        sent to the model from then on.

        Example — before and after summarisation:
            Before: [msg1, ..., msg40, msg41, ..., msg50]       (50 live rows)
            After:  [msg1, ..., msg40]                           archived
                    [summary, msg41, ..., msg50]                 live

        Both changes happen in one transaction, so the model never sees the
        old messages and the summary at the same time.

        Args:
            conversation_id: The conversation being summarised.
            message_ids: IDs of the messages the summary replaces.
            summary: The summary message (role "summary" and its text).
            summary_time: The time to save the summary with. Pick a time just
                before the first message that is kept, so the summary loads
                in front of the recent messages.
        """
        async with self._session_factory() as session, session.begin():
            await session.execute(
                update(Message)
                .where(Message.conversation_id == conversation_id, Message.id.in_(message_ids))
                .values(archived=True)
            )
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role=summary.get("role", "summary"),
                    content=summary.get("content", ""),
                    created_at=summary_time,
                )
            )

        logger.info(
            "Messages archived after summarisation",
            conversation_id=str(conversation_id),
            archived_count=len(message_ids),
        )


async def _touch_conversation(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    at: datetime,
    metadata: dict[str, object] | None = None,
) -> None:
    """Move a conversation's updated_at to `at` and merge in new metadata.

    Called inside the transaction that saves new messages. The time is never
    moved backwards. Raises ConversationNotFoundError if the conversation is
    missing.
    """
    # populate_existing: read the row fresh, also when it was created earlier in
    # this same transaction (its database defaults are not loaded yet).
    conversation = await session.get(Conversation, conversation_id, populate_existing=True)
    if conversation is None:
        raise ConversationNotFoundError("Conversation not found")
    current = conversation.updated_at
    if current is None or _as_utc(at) > _as_utc(current):
        conversation.updated_at = at
    if metadata:
        # Assign a new dict: SQLAlchemy does not notice changes made inside
        # the old one.
        conversation.metadata_ = {**(conversation.metadata_ or {}), **metadata}


def _as_utc(value: datetime) -> datetime:
    """Treat a time without a timezone (SQLite gives those back) as UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
