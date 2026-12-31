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
2. Added replace_messages() to support rolling summarisation — replaces the
   full message list for a conversation with a compressed version.
3. Made the limit parameter in get_messages() explicit (was hardcoded to 50).
4. get_messages() returns the NEWEST `limit` messages (still oldest first),
   so a long conversation reloads its recent turns, not its first ones.
5. replace_messages() gives each row its own increasing time, so the order
   survives a reload.
6. Added add_turn() so a user message and its reply (and a new conversation)
   are saved together in one transaction, or not at all.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, select
from sqlalchemy.orm import selectinload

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
    ) -> list[Message]:
        """Fetch the most recent messages of a conversation, oldest first.

        Args:
            conversation_id: UUID of the conversation.
            limit: How many of the newest messages to return.  Default 50.
                Set higher for full-history exports.

        Returns:
            List of Message ORM objects, oldest first.
        """
        async with self._session_factory() as session:
            # Take the newest rows, then put them back in time order.
            stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            return list(reversed(result.scalars().all()))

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
    ) -> None:
        """Save one chat turn (usually the user message and the reply) in one transaction.

        Either every row is saved or none is, so a failure can never leave a
        question without its answer.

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
        """
        async with self._session_factory() as session, session.begin():
            if create_for_user_id is not None:
                session.add(
                    Conversation(id=conversation_id, user_id=create_for_user_id, title=title)
                )
                # Write the conversation first, so the messages' foreign key
                # always finds it.
                await session.flush()
            session.add_all(
                Message(conversation_id=conversation_id, **fields) for fields in messages
            )

    async def replace_messages(
        self,
        conversation_id: uuid.UUID,
        new_messages: list[MessageDict],
    ) -> None:
        """Replace all messages for a conversation with a new list.

        This method exists specifically to support rolling summarisation.
        When ConversationManager.summarize_if_needed() compresses old
        messages into a single summary, it calls this method to replace
        the full Postgres history with the compressed version.

        Example — before and after summarisation:
            Before: [msg1, msg2, ..., msg40, msg41, ..., msg50]  (50 rows)
            After:  [summary_msg, msg41, ..., msg50]              (11 rows)

        WARNING: This is a destructive operation.  The deleted messages
        cannot be recovered after this call.  The assumption is that their
        content is captured in the summary message.

        If you need an audit trail of every message ever sent, consider
        a soft-delete pattern (add an `is_archived` column to the Message
        table) rather than hard-deleting here.

        Args:
            conversation_id: The conversation whose messages to replace.
            new_messages: The new compressed message list to write.
        """
        async with self._session_factory() as session:
            # Delete all existing messages for this conversation
            await session.execute(delete(Message).where(Message.conversation_id == conversation_id))

            # Insert the new compressed messages. Each gets its own, slightly
            # later time: in one transaction the database clock would give
            # them all the same time, and they could reload in any order.
            base_time = datetime.now(UTC)
            for i, msg_dict in enumerate(new_messages):
                message = Message(
                    conversation_id=conversation_id,
                    role=msg_dict.get("role", "assistant"),
                    content=msg_dict.get("content", ""),
                    model_messages=msg_dict.get("model_messages"),
                    created_at=base_time + timedelta(microseconds=i),
                )
                session.add(message)

            await session.commit()

        logger.info(
            "Messages replaced after summarisation",
            conversation_id=str(conversation_id),
            new_message_count=len(new_messages),
        )
