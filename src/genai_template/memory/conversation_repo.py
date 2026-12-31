"""Save and read conversations and their messages in Postgres.

ConversationRepo is the only code in the memory folder that talks to the
database. ConversationManager uses it; other code should go through the
manager. Old messages are never deleted by summarising: they are marked
archived and left out of get_messages() unless you ask for them. To use
another database, keep the same methods and swap this class in containers.py.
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
    """Read and write conversations and messages with SQLAlchemy (async).

    Each method opens its own short database session, so many requests can
    use one instance at the same time.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        """Keep the factory that opens a new database session per call."""
        self._session_factory = session_factory

    async def create_conversation(self, user_id: str, title: str | None = None) -> Conversation:
        """Create a conversation for `user_id` and return it (with its new id)."""
        async with self._session_factory() as session:
            conversation = Conversation(user_id=user_id, title=title)
            session.add(conversation)
            await session.commit()
            await session.refresh(conversation)
            return conversation

    async def get_conversation(self, conversation_id: uuid.UUID) -> Conversation | None:
        """Return the conversation with all its messages, or None if it doesn't exist.

        To read only messages, get_messages() is usually the better choice.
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
        """Return a user's conversations, most recently used first, without messages.

        Messages are not loaded, so a list page stays cheap. For paging, page
        2 of 20 is limit=20, offset=20.

        Example:
            convs = await repo.get_conversations_for_user("user-123", limit=10)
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
        """Delete a conversation and all its messages. Return False if it didn't exist."""
        async with self._session_factory() as session:
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()
            if not conversation:
                return False
            await session.delete(conversation)
            await session.commit()
            return True

    async def get_messages(
        self,
        conversation_id: uuid.UUID,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[Message]:
        """Return the newest `limit` messages of a conversation, oldest first.

        Args:
            conversation_id: The conversation to read.
            limit: How many of the newest messages to return (the app passes
                MEMORY__HISTORY_LIMIT).
            include_archived: False gives what the model should see: live
                messages, including any summary. True also returns messages
                that were folded into a summary, for showing to a person.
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
        """Return how many non-archived messages the conversation has.

        Counts in the database, so the number is right even when the
        conversation is longer than what get_messages() loads.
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
        tool_calls: dict[str, object] | None = None,
        tool_results: dict[str, object] | None = None,
    ) -> Message:
        """Save one message and return it. The conversation's updated_at moves to its time.

        Args:
            conversation_id: The conversation the message belongs to.
            role: "user", "assistant", "system" or "summary".
            content: The message text.
            model: The LLM that wrote the reply.
            tokens_in: Input tokens, from result.usage().input_tokens.
            tokens_out: Output tokens, from result.usage().output_tokens.
            cost: Estimated cost in USD.
            latency_ms: How long the LLM call took.
            prompt_version: Which version of the prompt was used.
            tool_calls: Tool calls as JSON, for debugging.
            tool_results: Tool results as JSON, for debugging.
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
        """Save one chat turn (usually the question and the reply) in one transaction.

        Either every message is saved or none is, so a failure never leaves a
        question without its answer. The conversation's updated_at moves to
        the newest message, so it lists first.

        Args:
            conversation_id: The conversation the messages belong to.
            messages: One dict per message, keyed by Message column names,
                e.g. {"role": "user", "content": "Hi", "model_messages": [...]}.
            create_for_user_id: Set when the conversation is new. It is then
                created in the same transaction, so a failed first turn
                leaves no empty conversation.
            title: Title for the new conversation.
            metadata: Extra key-value data from the chat request. Merged into
                what is saved: new keys are added, repeated keys get the new
                value, other keys are kept.

        Raises:
            ConversationNotFoundError: The conversation doesn't exist and
                create_for_user_id was not given.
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
        """Mark messages archived and add the summary that replaces them, in one transaction.

        Used by ConversationManager.summarize_if_needed(). Nothing is
        deleted; archived messages keep all their data. For example:

            Before: msg1 ... msg50                    all live
            After:  msg1 ... msg40                    archived
                    summary, msg41 ... msg50          live

        Args:
            conversation_id: The conversation being summarised.
            message_ids: Ids of the messages the summary replaces.
            summary: The summary message.
            summary_time: The time to save the summary with. Use a time just
                before the first kept message, so the summary loads first.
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
    """Move the conversation's updated_at forward to `at` and merge in new metadata.

    Runs inside the transaction that saves the messages. Raises
    ConversationNotFoundError if the conversation is missing.
    """
    # populate_existing re-reads the row, so it also works for a conversation
    # created earlier in this transaction (its database defaults aren't loaded).
    conversation = await session.get(Conversation, conversation_id, populate_existing=True)
    if conversation is None:
        raise ConversationNotFoundError("Conversation not found")
    current = conversation.updated_at
    if current is None or _as_utc(at) > _as_utc(current):
        conversation.updated_at = at
    if metadata:
        # Assign a new dict: SQLAlchemy doesn't notice changes inside the old one.
        conversation.metadata_ = {**(conversation.metadata_ or {}), **metadata}


def _as_utc(value: datetime) -> datetime:
    """Treat a time without a timezone (SQLite gives those back) as UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
