"""SQLAlchemy ORM models for durable persistence — the actual database schema.

Defines three tables: conversations (one row per conversation, i.e. a chat
session), messages (one row per turn — user message, assistant reply, etc. —
within a conversation), and prompt_versions (prompt text stored in the
database, so it can be overridden without editing the YAML files in
prompts/; see prompts/db_store.py). This file only defines the shape of the
data — decisions about *when* to create a conversation or *how* to load
history live one layer up, in memory/conversation_repo.py and
memory/manager.py.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, false, func
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


class Conversation(Base):
    """A conversation session — groups messages together."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # index=True: conversations are frequently looked up "give me all of this
    # user's conversations", so an index keeps that query fast as the table grows.
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # Extra key-value data about the conversation, e.g. {"channel": "web"}.
    # Filled from the "metadata" field of the chat request; later requests add
    # to it (see ConversationRepo.add_turn).
    # Named metadata_ (with underscore) in Python only — SQLAlchemy's own Base
    # class already reserves the plain name "metadata" for its internal use.
    # The actual database column is still just called "metadata".
    metadata_: Mapped[dict[str, object] | None] = mapped_column("metadata", JSON, nullable=True)
    # server_default=func.now(): the DATABASE sets this timestamp on insert, not
    # Python, so it's correct even if this app's server clock is wrong.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # cascade="all, delete-orphan": deleting a Conversation object in Python also
    # deletes its Message rows. Message's ForeignKey below adds the same rule at
    # the database level too, so deletion works even if some other tool bypasses
    # this Python code and deletes a conversation directly in SQL.
    messages: Mapped[list[Message]] = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    """A single message (turn) within a conversation."""

    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # ondelete="CASCADE": the database-level twin of Conversation.messages'
    # cascade above — deleting a conversation row always deletes its messages,
    # even from raw SQL that doesn't go through this Python code.
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # user | assistant | system | tool
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # What tool the agent called, and what it got back — stored as JSON so you
    # can inspect exactly what happened during a turn, not just the final reply.
    tool_calls: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    tool_results: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    # The exact pydantic-ai messages for this side of the turn, as JSON. They
    # are replayed to the model on the next turn so it remembers the
    # conversation. `content` above keeps the readable text for the API.
    # Empty for rows that only have text (summaries, fan-out replies).
    # See memory/model_messages.py.
    model_messages: Mapped[list[dict[str, object]] | None] = mapped_column(JSON, nullable=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Which system prompt version produced this reply — useful for answering
    # "did answers get better or worse after we changed the prompt?" later.
    prompt_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # True once the message has been folded into a rolling summary. Archived
    # messages are never deleted (the history stays complete), but they are no
    # longer sent to the model: the summary row stands in for them. See
    # summarize_if_needed() in memory/manager.py.
    archived: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    # Set by Python with microseconds (server_default is the fallback for
    # plain SQL inserts). The database clock can give two messages saved
    # close together the same time (SQLite only counts whole seconds), and
    # then they could load in the wrong order.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship("Conversation", back_populates="messages")


class PromptVersion(Base):
    """Versioned prompt template stored in the database.

    Enables business/admin teams to edit prompts in production without code deploys.
    """

    __tablename__ = "prompt_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(50), nullable=False)
    template: Mapped[str] = mapped_column(Text, nullable=False)
    model_hints: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    metadata_: Mapped[dict[str, object] | None] = mapped_column("metadata", JSON, nullable=True)
    # Soft-delete flag: an old version is marked inactive rather than deleted,
    # so past prompt history is never lost. DbPromptStore only ever reads rows
    # where is_active is True.
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
