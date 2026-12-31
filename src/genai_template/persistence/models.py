"""The database tables, written as Python classes (SQLAlchemy ORM models).

Three tables: conversations (one row per chat), messages (one row per message
in a chat) and prompt_versions (prompt text kept in the database, so it can be
changed without editing the YAML files; see prompts/db_store.py).
This file only describes the data. When to save or load it is decided in
memory/conversation_repo.py and memory/manager.py. After changing a table
here, run `make migration` to write the matching migration.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, false, func
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Parent class of every table; its `metadata` lists all tables for Alembic."""

    pass


class Conversation(Base):
    """One chat between a user and the assistant; it groups the messages."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # Indexed because conversations are often listed per user.
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # Extra key-value data, e.g. {"channel": "web"}, from the chat request's
    # "metadata" field; later requests add to it (see ConversationRepo.add_turn).
    # Called metadata_ in Python because SQLAlchemy reserves "metadata"; the
    # database column is still named "metadata".
    metadata_: Mapped[dict[str, object] | None] = mapped_column("metadata", JSON, nullable=True)
    # The database sets this time on insert, so all app servers use one clock.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Deleting a conversation in Python also deletes its messages. The foreign
    # key on Message does the same in the database, for deletes made in plain SQL.
    messages: Mapped[list[Message]] = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    """One message in a conversation, from the user, the assistant, the system or a tool."""

    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # ondelete="CASCADE": deleting a conversation row deletes its messages,
    # even when done in plain SQL.
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # user | assistant | system | tool
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # The tools the agent called and what they returned, kept so you can see
    # how a reply was made, not only the reply itself.
    tool_calls: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    tool_results: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    # The exact pydantic-ai messages of this turn, sent to the model again on
    # the next turn so it remembers the conversation; `content` keeps the
    # readable text. Empty for text-only rows (summaries, fan-out replies).
    # See memory/model_messages.py.
    model_messages: Mapped[list[dict[str, object]] | None] = mapped_column(JSON, nullable=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Which prompt version made this reply, so you can compare answers before
    # and after a prompt change.
    prompt_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # True once the message is folded into a rolling summary (a short summary
    # of older messages). It is kept, so the history stays complete, but no
    # longer sent to the model. See summarize_if_needed() in memory/manager.py.
    archived: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    # Set by Python, with microseconds, so messages saved close together still
    # load in the right order (SQLite's clock only counts whole seconds).
    # server_default covers inserts made in plain SQL.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship("Conversation", back_populates="messages")


class PromptVersion(Base):
    """One version of a prompt, stored in the database.

    Lets people change prompts in production without a new code release.
    """

    __tablename__ = "prompt_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(50), nullable=False)
    template: Mapped[str] = mapped_column(Text, nullable=False)
    model_hints: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    metadata_: Mapped[dict[str, object] | None] = mapped_column("metadata", JSON, nullable=True)
    # Old versions are marked inactive, not deleted, so prompt history is kept.
    # DbPromptStore only reads active rows.
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
