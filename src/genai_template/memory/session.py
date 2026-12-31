"""Session: a cached conversation with handy counts.

SessionCache.get_session() returns one. It wraps the cached message list and
adds estimated tokens, the message count and whether it starts with a
summary. For history to pass to an agent, use ConversationManager.load().
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field, computed_field

from genai_template.memory.token_utils import (
    MessageDict,
    estimate_messages_tokens,
)


class Session(BaseModel):
    """A conversation as it is in the Redis cache, with handy counts.

    You get one from SessionCache.get_session(); you don't build it yourself.

    Example:
        session = await cache.get_session(conversation_id)
        if session and session.is_over_token_budget(4000):
            await manager.summarize_if_needed(conversation_id, summarizer)
    """

    conversation_id: uuid.UUID = Field(description="Unique identifier for this conversation")
    user_id: str = Field(description="The authenticated user this session belongs to")
    messages: list[MessageDict] = Field(
        default_factory=list,
        description="All messages in the session, in chronological order",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When this session object was created (not when the conversation started)",
    )
    last_active: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="When the last message was added to this session",
    )
    metadata: dict[str, object] = Field(
        default_factory=dict,
        description="Arbitrary key-value metadata for application-specific use",
    )

    # mypy rejects a decorator on top of @property; pydantic's docs use this
    # "type: ignore" for @computed_field.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_estimated_tokens(self) -> int:
        """Estimated tokens (pieces of words the LLM counts) in all messages.

        Uses the rough estimate from token_utils.py.
        """
        return estimate_messages_tokens(self.messages)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def message_count(self) -> int:
        """Number of messages in this session."""
        return len(self.messages)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_summary(self) -> bool:
        """True if the first message is a summary of older messages.

        ConversationManager.summarize_if_needed() adds that summary when a
        conversation gets long.
        """
        from genai_template.memory.token_utils import SUMMARY_ROLE

        return bool(self.messages) and self.messages[0].get("role") == SUMMARY_ROLE

    def is_over_token_budget(self, budget: int) -> bool:
        """Return True if the estimated tokens are more than `budget`."""
        return self.total_estimated_tokens > budget

    def age_seconds(self) -> float:
        """Return the seconds since the last message, e.g. to spot idle sessions."""
        now = datetime.now(UTC)
        last = self.last_active
        # A time without a timezone is taken as UTC, so the subtraction works.
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        return (now - last).total_seconds()
