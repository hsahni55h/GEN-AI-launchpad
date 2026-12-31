"""Session model — typed representation of an active conversation session.

───────────────────────────────────────────────────────────────────────────────
WHY THIS FILE EXISTS
───────────────────────────────────────────────────────────────────────────────
The Redis cache stores raw message dicts ({"role": ..., "content": ...}).
This is efficient for serialisation but loses useful computed properties
like "how many tokens is this session using?" or "is this session stale?".

The Session model wraps a cached conversation with those computed properties
so callers get a richer object when they need one.  You get a Session back
from SessionCache.get_session().  For the plain message list (e.g., to pass
to agent.run()), use SessionCache.get_messages() instead.

───────────────────────────────────────────────────────────────────────────────
USAGE
───────────────────────────────────────────────────────────────────────────────
    # Get typed session with computed properties
    session = await cache.get_session(conversation_id)
    if session and session.is_over_token_budget(budget=4000):
        await manager.summarize_if_needed(conversation_id, summarizer)

    # Get raw messages for agent.run()
    messages = await cache.get_messages(conversation_id)
    result = await agent.run(message, message_history=messages)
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
    """An active conversation session loaded from the Redis cache.

    Wraps the raw message list with metadata and computed properties.
    Instances are created by SessionCache.get_session() — you don't
    construct them directly in application code.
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

    # ─── Computed Properties ─────────────────────────────────────────────────
    # mypy doesn't allow a decorator on top of @property. pydantic's own docs
    # use this "type: ignore[prop-decorator]" for @computed_field.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_estimated_tokens(self) -> int:
        """Estimated total tokens across all messages in this session.

        Uses the character-based estimator from token_utils.  See that
        module for notes on accuracy and how to swap in tiktoken.

        Use this to decide whether to trigger summarization:
            if session.total_estimated_tokens > 4000:
                await manager.summarize_if_needed(...)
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
        """True if the session starts with a rolling summary message.

        A summary message (role == 'summary') is inserted by
        ConversationManager.summarize_if_needed() when the session gets
        too long.  Checking this flag lets you know whether the full
        conversation history has already been compressed.
        """
        from genai_template.memory.token_utils import SUMMARY_ROLE

        return bool(self.messages) and self.messages[0].get("role") == SUMMARY_ROLE

    # ─── Helpers ─────────────────────────────────────────────────────────────
    def is_over_token_budget(self, budget: int) -> bool:
        """Return True if this session exceeds the given token budget.

        A convenience wrapper around total_estimated_tokens for readable
        conditional logic in the service layer.

        Args:
            budget: Token limit to check against (e.g., 4000 for a 8k
                context model where you want to leave room for the response).

        Example:
            session = await cache.get_session(conversation_id)
            if session and session.is_over_token_budget(4000):
                await manager.summarize_if_needed(conversation_id, summarizer)
        """
        return self.total_estimated_tokens > budget

    def age_seconds(self) -> float:
        """Return how many seconds have passed since the last activity.

        Useful for deciding whether to proactively evict idle sessions or
        alert on stuck conversations.
        """
        now = datetime.now(UTC)
        last = self.last_active
        # Make last_active timezone-aware if it isn't (e.g., loaded from DB)
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        return (now - last).total_seconds()
