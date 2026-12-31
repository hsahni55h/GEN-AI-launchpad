"""Estimate tokens and trim chat history to a token limit.

A token is a piece of a word; LLMs count and charge by tokens, and each one
can only read so many at once (its context window). This file estimates
tokens as characters / 4, which is close enough for English text without
adding a tokenizer library. It also defines MessageDict (one saved message)
and the helpers that trim history and split it for summarising. For exact
counts, change only estimate_tokens(), for example to use tiktoken for
OpenAI models; everything else calls it.
"""

from __future__ import annotations

import json
from typing import Any, TypedDict

# About 4 characters make one token in English. Use a smaller number for
# languages that use more tokens per character (for example Japanese).
CHARS_PER_TOKEN: int = 4

# The role saved for a summary of older messages, so it is easy to tell apart
# from user and assistant messages.
SUMMARY_ROLE: str = "summary"


class MessageDict(TypedDict, total=False):
    """One saved message as a plain dict, as kept in Redis and the database.

    Example: {"role": "user", "content": "Hello", "model_messages": [...]}

    Attributes:
        role: "user", "assistant", "system" or "summary".
        content: The readable text, shown by the sessions API.
        model_messages: Optional. The exact pydantic-ai messages of this side
            of the turn as JSON, replayed to the model next turn (see
            model_messages.py).

    This is not what agent.run(message_history=...) accepts; use
    ConversationManager.load() for that.
    """

    role: str
    content: str
    model_messages: list[dict[str, Any]]


def estimate_tokens(text: str) -> int:
    """Estimate how many tokens a text uses (characters / 4, at least 1 if not empty).

    Change this function to count exactly; everything else calls it.

    Examples:
        >>> estimate_tokens("Hello, world!")   # 13 chars → ~3 tokens
        3
        >>> estimate_tokens("")
        0
    """
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_message_tokens(message: MessageDict) -> int:
    """Estimate the tokens of one message: its text, its role and a little overhead.

    If the message has saved model_messages, their JSON is counted instead of
    the text, because that is what is sent to the model (tool calls and
    results can be large).
    """
    model_messages = message.get("model_messages")
    text = json.dumps(model_messages) if model_messages else message.get("content", "")
    content_tokens = estimate_tokens(text)
    role_tokens = estimate_tokens(message.get("role", ""))
    overhead = 4  # The API adds a few formatting tokens around each message.
    return content_tokens + role_tokens + overhead


def estimate_messages_tokens(messages: list[MessageDict]) -> int:
    """Return the estimated tokens of all the messages together."""
    return sum(estimate_message_tokens(m) for m in messages)


def window_to_token_budget(
    messages: list[MessageDict],
    max_tokens: int,
    *,
    preserve_summary: bool = True,
) -> list[MessageDict]:
    """Keep the newest messages that fit in `max_tokens`; drop the oldest.

    Args:
        messages: Messages, oldest first.
        max_tokens: The most tokens to keep.
        preserve_summary: Always keep a leading summary message, even if it
            alone is over the limit, because it stands in for many messages.

    Returns:
        The kept messages, oldest first (the same list if it already fits).

    Example:
        windowed = window_to_token_budget(history, max_tokens=4000)
    """
    if not messages:
        return messages

    if estimate_messages_tokens(messages) <= max_tokens:
        return messages

    summary_prefix: list[MessageDict] = []
    remaining = messages

    if preserve_summary and messages and messages[0].get("role") == SUMMARY_ROLE:
        summary_prefix = [messages[0]]
        remaining = messages[1:]
        budget = max_tokens - estimate_message_tokens(messages[0])
    else:
        budget = max_tokens

    # Walk back from the newest message and stop at the first that doesn't fit.
    kept: list[MessageDict] = []
    tokens_used = 0

    for message in reversed(remaining):
        msg_tokens = estimate_message_tokens(message)
        if tokens_used + msg_tokens > budget:
            break
        kept.append(message)
        tokens_used += msg_tokens

    kept.reverse()

    return summary_prefix + kept


def split_for_summarization(
    messages: list[MessageDict],
    keep_last_n: int = 10,
) -> tuple[list[MessageDict], list[MessageDict]]:
    """Split messages into (older ones to summarise, newest `keep_last_n` to keep).

    The newest messages stay word for word because they matter most for the
    next question. Keeping at least 6 (3 questions and 3 replies) works well.

    Example:
        old, recent = split_for_summarization(history, keep_last_n=8)
    """
    if len(messages) <= keep_last_n:
        return [], messages

    split_point = len(messages) - keep_last_n
    to_summarize = messages[:split_point]
    to_keep = messages[split_point:]
    return to_summarize, to_keep


def make_summary_message(summary_text: str) -> MessageDict:
    """Return a message with the "summary" role and the given text."""
    return MessageDict(role=SUMMARY_ROLE, content=summary_text)
