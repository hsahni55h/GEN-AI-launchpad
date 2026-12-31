"""Token counting and context-window management utilities.

───────────────────────────────────────────────────────────────────────────────
WHY THIS FILE EXISTS
───────────────────────────────────────────────────────────────────────────────
Every LLM has a maximum context window — a hard limit on how many tokens it
can process in one call.  If you pass more tokens than the limit, the API
call fails.  Even before hitting the hard limit, very long contexts slow
down responses and increase cost.

This module provides the tools to:
  1. Estimate how many tokens a piece of text will use.
  2. Measure the total token footprint of a list of messages.
  3. Trim a message list to fit within a token budget (windowing).
  4. Identify whether a conversation needs summarization.

───────────────────────────────────────────────────────────────────────────────
ABOUT TOKEN ESTIMATION
───────────────────────────────────────────────────────────────────────────────
Exact token counting requires the tokenizer for the specific model being used
(e.g., tiktoken for GPT-4, sentencepiece for Gemini).  Requiring a tokenizer
library would add a heavy dependency and couple this module to a specific
model family.

Instead, we use a character-based estimate:  1 token ≈ 4 characters for
English prose.  This is a well-established rule of thumb from OpenAI's own
documentation.  For most real-world conversations it is accurate to within
10-15%, which is good enough for deciding when to trigger summarization.

If you need exact token counts (e.g., for billing or tight context management),
swap in tiktoken:

    # requirements.txt: tiktoken>=0.7
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")

    def estimate_tokens(text: str) -> int:
        return len(enc.encode(text))

The rest of this module works with either implementation because it only
calls estimate_tokens() — you only need to change that one function.

───────────────────────────────────────────────────────────────────────────────
ABOUT THE SUMMARY MARKER
───────────────────────────────────────────────────────────────────────────────
When a long conversation is compressed via rolling summarization, the old
messages are replaced by a single "summary" turn.  We use the role
"summary" (not "user" or "assistant") so that:
  - It's easy to detect in logs and tests.
  - Downstream agents can treat it differently if needed (e.g., lighter weight).
  - The DB schema already accepts any role string in the messages table.
"""

from __future__ import annotations

import json
from typing import Any, TypedDict

# ─── Constants ───────────────────────────────────────────────────────────────
# Characters per token — the conversion factor used throughout this module.
# Increase to 3 for non-English text (Japanese, Arabic, etc.) which tends to
# use more tokens per character.  Decrease to 5 for very technical/code content
# which uses fewer tokens.
CHARS_PER_TOKEN: int = 4

# The role label stored in the messages table and passed in message dicts
# for AI-generated conversation summaries.
SUMMARY_ROLE: str = "summary"


# ─── Type Alias for Message Dicts ────────────────────────────────────────────
class MessageDict(TypedDict, total=False):
    """One saved message (one row of the messages table) as a plain dict.

    The Redis cache and the windowing helpers below work with this shape:
        {"role": "user", "content": "Hello", "model_messages": [...]}

    - role / content: the readable text, used by the sessions API and for
      counting tokens.
    - model_messages: optional. The exact pydantic-ai messages for this side
      of the turn (the user's request, or the tool calls and final reply),
      in JSON form. This is what gets replayed to the model on the next turn.
      See memory/model_messages.py.

    This is NOT the format pydantic-ai's message_history expects. Use
    ConversationManager.load(), which turns these rows into ModelMessages.
    """

    role: str
    content: str
    model_messages: list[dict[str, Any]]


# ─── Token Estimation ────────────────────────────────────────────────────────
def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens a string will use.

    Uses a character-count heuristic (4 chars ≈ 1 token for English).
    See module docstring for instructions on swapping in tiktoken.

    Args:
        text: Any string — a message, a system prompt, a document chunk, etc.

    Returns:
        Estimated token count (always >= 1 for non-empty strings).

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
    """Estimate tokens for a single message dict.

    Accounts for both the content text AND the role label (which is also
    included in the token count when the message is serialised and sent to
    the API).  Adds a small fixed overhead per message for the formatting
    tokens the API wraps each turn in.

    If the message has saved model_messages, those are what is sent to the
    model (including tool calls and tool results, which can be large), so
    their JSON size is counted instead of the short content text.

    Args:
        message: A dict with at least a "content" key.

    Returns:
        Estimated token count for this message.
    """
    model_messages = message.get("model_messages")
    text = json.dumps(model_messages) if model_messages else message.get("content", "")
    content_tokens = estimate_tokens(text)
    role_tokens = estimate_tokens(message.get("role", ""))
    overhead = 4  # API formatting overhead per message (separator tokens etc.)
    return content_tokens + role_tokens + overhead


def estimate_messages_tokens(messages: list[MessageDict]) -> int:
    """Estimate total tokens for an entire message list.

    This is what you'd pass as message_history to agent.run().  Use it to
    decide whether the history is getting too long before you make the call.

    Args:
        messages: List of message dicts (role + content).

    Returns:
        Total estimated token count across all messages.

    Example:
        history = await manager.load(conversation_id)
        token_count = estimate_messages_tokens(history)
        if token_count > 6000:
            await manager.summarize_if_needed(conversation_id, summarizer)
    """
    return sum(estimate_message_tokens(m) for m in messages)


# ─── Context Windowing ───────────────────────────────────────────────────────
def window_to_token_budget(
    messages: list[MessageDict],
    max_tokens: int,
    *,
    preserve_summary: bool = True,
) -> list[MessageDict]:
    """Trim a message list so it fits within a token budget.

    Keeps the NEWEST messages and drops the oldest ones when the total exceeds
    max_tokens.  This mirrors how humans naturally recall a conversation: recent
    turns are most relevant, older ones less so.

    Special case — summary messages:
    If the list starts with a summary message (role == SUMMARY_ROLE), that
    message is always kept regardless of its token cost, because it contains
    compressed context that would be lost entirely if dropped.  Set
    preserve_summary=False to disable this behaviour.

    Args:
        messages: List of message dicts in chronological order (oldest first).
        max_tokens: Maximum total tokens to allow.
        preserve_summary: If True, always include a leading summary message
            even if it alone exceeds max_tokens.

    Returns:
        A subset of messages (still in chronological order) that fits within
        the budget.  Returns the original list unchanged if it already fits.

    Example — trim a 10,000-token history to 4,000 tokens:
        windowed = window_to_token_budget(history, max_tokens=4000)
        result = await agent.run(message, message_history=windowed)
    """
    if not messages:
        return messages

    # Fast path — already fits, nothing to do
    if estimate_messages_tokens(messages) <= max_tokens:
        return messages

    # Separate a leading summary (if any) before windowing
    summary_prefix: list[MessageDict] = []
    remaining = messages

    if preserve_summary and messages and messages[0].get("role") == SUMMARY_ROLE:
        summary_prefix = [messages[0]]
        remaining = messages[1:]
        # Deduct the summary's tokens from the budget so we don't double-count
        budget = max_tokens - estimate_message_tokens(messages[0])
    else:
        budget = max_tokens

    # Walk from the newest message backwards, collecting messages until the
    # budget is exhausted.  We reverse so we always keep the most recent turns.
    kept: list[MessageDict] = []
    tokens_used = 0

    for message in reversed(remaining):
        msg_tokens = estimate_message_tokens(message)
        if tokens_used + msg_tokens > budget:
            break  # Adding this message would exceed the budget — stop here
        kept.append(message)
        tokens_used += msg_tokens

    # Restore chronological order (we collected newest-first above)
    kept.reverse()

    return summary_prefix + kept


# ─── Summarization Helpers ───────────────────────────────────────────────────
def split_for_summarization(
    messages: list[MessageDict],
    keep_last_n: int = 10,
) -> tuple[list[MessageDict], list[MessageDict]]:
    """Split a message list into (to_summarize, to_keep) parts.

    When a conversation is too long to fit in the context window, we don't
    summarize everything — we keep the most recent turns verbatim (because
    they're most relevant to the current question) and summarize the older
    turns that would otherwise be dropped.

    Args:
        messages: Full message list in chronological order.
        keep_last_n: How many recent messages to keep verbatim.  The rest
            will be returned in the to_summarize list.
            Rule of thumb: keep at least 6 (3 user + 3 assistant turns) to
            give the agent enough context about the current topic.

    Returns:
        (to_summarize, to_keep) — two lists.
        - to_summarize: older messages that should be compressed
        - to_keep: recent messages that stay as-is

    Example:
        old, recent = split_for_summarization(history, keep_last_n=8)
        summary_text = await my_summarizer(old)
        compressed = [{"role": SUMMARY_ROLE, "content": summary_text}] + recent
    """
    if len(messages) <= keep_last_n:
        # Nothing old enough to summarize
        return [], messages

    split_point = len(messages) - keep_last_n
    to_summarize = messages[:split_point]
    to_keep = messages[split_point:]
    return to_summarize, to_keep


def make_summary_message(summary_text: str) -> MessageDict:
    """Build a summary message dict in the standard format.

    Use this to build the replacement message after summarization so the
    format is consistent across the codebase.

    Args:
        summary_text: The compressed summary produced by the LLM.

    Returns:
        A message dict with role=SUMMARY_ROLE ready to prepend to history.
    """
    return MessageDict(role=SUMMARY_ROLE, content=summary_text)
