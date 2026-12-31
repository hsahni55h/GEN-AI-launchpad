"""Turn saved message rows into pydantic-ai ModelMessages, and back.

WHY THIS FILE EXISTS
pydantic-ai's `agent.run(..., message_history=...)` only accepts a list of
`ModelMessage` objects (`ModelRequest` / `ModelResponse`). It does not accept
`{"role": ..., "content": ...}` dicts. So we save the real pydantic-ai
messages of every turn, and give them back to the agent on the next turn.

HOW A TURN IS SAVED
After a run, `result.new_messages()` holds everything that happened in that
turn, for example:

    ModelRequest(user prompt)            <- saved on the "user" row
    ModelResponse(tool call)             \\
    ModelRequest(tool result)             > saved on the "assistant" row
    ModelResponse(final answer)          /
    ModelRequest(final result processed) /

Each row keeps its own part in the `model_messages` JSON column, next to the
readable `role` / `content` text that the sessions API lists. `split_turn()`
does this split.

HOW HISTORY IS REBUILT
`to_model_messages()` walks the rows in order. A row with saved
`model_messages` is loaded exactly as it was saved. A row without them (a
rolling summary, an orchestrated or fan-out reply, or data saved before this
column existed)
is turned into a simple message from its role and text.

To store messages somewhere else (a file, another database), keep using
`dump_model_messages()` / `load_model_messages()`. They use pydantic-ai's own
`ModelMessagesTypeAdapter`, so the format stays correct across versions.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)

from genai_template.memory.token_utils import SUMMARY_ROLE, MessageDict


def dump_model_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    """Turn pydantic-ai messages into plain JSON data (for a JSON column or Redis)."""
    # pydantic types dump_python() as returning Any; the annotation says what it is.
    data: list[dict[str, Any]] = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    return data


def load_model_messages(data: list[dict[str, Any]]) -> list[ModelMessage]:
    """Turn JSON data saved by dump_model_messages() back into pydantic-ai messages."""
    return ModelMessagesTypeAdapter.validate_python(data)


def split_turn(
    new_messages: list[ModelMessage],
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """Split one run's new messages into (user side, assistant side).

    The first message of a run is always the request that carries the
    user's prompt. Everything after it (tool calls, tool results and the
    final answer) belongs to the assistant's reply.

    Example:
        user_part, reply_part = split_turn(result.new_messages())
    """
    return new_messages[:1], new_messages[1:]


def to_model_messages(rows: list[MessageDict], *, text_only: bool = False) -> list[ModelMessage]:
    """Rebuild the pydantic-ai message history from saved rows, oldest first.

    Args:
        rows: Saved messages in chronological order (see MessageDict).
        text_only: Ignore the saved model messages and replay only the
            readable text of each row. Use this for an agent that has
            different tools than the one that answered (for example the
            router). Old tool calls for tools it does not have would confuse
            it, and some providers reject them.

    Returns:
        A list ready for `agent.run(..., message_history=...)`.
    """
    history: list[ModelMessage] = []
    for row in rows:
        saved = row.get("model_messages")
        if saved and not text_only:
            history.extend(load_model_messages(saved))
        else:
            history.append(_from_text(row.get("role", "user"), row.get("content", "")))
    return history


def _from_text(role: str, content: str) -> ModelMessage:
    """Build a simple pydantic-ai message from a role and its text.

    - "assistant" becomes a model reply.
    - "summary" and "system" become a system note, so the model reads a
      rolling summary as background, not as something the user said.
    - anything else becomes a user message.
    """
    if role == "assistant":
        return ModelResponse(parts=[TextPart(content=content)])
    if role == SUMMARY_ROLE:
        return ModelRequest(
            parts=[SystemPromptPart(content=f"Summary of the earlier conversation:\n{content}")]
        )
    if role == "system":
        return ModelRequest(parts=[SystemPromptPart(content=content)])
    return ModelRequest(parts=[UserPromptPart(content=content)])
