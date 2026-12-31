"""Turn saved message rows into pydantic-ai messages, and back.

pydantic-ai's agent.run(message_history=...) needs ModelMessage objects, not
{"role", "content"} dicts. So each turn's real messages (including tool calls)
are saved as JSON in the `model_messages` field, next to the readable text:

    ModelRequest(user prompt)             -> saved on the "user" row
    ModelResponse(tool call), ...,
    ModelResponse(final answer)           -> saved on the "assistant" row

to_model_messages() rebuilds the history. A row without saved messages (a
summary, or a fan-out reply) is rebuilt from its role and text. To store
messages elsewhere, use dump_model_messages() and load_model_messages().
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
    # dump_python() is typed as Any; the annotation tells mypy the real type.
    data: list[dict[str, Any]] = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    return data


def load_model_messages(data: list[dict[str, Any]]) -> list[ModelMessage]:
    """Turn JSON data saved by dump_model_messages() back into pydantic-ai messages."""
    return ModelMessagesTypeAdapter.validate_python(data)


def split_turn(
    new_messages: list[ModelMessage],
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """Split one run's new messages into (user part, assistant part).

    The first message of a run is always the user's prompt. Everything after
    it (tool calls, tool results and the final answer) is the reply.

    Example:
        user_part, reply_part = split_turn(result.new_messages())
    """
    return new_messages[:1], new_messages[1:]


def to_model_messages(rows: list[MessageDict], *, text_only: bool = False) -> list[ModelMessage]:
    """Rebuild the pydantic-ai message history from saved rows, oldest first.

    Args:
        rows: Saved messages, oldest first (see MessageDict).
        text_only: Replay only the text of each row, not the saved tool
            calls. Use this for an agent with different tools (such as the
            router): tool calls for tools it lacks confuse it, and some
            providers reject them.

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
    """Build a pydantic-ai message from a role and its text.

    "assistant" becomes a model reply. "summary" and "system" become a system
    note, so the model reads a summary as background, not as something the
    user said. Anything else becomes a user message.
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
