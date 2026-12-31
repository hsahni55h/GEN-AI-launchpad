"""Base agent dependencies and shared types.

AgentDeps is the dataclass passed to every agent via RunContext.
It carries all the services an agent might need — vector store, prompt store,
database session, etc. This avoids global state and makes agents testable.

TextOutput is the small rule every agent output follows: it has a to_text()
method that returns the text to show the user and save in the conversation.
Services call output_text(result.output) instead of guessing field names.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from genai_template.prompts.composite import CompositePromptStore
    from genai_template.vectorstore.base import VectorStore


@dataclass
class AgentDeps:
    """Dependencies injected into Pydantic AI agents via RunContext.

    To add a new dependency:
    1. Add a field here.
    2. Populate it in ChatService before calling agent.run().
    3. Access it in tools/instructions via ctx.deps.<field>.
    """

    conversation_id: uuid.UUID
    user_id: str
    vector_store: VectorStore
    prompt_store: CompositePromptStore
    # Add more deps as needed (e.g., db_session for transactional tools)
    metadata: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class TextOutput(Protocol):
    """What every agent output must have: a to_text() method.

    The chat and orchestrate services use to_text() to get the reply that
    the user sees and that is saved in the conversation history. Structured
    fields (citations, confidence, ...) stay available on the object itself.

    To add a new agent output, write a Pydantic model and add the method:

        class SummaryOutput(BaseModel):
            summary: str
            key_points: list[str] = []

            def to_text(self) -> str:
                return self.summary
    """

    def to_text(self) -> str:
        """Return the text to show the user for this output."""
        ...


def output_text(output: object) -> str:
    """Get the reply text from an agent output.

    Plain strings (agents with output_type=str) are returned as they are.
    Anything else must implement TextOutput (a to_text() method).

    Raises:
        TypeError: The output has no to_text() method. Add one to the output
            model, so the reply text is chosen on purpose rather than guessed.
    """
    if isinstance(output, str):
        return output
    if isinstance(output, TextOutput):
        return output.to_text()
    raise TypeError(
        f"{type(output).__name__} has no to_text() method. Add one so the "
        "services know which text to show the user (see agents/base.py TextOutput)."
    )
