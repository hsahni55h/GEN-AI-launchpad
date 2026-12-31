"""Shared pieces every agent uses: AgentDeps and the to_text() rule.

What it is:
    AgentDeps is the bag of things an agent may need while it runs: the
    conversation id, the user, the vector store (the database that finds
    document chunks related to a question) and the prompt store. pydantic-ai
    hands it to every tool and instruction function as `ctx.deps`, so agents
    need no global variables and are easy to test.

    TextOutput is the one rule every agent output follows: it has a to_text()
    method that returns the reply to show the user and save in the history.

When to use it:
    Use AgentDeps as the deps type of every agent you write. Call
    output_text(result.output) whenever you need the reply text of any agent.

How to use it:
    deps = AgentDeps(conversation_id=uuid.uuid4(), user_id="alice",
                     vector_store=store, prompt_store=prompts)
    result = await agent.run("What is our refund policy?", deps=deps)
    reply = output_text(result.output)

How to change it:
    To give agents something new (for example a database session), add a
    field to AgentDeps, fill it in the services' _prepare() methods, and read
    it in tools as `ctx.deps.<field>`.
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
    """Everything an agent may use while it runs, available as `ctx.deps`.

    Attributes:
        conversation_id: The conversation this run belongs to.
        user_id: The signed-in user who sent the message.
        vector_store: Where the knowledge-base search looks for documents.
        prompt_store: Where agents load their instructions from.
        metadata: Free-form extra values for your own tools.
    """

    conversation_id: uuid.UUID
    user_id: str
    vector_store: VectorStore
    prompt_store: CompositePromptStore
    metadata: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class TextOutput(Protocol):
    """The rule every agent output follows: it has a to_text() method.

    The services use to_text() to get the reply the user sees and that is
    saved in the history. Other fields (citations, confidence, ...) stay on
    the object for callers that want them.

    Example:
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
    """Return the reply text of any agent output.

    A plain string (an agent with output_type=str) is returned as it is.
    Anything else must have a to_text() method.

    Raises:
        TypeError: The output has no to_text() method. Add one to the output
            model so the reply text is chosen on purpose, not guessed.

    Example:
        reply = output_text(result.output)
    """
    if isinstance(output, str):
        return output
    if isinstance(output, TextOutput):
        return output.to_text()
    raise TypeError(
        f"{type(output).__name__} has no to_text() method. Add one so the "
        "services know which text to show the user (see agents/base.py TextOutput)."
    )
