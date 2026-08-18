"""Base agent dependencies and shared types.

AgentDeps is the dataclass passed to every agent via RunContext.
It carries all the services an agent might need — vector store, prompt store,
database session, etc. This avoids global state and makes agents testable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
