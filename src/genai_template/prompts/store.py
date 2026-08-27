"""The shape every prompt store must have.

YamlPromptStore, DbPromptStore, and CompositePromptStore are three different ways
to store prompts (files, database, or both combined), but they all offer the exact
same three methods below. Because of that, an agent can be handed any one of them
and doesn't need to know or care which kind it actually got.
"""

from __future__ import annotations

from typing import Protocol

from genai_template.prompts.models import PromptTemplate


class PromptStore(Protocol):
    """Protocol for prompt template storage and retrieval."""

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a prompt template by name and optional version."""
        ...

    async def list_versions(self, name: str) -> list[str]:
        """List all available versions for a given prompt name."""
        ...

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Retrieve a prompt and render it with Jinja2 using the given variables."""
        ...
