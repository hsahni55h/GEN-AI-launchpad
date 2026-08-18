"""PromptStore protocol — the contract all store implementations must satisfy."""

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
