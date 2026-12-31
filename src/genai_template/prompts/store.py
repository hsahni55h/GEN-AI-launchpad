"""The shape every prompt store must have.

YamlPromptStore, DbPromptStore, and CompositePromptStore are three different ways
to store prompts (files, database, or both combined), but they all offer the exact
same three methods below. Because of that, an agent can be handed any one of them
and doesn't need to know or care which kind it actually got.

It also holds version_sort_key(), the one rule all stores use to put prompt
versions in order.
"""

from __future__ import annotations

import re
from typing import Protocol

from genai_template.prompts.models import PromptTemplate


def version_sort_key(version: str) -> tuple[tuple[tuple[int, int, str], ...], str]:
    """Sort key that puts prompt versions in a natural order: v2 < v9 < v10.

    Rule: the version is split into runs of digits and runs of other
    characters. Digit runs compare as numbers, other runs compare as
    lower-case text, and a number sorts before text at the same position.
    Two versions that still tie (e.g. "V1" and "v1") are ordered by their
    plain text, so the order is always the same.

    Examples:
        sorted(["v10", "v9", "v2"], key=version_sort_key)  -> ["v2", "v9", "v10"]
        sorted(["v1.10", "v1.9"], key=version_sort_key)    -> ["v1.9", "v1.10"]
        sorted(["v2", "v2-beta"], key=version_sort_key)    -> ["v2", "v2-beta"]
        sorted(["beta", "alpha"], key=version_sort_key)    -> ["alpha", "beta"]

    Usage: max(versions, key=version_sort_key) is the newest version.
    """
    parts = tuple(
        (0, int(run), "") if run.isdigit() else (1, 0, run.lower())
        for run in re.findall(r"\d+|\D+", version)
    )
    return parts, version


class PromptStore(Protocol):
    """Protocol for prompt template storage and retrieval."""

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a prompt template by name and optional version.

        Args:
            name: Name of the prompt to retrieve.
            version: Optional specific version to retrieve. Default: None
                (the latest version).

        Returns:
            The matching PromptTemplate.
        """
        ...

    async def list_versions(self, name: str) -> list[str]:
        """List all available versions for a given prompt name.

        Args:
            name: Name of the prompt to look up.

        Returns:
            List of available version strings.
        """
        ...

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Retrieve a prompt and render it with Jinja2 using the given variables.

        Args:
            name: Name of the prompt to retrieve.
            version: Optional specific version to retrieve. Default: None
                (the latest version).
            **variables: Values to substitute into the prompt's Jinja2
                placeholders.

        Returns:
            The rendered prompt text.
        """
        ...
