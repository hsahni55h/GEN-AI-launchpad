"""The PromptStore contract and the rule for ordering prompt versions.

The YAML, database and combined stores keep prompts in different places, but
all have the same three methods: get(), list_versions() and render(). So code
can use any of them without knowing which one it has. To add your own store,
write a class with these methods; no base class is needed.

version_sort_key() is the one rule every store uses to find the newest version.
"""

from __future__ import annotations

import re
from typing import Protocol

from genai_template.prompts.models import PromptTemplate


def version_sort_key(version: str) -> tuple[tuple[tuple[int, int, str], ...], str]:
    """Return a sort key that orders versions naturally: v2, v9, v10.

    Numbers in the version compare as numbers and other text compares
    ignoring case; at the same position a number comes before text. Exact
    ties (such as "V1" and "v1") fall back to the plain string, so the
    order never changes between runs.

    Example:
        sorted(["v10", "v9", "v2"], key=version_sort_key)  # -> ["v2", "v9", "v10"]
        sorted(["v1.10", "v1.9"], key=version_sort_key)    # -> ["v1.9", "v1.10"]
        max(versions, key=version_sort_key)                # the newest version
    """
    parts = tuple(
        (0, int(run), "") if run.isdigit() else (1, 0, run.lower())
        for run in re.findall(r"\d+|\D+", version)
    )
    return parts, version


class PromptStore(Protocol):
    """The methods every prompt store has."""

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Return a prompt by name; version=None means the newest version."""
        ...

    async def list_versions(self, name: str) -> list[str]:
        """Return every version of a prompt."""
        ...

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt and fill in its {{ placeholders }} with `variables`."""
        ...
