"""The data shapes for a prompt: PromptTemplate and its PromptMetadata.

These match the fields of a prompt YAML file (name, version, template,
model_hints, metadata), so every store returns the same shape.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PromptMetadata(BaseModel):
    """Optional notes about a prompt: who wrote it, what it is for, tags."""

    author: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None


class PromptTemplate(BaseModel):
    """One version of one prompt, as loaded from a YAML file or the database.

    Attributes:
        name: The prompt's name, e.g. "system/qa_agent".
        version: The version label, e.g. "v1".
        template: The prompt text with {{ placeholders }} not yet filled in.
        model_hints: Suggested LLM settings such as temperature. Nothing
            applies them automatically; use them when building an agent if
            you want.
        metadata: Author, description and tags.
    """

    name: str
    version: str = "v1"
    template: str
    model_hints: dict[str, object] = Field(default_factory=dict)
    metadata: PromptMetadata = Field(default_factory=PromptMetadata)
