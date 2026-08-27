"""Pydantic models for the prompt store."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PromptMetadata(BaseModel):
    """Metadata about a prompt template."""

    author: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None


class PromptTemplate(BaseModel):
    """One prompt, as loaded from YAML or the database.

    `template` is the actual prompt text, with {{ jinja }} placeholders still
    unfilled — CompositePromptStore.render() is what fills them in.
    `model_hints` are suggested LLM settings (temperature, max_tokens) that came
    with this prompt; nothing enforces them, they're just carried along for
    whoever builds the agent to use if they want.
    """

    name: str
    version: str = "v1"
    template: str
    model_hints: dict[str, object] = Field(default_factory=dict)
    metadata: PromptMetadata = Field(default_factory=PromptMetadata)
