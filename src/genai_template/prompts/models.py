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
    """A versioned prompt template with Jinja2 content and model hints."""

    name: str
    version: str = "v1"
    template: str
    model_hints: dict[str, object] = Field(default_factory=dict)
    metadata: PromptMetadata = Field(default_factory=PromptMetadata)
