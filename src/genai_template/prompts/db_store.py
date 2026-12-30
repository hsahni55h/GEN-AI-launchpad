"""Reads prompts from a database table instead of a file.

This exists so someone (e.g. a product manager) can change a prompt's wording
from an admin screen and have it take effect immediately, without an engineer
editing a YAML file and redeploying the app. CompositePromptStore checks this
store first, and only falls back to the YAML file if nothing's here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from genai_template.observability.logging import get_logger
from genai_template.persistence.models import PromptVersion
from genai_template.prompts.models import PromptMetadata, PromptTemplate
from genai_template.prompts.rendering import render_prompt

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

logger = get_logger(__name__)


class DbPromptStore:
    """Postgres-backed prompt store with versioning support."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get(self, name: str, version: str | None = None) -> PromptTemplate | None:
        """Look up a prompt in the database.

        Returns None if it isn't there — that's the signal CompositePromptStore
        uses to fall back to YAML.

        Args:
            name: Name of the prompt to look up.
            version: Optional specific version to look up. Default: None (the
                most recently created active version).

        Returns:
            The matching PromptTemplate, or None if no active row is found.
        """
        async with self._session_factory() as session:
            stmt = select(PromptVersion).where(
                PromptVersion.name == name,
                PromptVersion.is_active.is_(True),
            )
            if version:
                stmt = stmt.where(PromptVersion.version == version)
            else:
                stmt = stmt.order_by(PromptVersion.created_at.desc())

            result = await session.execute(stmt.limit(1))
            row = result.scalar_one_or_none()

            if not row:
                return None

            return PromptTemplate(
                name=row.name,
                version=row.version,
                template=row.template,
                model_hints=row.model_hints or {},
                metadata=PromptMetadata(**(row.metadata_ or {})),
            )

    async def list_versions(self, name: str) -> list[str]:
        """List every active version of a prompt stored in the database.

        Args:
            name: Name of the prompt to look up.

        Returns:
            List of active version strings, ordered by creation time.
        """
        async with self._session_factory() as session:
            stmt = (
                select(PromptVersion.version)
                .where(PromptVersion.name == name, PromptVersion.is_active.is_(True))
                .order_by(PromptVersion.created_at)
            )
            result = await session.execute(stmt)
            return [row[0] for row in result.all()]

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a database-stored prompt and fill in its {{ jinja }} placeholders.

        Args:
            name: Name of the prompt to look up.
            version: Optional specific version to use. Default: None (the
                most recently created active version).
            **variables: Values to substitute into the prompt's Jinja2
                placeholders.

        Returns:
            The rendered prompt text.

        Raises:
            PromptNotFoundError: If no active row exists for the given name
                (or name/version combination).

        Rendering runs in a sandbox (see prompts/rendering.py), so a template
        cannot run code on the server, and a missing variable is an error.
        """
        template = await self.get(name, version)
        if not template:
            from genai_template.exceptions import PromptNotFoundError

            raise PromptNotFoundError(f"Prompt not found in DB: {name}")

        return render_prompt(template.template, **variables)
