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

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

logger = get_logger(__name__)


class DbPromptStore:
    """Postgres-backed prompt store with versioning support."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get(self, name: str, version: str | None = None) -> PromptTemplate | None:
        """Look up a prompt in the database. Returns None if it isn't there —
        that's the signal CompositePromptStore uses to fall back to YAML."""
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
        """List every active version of a prompt stored in the database."""
        async with self._session_factory() as session:
            stmt = (
                select(PromptVersion.version)
                .where(PromptVersion.name == name, PromptVersion.is_active.is_(True))
                .order_by(PromptVersion.created_at)
            )
            result = await session.execute(stmt)
            return [row[0] for row in result.all()]

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a database-stored prompt and fill in its {{ jinja }} placeholders."""
        from jinja2 import BaseLoader, Environment

        template = await self.get(name, version)
        if not template:
            from genai_template.exceptions import PromptNotFoundError

            raise PromptNotFoundError(f"Prompt not found in DB: {name}")

        env = Environment(loader=BaseLoader(), autoescape=False)
        jinja_template = env.from_string(template.template)
        return jinja_template.render(**variables)
