"""Read prompt overrides from a database table.

This lets someone change a prompt's wording (for example from an admin
screen) and have it used right away, without editing a YAML file and
redeploying. Rows live in the prompt_versions table (see
persistence/models.py); only rows with is_active=True are used.
CompositePromptStore asks this store first when PROMPT_STORE__DB_ENABLED=true.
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
    """Read prompts from the prompt_versions table. Only active rows are used."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        """Keep the factory that opens database sessions."""
        self._session_factory = session_factory

    async def get(self, name: str, version: str | None = None) -> PromptTemplate | None:
        """Return a prompt from the database, or None if there is no active row.

        version=None means the most recently created active version. None tells
        CompositePromptStore to use the YAML file instead.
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
        """Return the active versions of a prompt, oldest created first."""
        async with self._session_factory() as session:
            stmt = (
                select(PromptVersion.version)
                .where(PromptVersion.name == name, PromptVersion.is_active.is_(True))
                .order_by(PromptVersion.created_at)
            )
            result = await session.execute(stmt)
            return [row[0] for row in result.all()]

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a database prompt and fill in its {{ placeholders }} safely.

        Raises:
            PromptNotFoundError: If there is no active row for this name and
                version.
        """
        template = await self.get(name, version)
        if not template:
            from genai_template.exceptions import PromptNotFoundError

            raise PromptNotFoundError(f"Prompt not found in DB: {name}")

        return render_prompt(template.template, **variables)
