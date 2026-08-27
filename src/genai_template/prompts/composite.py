"""Composite prompt store — checks DB first, falls back to YAML.

Why both? The YAML files are the "source of truth" that lives in version control
and gets reviewed like normal code. The database is an optional override on top of
that, so a prompt can be tweaked in production (e.g. by a non-engineer, from an
admin screen) without waiting for a code deploy. If a prompt exists in the
database, that version wins; otherwise we just use the YAML file.
"""

from __future__ import annotations

from jinja2 import BaseLoader, Environment

from genai_template.observability.logging import get_logger
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.models import PromptTemplate
from genai_template.prompts.yaml_store import YamlPromptStore

logger = get_logger(__name__)


class CompositePromptStore:
    """Tries the database first; if nothing's there, falls back to the YAML files."""

    def __init__(
        self,
        yaml_store: YamlPromptStore,
        db_store: DbPromptStore | None = None,
    ) -> None:
        self._yaml_store = yaml_store
        self._db_store = db_store
        self._jinja_env = Environment(loader=BaseLoader(), autoescape=False)

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Look up a prompt — a database override always wins over the YAML version."""
        if self._db_store:
            db_result = await self._db_store.get(name, version)
            if db_result:
                logger.debug("Prompt loaded from DB", name=name, version=version)
                return db_result

        return await self._yaml_store.get(name, version)

    async def list_versions(self, name: str) -> list[str]:
        """Merge versions from both stores (DB versions listed first)."""
        versions: set[str] = set()
        if self._db_store:
            versions.update(await self._db_store.list_versions(name))
        versions.update(await self._yaml_store.list_versions(name))
        return sorted(versions)

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt (DB-first, YAML-fallback) and fill in its {{ jinja }} placeholders."""
        template = await self.get(name, version)
        jinja_template = self._jinja_env.from_string(template.template)
        return jinja_template.render(**variables)
