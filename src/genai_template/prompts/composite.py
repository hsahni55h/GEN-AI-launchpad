"""Composite prompt store — checks DB first, falls back to YAML.

Why both? The YAML files are the "source of truth" that lives in version control
and gets reviewed like normal code. The database is an optional override on top of
that, so a prompt can be tweaked in production (e.g. by a non-engineer, from an
admin screen) without waiting for a code deploy. If a prompt exists in the
database, that version wins; otherwise we just use the YAML file.

The database part is switched on with PROMPT_STORE__DB_ENABLED=true. When it is
off (the default) the database is never queried; build_prompt_store() at the
bottom of this file does that wiring.
"""

from __future__ import annotations

from genai_template.observability.logging import get_logger
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.models import PromptTemplate
from genai_template.prompts.rendering import render_prompt
from genai_template.prompts.store import version_sort_key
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

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Look up a prompt — a database override always wins over the YAML version.

        Args:
            name: Name of the prompt to look up.
            version: Optional specific version to look up. Default: None (the
                newest version).

        Returns:
            The matching PromptTemplate, from the DB if present, else YAML.
        """
        if self._db_store:
            db_result = await self._db_store.get(name, version)
            if db_result:
                logger.debug("Prompt loaded from DB", name=name, version=version)
                return db_result

        return await self._yaml_store.get(name, version)

    async def list_versions(self, name: str) -> list[str]:
        """Merge the versions from both stores into one list, oldest first.

        A version found in both stores is listed once. The order is the
        natural one from version_sort_key() (v9 before v10).

        Args:
            name: Name of the prompt to look up.

        Returns:
            The union of DB and YAML version strings, oldest first.
        """
        versions: set[str] = set()
        if self._db_store:
            versions.update(await self._db_store.list_versions(name))
        versions.update(await self._yaml_store.list_versions(name))
        return sorted(versions, key=version_sort_key)

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt (DB-first, YAML-fallback) and fill in its {{ jinja }} placeholders.

        Args:
            name: Name of the prompt to look up.
            version: Optional specific version to use. Default: None (the
                newest version).
            **variables: Values to substitute into the prompt's Jinja2
                placeholders.

        Returns:
            The rendered prompt text.

        Rendering runs in a sandbox (see prompts/rendering.py), so a template
        cannot run code on the server, and a missing variable is an error.
        """
        template = await self.get(name, version)
        return render_prompt(template.template, **variables)


def build_prompt_store(
    yaml_store: YamlPromptStore,
    db_store: DbPromptStore,
    db_enabled: bool,
) -> CompositePromptStore:
    """Build the app's prompt store, honouring PROMPT_STORE__DB_ENABLED.

    Called once by the dependency container (containers.py).

    Args:
        yaml_store: The prompt files from prompts/.
        db_store: The database prompt store.
        db_enabled: True = database prompts win over the files.
            False = only the files are used and the database is never queried.

    Returns:
        A CompositePromptStore, with or without the database part.
    """
    return CompositePromptStore(yaml_store=yaml_store, db_store=db_store if db_enabled else None)
