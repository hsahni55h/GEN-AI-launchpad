"""The prompt store the app uses: database overrides first, then YAML files.

What it is:
    A prompt store gives you prompt text by name (e.g. "system/qa_agent"),
    picks the right version, and fills in its {{ placeholders }}. This one
    combines two stores. The YAML files in prompts/ are the main copy, kept
    in git and reviewed like code. The database is an optional override, so a
    prompt can be changed in production without a deploy. If a prompt is in
    the database, that copy wins.

When to use it:
    Whenever code needs a prompt. Agents get it as ctx.deps.prompt_store.

How to use it:
    Database overrides are off by default; turn them on with
    PROMPT_STORE__DB_ENABLED=true. PROMPT_STORE__YAML_DIR and
    PROMPT_STORE__HOT_RELOAD control the files.

        system_prompt = await ctx.deps.prompt_store.render("system/qa_agent")

How to change it:
    To add a new prompt, add a YAML file under prompts/. To load prompts from
    somewhere else, write a class with the PromptStore methods (see store.py)
    and use it in build_prompt_store() or containers.py.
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
    """Look a prompt up in the database first, then in the YAML files."""

    def __init__(
        self,
        yaml_store: YamlPromptStore,
        db_store: DbPromptStore | None = None,
    ) -> None:
        """Keep both stores. With db_store=None only the files are used."""
        self._yaml_store = yaml_store
        self._db_store = db_store

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Return a prompt; a database copy wins over the YAML file.

        With version=None you get the newest version.

        Raises:
            PromptNotFoundError: If neither store has the prompt.
        """
        if self._db_store:
            db_result = await self._db_store.get(name, version)
            if db_result:
                logger.debug("Prompt loaded from DB", name=name, version=version)
                return db_result

        return await self._yaml_store.get(name, version)

    async def list_versions(self, name: str) -> list[str]:
        """Return the versions found in either store, oldest first (v9 before v10).

        A version found in both stores is listed once.
        """
        versions: set[str] = set()
        if self._db_store:
            versions.update(await self._db_store.list_versions(name))
        versions.update(await self._yaml_store.list_versions(name))
        return sorted(versions, key=version_sort_key)

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt and fill in its {{ placeholders }} with `variables`.

        Filling in is done safely (see rendering.py): a template can't run
        code, and a missing variable is an error.

        Example:
            text = await store.render("user/qa_user_template", user_message="Hi")
        """
        template = await self.get(name, version)
        return render_prompt(template.template, **variables)


def build_prompt_store(
    yaml_store: YamlPromptStore,
    db_store: DbPromptStore,
    db_enabled: bool,
) -> CompositePromptStore:
    """Build the app's prompt store; containers.py calls this once.

    Args:
        yaml_store: Reads the prompt files.
        db_store: Reads database overrides.
        db_enabled: The PROMPT_STORE__DB_ENABLED setting. If False, the
            database is never asked for prompts.
    """
    return CompositePromptStore(yaml_store=yaml_store, db_store=db_store if db_enabled else None)
