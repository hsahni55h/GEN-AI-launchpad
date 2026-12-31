"""Read prompts from the YAML files in the top-level prompts/ folder.

Every *.yaml file under the folder (PROMPT_STORE__YAML_DIR) is read into
memory once at startup, so later lookups don't touch the disk. A prompt's
name is its "name" field, or else its path, e.g. prompts/system/qa_agent.yaml
-> "system/qa_agent".

With PROMPT_STORE__HOT_RELOAD=true (for development), a background watcher
re-reads the files when one changes, so edits work without a restart. This
needs the watchdog package, which comes with the dev dependencies (`uv sync`);
without it the store still works but doesn't notice changes. The app calls
close() on shutdown to stop the watcher.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from genai_template.observability.logging import get_logger
from genai_template.prompts.models import PromptMetadata, PromptTemplate
from genai_template.prompts.rendering import render_prompt
from genai_template.prompts.store import version_sort_key

if TYPE_CHECKING:
    from watchdog.observers.api import BaseObserver

logger = get_logger(__name__)


class YamlPromptStore:
    """Load every prompt YAML file into memory and serve prompts from there."""

    def __init__(self, prompts_dir: str | Path, hot_reload: bool = False) -> None:
        """Load all prompt files now, and start the file watcher if hot_reload is on."""
        self._prompts_dir = Path(prompts_dir)
        self._templates: dict[str, dict[str, PromptTemplate]] = {}  # name -> {version -> template}
        # The watcher reloads on its own thread while requests read the prompts.
        self._lock = threading.Lock()
        # Set only while hot reload is running.
        self._observer: BaseObserver | None = None

        self._load_all()

        if hot_reload:
            self._start_watcher()

    def _load_all(self) -> None:
        """Read every YAML file in the folder. A file that fails to load is logged and skipped."""
        templates: dict[str, dict[str, PromptTemplate]] = {}
        if not self._prompts_dir.exists():
            logger.warning("Prompts directory not found", path=str(self._prompts_dir))
            self._templates = templates
            return

        for yaml_path in self._prompts_dir.rglob("*.yaml"):
            try:
                template = self._parse_file(yaml_path)
                if template.name not in templates:
                    templates[template.name] = {}
                templates[template.name][template.version] = template
            except Exception:
                logger.exception("Failed to load prompt", path=str(yaml_path))

        with self._lock:
            self._templates = templates
        logger.info("Loaded prompts from YAML", count=sum(len(v) for v in templates.values()))

    def _parse_file(self, path: Path) -> PromptTemplate:
        """Read one YAML file and turn it into a PromptTemplate."""
        with open(path) as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        # Without a "name" field, the path is the name:
        # prompts/system/qa_agent.yaml -> "system/qa_agent" (Windows backslashes become "/").
        rel = path.relative_to(self._prompts_dir).with_suffix("")
        name = str(rel).replace("\\", "/")

        return PromptTemplate(
            name=data.get("name", name),
            version=data.get("version", "v1"),
            template=data.get("template", ""),
            model_hints=data.get("model_hints", {}),
            metadata=PromptMetadata(**data.get("metadata", {})),
        )

    def _start_watcher(self) -> None:
        """Start a background watcher that reloads all files when any file in the folder changes."""
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer

            store = self

            class _Handler(FileSystemEventHandler):
                """Reload every prompt file on any change in the folder."""

                def on_any_event(self, event: object) -> None:
                    """Reload all prompts."""
                    logger.debug("Prompt file changed, reloading")
                    store._load_all()

            observer = Observer()
            observer.schedule(_Handler(), str(self._prompts_dir), recursive=True)
            observer.daemon = True
            observer.start()
            self._observer = observer
            logger.info("Prompt hot-reload watcher started")
        except ImportError:
            logger.warning(
                "Prompt hot reload is off: the watchdog package is not installed. "
                "It comes with the dev dependencies (uv sync)."
            )

    def close(self) -> None:
        """Stop the file watcher, if one is running. Safe to call more than once."""
        observer, self._observer = self._observer, None
        if observer is not None:
            observer.stop()
            observer.join(timeout=5)
            logger.info("Prompt hot-reload watcher stopped")

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Return a prompt by name; version=None means the newest version.

        Raises:
            PromptNotFoundError: If there is no prompt with this name and version.
        """
        with self._lock:
            versions = self._templates.get(name)
        if not versions:
            from genai_template.exceptions import PromptNotFoundError

            raise PromptNotFoundError(f"Prompt not found: {name}")
        if version:
            template = versions.get(version)
            if not template:
                from genai_template.exceptions import PromptNotFoundError

                raise PromptNotFoundError(f"Prompt {name} version {version} not found")
            return template
        # Natural order, so v10 counts as newer than v9.
        latest_key = max(versions, key=version_sort_key)
        return versions[latest_key]

    async def list_versions(self, name: str) -> list[str]:
        """Return the versions of a prompt, oldest first (v9 before v10)."""
        with self._lock:
            versions = self._templates.get(name, {})
        return sorted(versions, key=version_sort_key)

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt and fill in its {{ placeholders }} safely (see rendering.py)."""
        template = await self.get(name, version)
        return render_prompt(template.template, **variables)
