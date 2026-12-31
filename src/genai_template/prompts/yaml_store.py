"""Reads prompts straight from the YAML files in the top-level prompts/ folder.

On startup, every *.yaml file under prompts/ gets read into memory once, so
looking up a prompt later doesn't need to touch the disk again. If hot_reload
is on (dev only), a background watcher notices when a file changes and
re-reads everything automatically — so editing a prompt takes effect without
restarting the server.

Hot reload is a dev feature. It needs the watchdog package, which comes with
the dev dependencies (`uv sync`). Without it the store works the same; it just
doesn't notice file changes. The app calls close() on shutdown to stop the
watcher.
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
    """Loads every prompt YAML file into memory and serves them from there."""

    def __init__(self, prompts_dir: str | Path, hot_reload: bool = False) -> None:
        self._prompts_dir = Path(prompts_dir)
        self._templates: dict[str, dict[str, PromptTemplate]] = {}  # name -> {version -> template}
        self._lock = threading.Lock()
        # The file watcher thread, only while hot reload is running.
        self._observer: BaseObserver | None = None

        self._load_all()

        if hot_reload:
            self._start_watcher()

    def _load_all(self) -> None:
        """Scan the prompts directory and load all YAML files."""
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

        # If the YAML file doesn't set its own "name", fall back to its file path,
        # e.g. prompts/system/qa_agent.yaml -> "system/qa_agent"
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
        """Watch the prompts folder for file changes and reload everything when one happens."""
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer

            store = self

            class _Handler(FileSystemEventHandler):
                def on_any_event(self, event: object) -> None:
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
        """Look up a prompt by name; if no version is given, return the newest one.

        Args:
            name: Name of the prompt to look up.
            version: Optional specific version to return. Default: None (the
                newest version).

        Returns:
            The matching PromptTemplate.

        Raises:
            PromptNotFoundError: If no template exists for the given name (or
                name/version combination).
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
        # "Newest" = highest version in natural order, so v10 beats v9
        # (see version_sort_key in prompts/store.py)
        latest_key = max(versions, key=version_sort_key)
        return versions[latest_key]

    async def list_versions(self, name: str) -> list[str]:
        """List all versions available for a prompt.

        Args:
            name: Name of the prompt to look up.

        Returns:
            List of available version strings, oldest first (v9 before v10).
        """
        with self._lock:
            versions = self._templates.get(name, {})
        return sorted(versions, key=version_sort_key)

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Look up a prompt, then fill in its {{ jinja }} placeholders with the given variables.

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
