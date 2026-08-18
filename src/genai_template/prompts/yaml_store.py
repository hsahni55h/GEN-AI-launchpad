"""YAML-based prompt store with optional filesystem hot-reload.

Reads prompt YAML files from prompts/**/*.yaml at startup.
In dev mode, uses watchdog to detect changes and reload automatically.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import yaml
from jinja2 import BaseLoader, Environment

from genai_template.observability.logging import get_logger
from genai_template.prompts.models import PromptMetadata, PromptTemplate

logger = get_logger(__name__)


class YamlPromptStore:
    """Filesystem-based prompt store backed by YAML files."""

    def __init__(self, prompts_dir: str | Path, hot_reload: bool = False) -> None:
        self._prompts_dir = Path(prompts_dir)
        self._templates: dict[str, dict[str, PromptTemplate]] = {}  # name -> {version -> template}
        self._jinja_env = Environment(loader=BaseLoader(), autoescape=False)
        self._lock = threading.Lock()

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
        """Parse a single YAML prompt file into a PromptTemplate."""
        with open(path) as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        # Derive name from relative path (e.g., system/qa_agent)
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
        """Start a filesystem watcher for hot-reloading in dev."""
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
            logger.info("Prompt hot-reload watcher started")
        except ImportError:
            logger.warning("watchdog not installed — hot reload disabled")

    async def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a prompt by name; returns latest version if not specified."""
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
        # Return the latest version (highest by sort)
        latest_key = sorted(versions.keys())[-1]
        return versions[latest_key]

    async def list_versions(self, name: str) -> list[str]:
        """List all versions available for a prompt."""
        with self._lock:
            versions = self._templates.get(name, {})
        return sorted(versions.keys())

    async def render(self, name: str, version: str | None = None, **variables: object) -> str:
        """Render a prompt template with Jinja2 variables."""
        template = await self.get(name, version)
        jinja_template = self._jinja_env.from_string(template.template)
        return jinja_template.render(**variables)
