"""Unit tests for the prompt store."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest
import yaml
from jinja2.exceptions import SecurityError, UndefinedError

from genai_template.exceptions import PromptNotFoundError
from genai_template.main import create_app
from genai_template.prompts.composite import CompositePromptStore
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.models import PromptTemplate
from genai_template.prompts.rendering import render_prompt
from genai_template.prompts.store import version_sort_key
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.settings import Settings


@pytest.fixture
def prompt_dir(tmp_path: Path) -> Path:
    """Create a temporary prompts directory with test YAML files."""
    system_dir = tmp_path / "system"
    system_dir.mkdir()

    prompt_data = {
        "name": "system/test_agent",
        "version": "v1",
        "template": "You are a {{ role }}. Help with {{ task }}.",
        "model_hints": {"temperature": 0.1},
        "metadata": {"author": "test", "description": "Test prompt"},
    }

    with open(system_dir / "test_agent.yaml", "w") as f:
        yaml.dump(prompt_data, f)

    return tmp_path


@pytest.mark.asyncio
async def test_yaml_store_loads_prompts(prompt_dir: Path) -> None:
    """Verify prompts are loaded from YAML files on initialization."""
    store = YamlPromptStore(prompts_dir=prompt_dir, hot_reload=False)

    template = await store.get("system/test_agent")
    assert template.name == "system/test_agent"
    assert template.version == "v1"
    assert "{{ role }}" in template.template


@pytest.mark.asyncio
async def test_yaml_store_renders_template(prompt_dir: Path) -> None:
    """Verify Jinja2 rendering works with variables."""
    store = YamlPromptStore(prompts_dir=prompt_dir, hot_reload=False)

    rendered = await store.render("system/test_agent", role="assistant", task="coding")
    assert "You are a assistant" in rendered
    assert "Help with coding" in rendered


@pytest.mark.asyncio
async def test_yaml_store_raises_on_missing() -> None:
    """Verify PromptNotFoundError is raised for non-existent prompts."""
    with tempfile.TemporaryDirectory() as tmp:
        store = YamlPromptStore(prompts_dir=tmp, hot_reload=False)

        with pytest.raises(PromptNotFoundError):
            await store.get("nonexistent/prompt")


@pytest.mark.asyncio
async def test_yaml_store_list_versions(prompt_dir: Path) -> None:
    """Verify listing versions for a prompt."""
    store = YamlPromptStore(prompts_dir=prompt_dir, hot_reload=False)

    versions = await store.list_versions("system/test_agent")
    assert "v1" in versions


@pytest.mark.parametrize(
    ("versions", "expected"),
    [
        (["v10", "v9", "v2", "v1"], ["v1", "v2", "v9", "v10"]),
        (["v1.10", "v1.9", "v1.2"], ["v1.2", "v1.9", "v1.10"]),
        (["v2-beta", "v2", "v10"], ["v2", "v2-beta", "v10"]),
        (["beta", "alpha", "v1"], ["alpha", "beta", "v1"]),
    ],
)
def test_versions_sort_naturally(versions: list[str], expected: list[str]) -> None:
    assert sorted(versions, key=version_sort_key) == expected


@pytest.mark.asyncio
async def test_yaml_store_picks_v10_over_v9(tmp_path: Path) -> None:
    for version in ("v9", "v10"):
        prompt = {"name": "p", "version": version, "template": f"I am {version}"}
        (tmp_path / f"p_{version}.yaml").write_text(yaml.dump(prompt))
    store = YamlPromptStore(prompts_dir=tmp_path, hot_reload=False)

    assert (await store.get("p")).version == "v10"
    assert await store.list_versions("p") == ["v9", "v10"]


# ─── Sandboxed rendering (#34) ───────────────────────────────────────────────
# This payload runs a shell command when rendered by a normal Jinja2
# Environment. Every prompt store must refuse it.
SSTI_PAYLOAD = "{{ cycler.__init__.__globals__.os.popen('id').read() }}"


@pytest.fixture
def evil_prompt_dir(tmp_path: Path) -> Path:
    """A prompts directory holding one malicious template."""
    with open(tmp_path / "evil.yaml", "w") as f:
        yaml.dump({"name": "evil", "version": "v1", "template": SSTI_PAYLOAD}, f)
    return tmp_path


def test_render_prompt_blocks_code_execution() -> None:
    with pytest.raises(SecurityError):
        render_prompt(SSTI_PAYLOAD)


def test_render_prompt_rejects_missing_variables() -> None:
    with pytest.raises(UndefinedError):
        render_prompt("Hello {{ name }}")


def test_render_prompt_allows_optional_variables_with_is_defined() -> None:
    template = "Hi{% if extra is defined %} {{ extra }}{% endif %}"
    assert render_prompt(template) == "Hi"
    assert render_prompt(template, extra="there") == "Hi there"


@pytest.mark.asyncio
async def test_yaml_store_blocks_code_execution(evil_prompt_dir: Path) -> None:
    store = YamlPromptStore(prompts_dir=evil_prompt_dir, hot_reload=False)
    with pytest.raises(SecurityError):
        await store.render("evil")


@pytest.mark.asyncio
async def test_composite_store_blocks_code_execution(evil_prompt_dir: Path) -> None:
    store = CompositePromptStore(YamlPromptStore(prompts_dir=evil_prompt_dir, hot_reload=False))
    with pytest.raises(SecurityError):
        await store.render("evil")


@pytest.mark.asyncio
async def test_db_store_blocks_code_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """A template edited in the database is the main risk, so test it directly."""
    store = DbPromptStore(session_factory=None)  # type: ignore[arg-type]

    async def fake_get(name: str, version: str | None = None) -> PromptTemplate:
        return PromptTemplate(name=name, version="v1", template=SSTI_PAYLOAD)

    monkeypatch.setattr(store, "get", fake_get)
    with pytest.raises(SecurityError):
        await store.render("evil")


@pytest.mark.asyncio
async def test_shipped_user_template_renders_without_optional_context() -> None:
    store = YamlPromptStore(prompts_dir=Path(__file__).parents[2] / "prompts", hot_reload=False)
    rendered = await store.render("user/qa_user_template", user_message="What is RAG?")
    assert "What is RAG?" in rendered
    assert "Additional Context" not in rendered


# ─── PROMPT_STORE__DB_ENABLED wiring (containers.py) ─────────────────────────


def _container_with(database_url: str, db_enabled: bool):  # type: ignore[no-untyped-def]
    from dependency_injector import providers

    from genai_template.containers import ApplicationContainer
    from genai_template.settings import Settings

    container = ApplicationContainer()
    settings = Settings.model_validate(
        {
            "ENV": "test",
            "database": {"url": database_url},
            "prompt_store": {"db_enabled": db_enabled},
        }
    )
    container.settings.override(providers.Object(settings))
    return container


async def test_db_disabled_never_queries_the_database(tmp_path: Path) -> None:
    """With db_enabled=false the prompt comes from the file, even with no tables.

    The database below is empty (no prompt_versions table), so any query would fail.
    """
    container = _container_with(f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}", db_enabled=False)
    try:
        template = await container.prompt_store().get("system/qa_agent")
        assert template.version  # loaded from prompts/system/qa_agent.yaml
    finally:
        await container.db_engine().dispose()


async def test_db_enabled_prefers_the_database_version(migrated_database_url: str) -> None:
    from genai_template.persistence.models import PromptVersion

    container = _container_with(migrated_database_url, db_enabled=True)
    try:
        async with container.db_session_factory()() as session:
            session.add(
                PromptVersion(name="system/qa_agent", version="db-1", template="From the DB.")
            )
            await session.commit()

        template = await container.prompt_store().get("system/qa_agent")
        assert template.version == "db-1"
        assert template.template == "From the DB."
    finally:
        await container.db_engine().dispose()


# ─── Hot reload watcher (bug 55) ─────────────────────────────────────────────


async def test_store_works_without_watchdog(
    prompt_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With watchdog missing, hot reload is simply off and prompts still load."""
    # A None entry in sys.modules makes "import watchdog..." raise ImportError.
    monkeypatch.setitem(sys.modules, "watchdog.events", None)
    monkeypatch.setitem(sys.modules, "watchdog.observers", None)

    store = YamlPromptStore(prompts_dir=prompt_dir, hot_reload=True)

    assert store._observer is None
    assert await store.list_versions("system/test_agent") == ["v1"]
    store.close()  # nothing to stop, still fine


def test_close_stops_the_watcher(prompt_dir: Path) -> None:
    store = YamlPromptStore(prompts_dir=prompt_dir, hot_reload=True)
    observer = store._observer
    assert observer is not None and observer.is_alive()

    store.close()

    assert not observer.is_alive()
    assert store._observer is None
    store.close()  # safe to call twice


async def test_app_shutdown_stops_the_watcher(prompt_dir: Path) -> None:
    settings = Settings(
        ENV="test",
        phoenix={"enabled": False},
        llm={"model": "test"},
        prompt_store={"yaml_dir": prompt_dir, "hot_reload": True},
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        observer = app.state.container.yaml_prompt_store()._observer
        assert observer is not None and observer.is_alive()

    assert not observer.is_alive()
