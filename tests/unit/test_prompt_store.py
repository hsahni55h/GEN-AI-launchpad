"""Unit tests for the prompt store."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml
from jinja2.exceptions import SecurityError, UndefinedError

from genai_template.exceptions import PromptNotFoundError
from genai_template.prompts.composite import CompositePromptStore
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.models import PromptTemplate
from genai_template.prompts.rendering import render_prompt
from genai_template.prompts.yaml_store import YamlPromptStore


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
