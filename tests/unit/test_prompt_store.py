"""Unit tests for the prompt store."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from genai_template.exceptions import PromptNotFoundError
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
