"""Tests for how settings are loaded.

The rule under test: environment variable > .env file > default in code.
Each test writes its own small .env file in a temporary folder and passes it
to Settings with `_env_file=...`, so a developer's real .env never matters.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from genai_template.settings import (
    ENV_FILE,
    PROJECT_ROOT,
    SHORT_NAMES,
    Settings,
    get_settings,
)

SECTIONS = tuple(name.upper() for name in Settings.model_fields if name != "env")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove every settings variable from the process environment.

    Other tests set some (for example DATABASE_URL), and these tests need to
    start from nothing to prove where each value came from.
    """
    for name in list(os.environ):
        upper = name.upper()
        if upper == "ENV" or upper in SHORT_NAMES or upper.startswith(SECTIONS):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def write_env_file(folder: Path, text: str) -> Path:
    """Write a .env file with the given lines and return its path."""
    path = folder / ".env"
    path.write_text(text)
    return path


# ─── Precedence: environment > .env > default ────────────────────────────────


@pytest.mark.parametrize(
    ("variable", "env_file_value", "process_value", "read"),
    [
        # A nested choice, a number, and a short name.
        ("LLM__MODEL", "anthropic:claude-x", "groq:llama-x", lambda s: s.llm.model),
        ("API__PORT", "9001", "9002", lambda s: str(s.api.port)),
        (
            "DATABASE_URL",
            "sqlite:///from-file.db",
            "sqlite:///from-env.db",
            lambda s: s.database.url,
        ),
    ],
)
def test_env_file_beats_default_and_environment_beats_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    env_file_value: str,
    process_value: str,
    read: Callable[[Settings], str],
) -> None:
    env_file = write_env_file(tmp_path, f"{variable}={env_file_value}\n")

    assert read(Settings(_env_file=None)) != env_file_value  # the default

    assert read(Settings(_env_file=env_file)) == env_file_value

    monkeypatch.setenv(variable, process_value)
    assert read(Settings(_env_file=env_file)) == process_value


def test_short_name_in_environment_beats_long_name_in_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = write_env_file(tmp_path, "DATABASE__URL=sqlite:///from-file.db\n")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///from-env.db")
    assert Settings(_env_file=env_file).database.url == "sqlite:///from-env.db"


def test_long_name_beats_short_name_in_the_same_place(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://short:6379/0")
    monkeypatch.setenv("REDIS__URL", "redis://long:6379/0")
    assert Settings(_env_file=None).redis.url == "redis://long:6379/0"


def test_every_short_name_reaches_its_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for short_name in SHORT_NAMES:
        monkeypatch.setenv(short_name, f"value-of-{short_name}")
    settings = Settings(_env_file=None).model_dump()
    for short_name, long_name in SHORT_NAMES.items():
        section, field = long_name.lower().split("__")
        assert settings[section][field] == f"value-of-{short_name}"


def test_embedding_reuses_llm_key_unless_it_has_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__MODEL", "openai:gpt-4o")
    monkeypatch.setenv("LLM__API_KEY", "sk-shared")
    monkeypatch.setenv("EMBEDDING__MODEL", "openai:text-embedding-3-small")
    assert Settings(_env_file=None).embedding.api_key == "sk-shared"
    monkeypatch.setenv("EMBEDDING__API_KEY", "sk-embedding")
    assert Settings(_env_file=None).embedding.api_key == "sk-embedding"


def test_keys_and_addresses_lose_stray_spaces_and_newlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A key pasted with a trailing newline is not a valid HTTP header, so
    # every LLM call would fail.
    monkeypatch.setenv("LLM__MODEL", " openai:gpt-4o\n")
    monkeypatch.setenv("LLM__API_KEY", "  sk-pasted\r\n")
    monkeypatch.setenv("LLM__BASE_URL", "http://localhost:11434/v1 \n")
    monkeypatch.setenv("EMBEDDING__MODEL", "openai:text-embedding-3-small\n")
    monkeypatch.setenv("VECTOR_STORE__AZURE_SEARCH_API_KEY", "search-key\n")
    monkeypatch.setenv("AUTH__API_KEYS", '{"alice": " alice-key\\n"}')
    settings = Settings(_env_file=None)
    assert settings.llm.model == "openai:gpt-4o"
    assert settings.llm.api_key == "sk-pasted"
    assert settings.llm.base_url == "http://localhost:11434/v1"
    assert settings.embedding.api_key == "sk-pasted"  # copied after trimming
    assert settings.vector_store.azure_search_api_key == "search-key"
    assert settings.auth.api_keys["alice"].get_secret_value() == "alice-key"


def test_embedding_never_gets_the_key_of_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Anthropic chat key must not be sent to OpenAI for embeddings."""
    monkeypatch.setenv("LLM__MODEL", "anthropic:claude-x")
    monkeypatch.setenv("LLM__API_KEY", "anthropic-key")
    monkeypatch.setenv("EMBEDDING__MODEL", "openai:text-embedding-3-small")
    assert Settings(_env_file=None).embedding.api_key == ""


# ─── Project root, not the current folder ────────────────────────────────────


def test_env_file_and_prompts_are_found_from_the_project_root() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert ENV_FILE == PROJECT_ROOT / ".env"
    assert Settings(_env_file=None).prompt_store.yaml_dir == PROJECT_ROOT / "prompts"


def test_root_env_file_is_used_when_started_from_another_folder(tmp_path: Path) -> None:
    """Start Python from an unrelated folder and check the root .env still applies.

    A copy of the package goes into a fake project folder with its own .env,
    so the real project folder is never touched.
    """
    project = tmp_path / "project"
    shutil.copytree(
        PROJECT_ROOT / "src" / "genai_template",
        project / "src" / "genai_template",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    write_env_file(project, "API__PORT=9123\nLLM__MODEL=anthropic:claude-x\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    write_env_file(elsewhere, "API__PORT=1111\n")  # a decoy that must be ignored

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(project / "src")
    script = (
        "from genai_template.settings import Settings; s = Settings(); "
        "print(s.api.port, s.llm.model, s.prompt_store.yaml_dir)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=elsewhere,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["9123", "anthropic:claude-x", str(project / "prompts")]


# ─── Allowed values and safe defaults ────────────────────────────────────────


@pytest.mark.parametrize("env", ["dev", "prod", "test"])
def test_env_accepts_dev_prod_and_test(env: str) -> None:
    assert Settings(_env_file=None, ENV=env).env == env


@pytest.mark.parametrize("env", ["staging", "production", ""])
def test_env_rejects_anything_else(env: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ENV=env)


def test_safe_defaults_when_nothing_is_set() -> None:
    settings = Settings(_env_file=None)
    assert settings.env == "prod"
    assert settings.auth.mode == "api_key"
    assert settings.api.debug is False


def test_env_example_gives_a_working_laptop_setup() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert settings.env == "dev"
    assert settings.auth.mode == "dev"
    assert settings.llm.model.startswith("openai:")


# ─── One shared settings object ──────────────────────────────────────────────


def test_container_uses_the_shared_settings_object() -> None:
    from genai_template.containers import ApplicationContainer

    assert ApplicationContainer().settings() is get_settings()


def test_app_and_container_share_one_settings_object(monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_template.main import create_app

    monkeypatch.setenv("ENV", "test")
    monkeypatch.setenv("PHOENIX__ENABLED", "false")
    monkeypatch.setenv("LLM__MODEL", "test")

    app = create_app()
    assert app.state.settings is get_settings()
    assert app.state.container.settings() is app.state.settings

    own_settings = Settings(
        _env_file=None, ENV="test", phoenix={"enabled": False}, llm={"model": "test"}
    )
    app = create_app(own_settings)
    assert app.state.container.settings() is own_settings
