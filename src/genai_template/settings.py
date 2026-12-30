"""Application settings — single source of truth for configuration.

Loading order (each layer overrides the previous):
  1. config/base.yaml
  2. config/{ENV}.yaml  (selected by the ENV env var)
  3. Environment variables
  4. .env file (dev only — never committed)

Secrets (API keys, DB passwords) are *only* loaded from env vars — never YAML.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from genai_template.mcp.settings import MCPSettings

# ─── Resolve project root (two levels up from this file when installed via src layout)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config"


def _load_yaml_layers() -> dict:  # type: ignore[type-arg]
    """Merge base.yaml + {env}.yaml into a single dict."""
    env = os.getenv("ENV", "dev")
    merged: dict = {}  # type: ignore[type-arg]
    for name in ("base.yaml", f"{env}.yaml"):
        path = _CONFIG_DIR / name
        if path.exists():
            with open(path) as f:
                layer = yaml.safe_load(f) or {}
            _deep_merge(merged, layer)
    return merged


def _deep_merge(base: dict, override: dict) -> dict:  # type: ignore[type-arg]
    """Recursively merge *override* into *base* (mutates base)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


# ─── Nested settings groups ──────────────────────────────────────────────────
class APISettings(BaseSettings):
    """HTTP server settings."""

    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    api_prefix: str = "/api/v1"


class LLMSettings(BaseSettings):
    """LLM provider configuration. Secrets come from env vars only."""

    provider: Literal["azure_openai", "openai", "anthropic"] = "azure_openai"
    model_name: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: int = 60
    max_retries: int = 3

    # Azure OpenAI — populated via env vars
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-12-01-preview"
    azure_openai_deployment: str = ""

    # OpenAI direct
    openai_api_key: str = ""

    # Anthropic
    anthropic_api_key: str = ""


class DatabaseSettings(BaseSettings):
    """Postgres connection settings."""

    url: str = Field(
        default="postgresql+asyncpg://genai:genai@localhost:5432/genai_template",
        alias="DATABASE_URL",
    )
    echo: bool = False
    pool_size: int = 10
    max_overflow: int = 20
    pool_recycle: int = 3600


class RedisSettings(BaseSettings):
    """Redis connection settings."""

    url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    session_ttl_seconds: int = 1800
    max_cached_messages: int = 50


class VectorStoreSettings(BaseSettings):
    """Vector store configuration."""

    provider: Literal["azure_search", "qdrant", "in_memory"] = "azure_search"
    index_name: str = "knowledge-base"
    search_top_k: int = 5
    use_semantic_ranker: bool = True

    # Azure AI Search credentials — env vars only
    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""


class PhoenixSettings(BaseSettings):
    """Arize Phoenix / OpenTelemetry settings."""

    enabled: bool = True
    collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        alias="PHOENIX_COLLECTOR_ENDPOINT",
    )
    service_name: str = "genai-template"
    service_version: str = "0.1.0"


class PromptStoreSettings(BaseSettings):
    """Prompt store configuration.

    hot_reload: re-read prompt YAML files from disk automatically when they change (dev only).
    db_enabled: also check the database for prompt overrides, which win over the YAML files.
    """

    yaml_dir: str = "prompts"
    hot_reload: bool = False
    db_enabled: bool = False


class EmbeddingSettings(BaseSettings):
    """Embedding model configuration — used by the RAG ingestion pipeline.

    Secrets (API keys, endpoints) come from environment variables.
    The provider determines which class is used in rag/embedder.py.

    Providers:
      fake        — Doesn't call any real model, just returns zeros (default). Use with InMemoryVectorStore.
      openai      — OpenAI embeddings API. Requires LLM__OPENAI_API_KEY.
      azure_openai — Azure OpenAI embedding deployment. Requires LLM__AZURE_OPENAI_*
    """

    provider: Literal["fake", "openai", "azure_openai"] = "fake"
    model: str = "text-embedding-3-small"
    dimensions: int = 1536
    batch_size: int = 100  # texts per API call — larger = fewer calls but more memory

    # Azure OpenAI embedding deployment name (different from the LLM deployment)
    azure_deployment: str = ""

    # Credentials — populated from environment variables, same as LLM settings
    # Set via: LLM__OPENAI_API_KEY, LLM__AZURE_OPENAI_ENDPOINT, LLM__AZURE_OPENAI_API_KEY
    openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-12-01-preview"


# Environments where unsafe local-only shortcuts (auth "dev" mode, the MCP HTTP
# transport, which has no login) are allowed. Anywhere else the app refuses them.
DEV_MODE_ALLOWED_ENVS = frozenset({"dev", "test"})


class AuthSettings(BaseSettings):
    """Who is allowed to call the API.

    mode:
      api_key — the safe default. Every request must send a known key in the
                header "Authorization: Bearer <key>", or it gets a 401.
      dev     — no key needed; every request runs as one fixed "dev-user".
                Only for your own machine. The app logs a loud warning and
                refuses to start in this mode unless ENV is "dev" or "test".

    api_keys: maps a user ID to that user's secret key, for example
              {"alice": "some-long-random-string"}. The key tells the API who is
              calling, so users only see their own conversations. Keys are
              secrets: set them with the AUTH__API_KEYS environment variable
              (as JSON), never in a YAML file.
    """

    mode: Literal["api_key", "dev"] = "api_key"
    api_keys: dict[str, SecretStr] = Field(default_factory=dict)


# ─── Root settings ───────────────────────────────────────────────────────────
class Settings(BaseSettings):
    """Root application settings — aggregates all sub-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    env: str = Field(default="dev", alias="ENV")

    api: APISettings = Field(default_factory=APISettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    phoenix: PhoenixSettings = Field(default_factory=PhoenixSettings)
    prompt_store: PromptStoreSettings = Field(default_factory=PromptStoreSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)

    def __init__(self, **kwargs: object) -> None:
        # Pre-populate from YAML so pydantic-settings can overlay env vars on top
        yaml_data = _load_yaml_layers()
        merged = {**yaml_data, **kwargs}
        super().__init__(**merged)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of the application settings."""
    return Settings()
