"""Application settings: every setting the app reads, in one place.

HOW SETTINGS ARE LOADED
───────────────────────────────────────────────────────────────────────────────
Every setting has a sensible default written in this file. You can change any
of them with an environment variable. There is one simple rule for who wins:

    1. an environment variable set in your shell or by your platform   (wins)
    2. a line in the `.env` file in the project root
    3. the default written in this file                                (loses)

(Tests may also pass values straight into `Settings(...)`; those beat everything.)

Copy `.env.example` to `.env` to get a ready-made local setup. The `.env` file
is always read from the project root, so it works no matter which folder you
start the app from. It holds secrets, so it is never committed to git.

HOW VARIABLES ARE NAMED
───────────────────────────────────────────────────────────────────────────────
Settings are grouped in sections (llm, database, auth, ...). The variable name
is the section name, two underscores, then the setting name, all in capitals:

    LLM__MODEL=openai:gpt-4o      ->  settings.llm.model
    API__PORT=9000                ->  settings.api.port
    AUTH__MODE=dev                ->  settings.auth.mode

Lists and dicts are written as JSON, e.g.
API__CORS_ORIGINS='["http://localhost:3000"]'.

A few well-known short names also work, because most tools and tutorials use
them. Each one is just another name for one setting (see SHORT_NAMES below):

    DATABASE_URL    is the same as  DATABASE__URL
    REDIS_URL       is the same as  REDIS__URL

If both names are set in the same place, the long name wins.

AI provider keys are the exception: put the key in LLM__API_KEY. A provider's
own variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...) also works, but only as a
real environment variable, because the provider reads it itself and the app
does not copy it out of .env (see llm/factory.py).

ENVIRONMENTS
───────────────────────────────────────────────────────────────────────────────
ENV is "dev" (your laptop), "prod" (a real deployment) or "test" (automated
tests). The default is "prod", so a forgotten setting never switches on a
local-only shortcut in a real deployment.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from genai_template.mcp.settings import MCPSettings

# The folder that holds pyproject.toml, .env and prompts/. This file lives in
# <root>/src/genai_template/settings.py, so the root is three folders up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# The .env file is always read from the project root, never from the folder the
# app happens to be started in.
ENV_FILE = PROJECT_ROOT / ".env"

# Familiar short variable names, and the long name each one stands for.
SHORT_NAMES: dict[str, str] = {
    "AZURE_SEARCH_ENDPOINT": "VECTOR_STORE__AZURE_SEARCH_ENDPOINT",
    "AZURE_SEARCH_API_KEY": "VECTOR_STORE__AZURE_SEARCH_API_KEY",
    "DATABASE_URL": "DATABASE__URL",
    "REDIS_URL": "REDIS__URL",
    "PHOENIX_COLLECTOR_ENDPOINT": "PHOENIX__COLLECTOR_ENDPOINT",
}

# Environments where unsafe local-only shortcuts (auth "dev" mode, the MCP HTTP
# transport, which has no login) are allowed. Anywhere else the app refuses them.
DEV_MODE_ALLOWED_ENVS = frozenset({"dev", "test"})


# ─── Settings sections ───────────────────────────────────────────────────────
# Each section is a plain pydantic model. Only the root Settings class below
# reads the environment and .env, and it fills in every section from there.


class APISettings(BaseModel):
    """The web server. Variables start with API__."""

    # Network address to listen on. 0.0.0.0 means "all network interfaces".
    host: str = "0.0.0.0"
    # Port to listen on.
    port: int = 8000
    # Debug mode turns on the /docs and /redoc pages. Keep it off in production.
    debug: bool = False
    # Web pages (origins) allowed to call this API from a browser.
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    # Let browsers send cookies with cross-site calls. This API logs in with
    # the Authorization header, which doesn't need it, so it is off.
    cors_allow_credentials: bool = False
    # Every API route starts with this path.
    api_prefix: str = "/api/v1"

    @model_validator(mode="after")
    def _no_wildcard_origin_with_credentials(self) -> APISettings:
        """Refuse "*" (any web page) together with cookies.

        That would let any website make logged-in calls for a visitor, and
        browsers reject it anyway. List the real origins instead.
        """
        if self.cors_allow_credentials and "*" in self.cors_origins:
            raise ValueError(
                'API__CORS_ORIGINS can\'t contain "*" while API__CORS_ALLOW_CREDENTIALS '
                "is true. List the exact web pages instead, e.g. "
                "'[\"https://app.example.com\"]', or turn credentials off."
            )
        return self


class LLMSettings(BaseModel):
    """The large language model (LLM) the agents talk to. Variables start with LLM__.

    Pick the model with LLM__MODEL as "<provider>:<model name>", for example
    "openai:gpt-4o", "azure:my-gpt4o-deployment", "anthropic:claude-sonnet-4-5"
    or "test" (a fake offline model, no key needed). llm/factory.py explains
    every option and how to add a provider.
    """

    # "<provider>:<model name>" (pydantic-ai's model string), or "test".
    model: str = "openai:gpt-4o"
    # The provider's API key. Empty = the provider reads its own usual
    # environment variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, ...).
    api_key: str = ""
    # Address of an OpenAI-compatible server (Ollama, vLLM, LM Studio, ...).
    # Only used with "openai:" models. Empty = the real OpenAI API.
    base_url: str = ""
    # Azure OpenAI only (models written "azure:<deployment name>").
    # Your resource address, e.g. https://my-resource.openai.azure.com
    azure_endpoint: str = ""
    azure_api_version: str = "2024-12-01-preview"

    # 0 = always the same answer, higher = more varied answers.
    temperature: float = 0.1
    # Longest answer the model may write, in tokens.
    max_tokens: int = 4096
    # Seconds to wait for the model before giving up.
    timeout: int = 60
    # How many times to retry a failed model call.
    max_retries: int = 3


class DatabaseSettings(BaseModel):
    """The Postgres database. Variables start with DATABASE__."""

    # Connection string. Short name: DATABASE_URL.
    url: str = "postgresql+asyncpg://genai:genai@localhost:5432/genai_template"
    # Print every SQL query to the console (useful when debugging).
    echo: bool = False
    # Number of connections kept open and ready.
    pool_size: int = 10
    # Extra connections allowed on top of pool_size when busy.
    max_overflow: int = 20
    # Seconds before a connection is replaced with a fresh one.
    pool_recycle: int = 3600


class RedisSettings(BaseModel):
    """Redis, the fast cache for recent chat messages. Variables start with REDIS__."""

    # Connection string. Short name: REDIS_URL.
    url: str = "redis://localhost:6379/0"
    # How long an idle chat session stays in the cache, in seconds.
    session_ttl_seconds: int = 1800


class MemorySettings(BaseModel):
    """How much of a conversation the model gets to see. Variables start with MEMORY__."""

    # How many of the newest messages of a conversation are loaded and sent to
    # the model (and kept in the Redis cache). Older messages stay saved in the
    # database; they are just not sent. 50 is just an example; change it to
    # suit your app. A rolling summary (memory/manager.py) can fold the older
    # messages into one short note so their gist is not lost.
    history_limit: int = Field(default=50, ge=1)


class VectorStoreSettings(BaseModel):
    """Where document chunks are stored and searched. Variables start with VECTOR_STORE__."""

    # in_memory: works out of the box (keyword match only, lost on restart).
    # azure_search and qdrant are not built yet: picking one stops the app with
    # a message that explains how to build it.
    provider: Literal["in_memory", "azure_search", "qdrant"] = "in_memory"
    # Name of the search index.
    index_name: str = "knowledge-base"
    # The most results one search can return. The AI picks how many it wants
    # (5 by default) and is held to this limit, so it can't fill the prompt.
    search_top_k: int = Field(default=20, ge=1)
    # Use Azure's extra "semantic ranker" to re-order results.
    use_semantic_ranker: bool = True

    # Azure AI Search. Short names: AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY.
    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""


class PhoenixSettings(BaseModel):
    """Tracing: sends a record of every request and LLM call to Arize Phoenix.

    Variables start with PHOENIX__.
    """

    # Off by default, so the app never tries to reach a Phoenix server you
    # haven't started. Set PHOENIX__ENABLED=true to turn tracing on.
    enabled: bool = False
    # Where to send traces. Short name: PHOENIX_COLLECTOR_ENDPOINT.
    collector_endpoint: str = "http://localhost:6006/v1/traces"
    # Name and version shown for this app in Phoenix.
    service_name: str = "genai-template"
    service_version: str = "0.1.0"


class PromptStoreSettings(BaseModel):
    """Where prompt text is loaded from. Variables start with PROMPT_STORE__."""

    # Folder with the prompt YAML files. A relative path is taken from the
    # project root, so it works no matter which folder the app starts in.
    yaml_dir: Path = Field(default=Path("prompts"), validate_default=True)
    # Re-read prompt files automatically when you edit them (handy in dev).
    hot_reload: bool = False
    # Also look in the database for prompt overrides, which win over the files.
    db_enabled: bool = False

    @field_validator("yaml_dir")
    @classmethod
    def _from_project_root(cls, value: Path) -> Path:
        """Turn a relative folder into a full path inside the project root."""
        return value if value.is_absolute() else PROJECT_ROOT / value


class EmbeddingSettings(BaseModel):
    """The model that turns text into vectors for search. Variables start with EMBEDDING__.

    model:
      fake                                  - no real model; returns zeros. Free
                                              and offline (default).
      openai:text-embedding-3-small         - OpenAI.
      azure:<embedding deployment name>     - Azure OpenAI.
      google-gla:gemini-embedding-001       - Google (needs the google extra).
      bedrock:amazon.titan-embed-text-v2:0  - AWS Bedrock (needs the bedrock extra).

    The key, base URL and Azure fields are optional: if left empty and the
    embedding model uses the same provider as LLM__MODEL, they are copied from
    the LLM section, so one LLM__API_KEY is enough.
    """

    # "fake" or "<provider>:<model name>" (pydantic-ai's embedding model string).
    model: str = "fake"
    # Length of each vector. Must match the model.
    dimensions: int = 1536
    # Texts sent per API call. Bigger = fewer calls but more memory.
    batch_size: int = 100

    # Leave empty to reuse the LLM section's values (same provider only).
    api_key: str = ""
    base_url: str = ""
    azure_endpoint: str = ""
    azure_api_version: str = ""


class AuthSettings(BaseModel):
    """Who is allowed to call the API. Variables start with AUTH__.

    mode:
      api_key - the safe default. Every request must send a known key in the
                header "Authorization: Bearer <key>", or it gets a 401.
      dev     - no key needed; every request runs as one fixed "dev-user".
                Only for your own machine. The app logs a loud warning and
                refuses to start in this mode unless ENV is "dev" or "test".

    api_keys: maps a user ID to that user's secret key, written as JSON, e.g.
              AUTH__API_KEYS='{"alice": "some-long-random-string"}'. The key
              tells the API who is calling, so users only see their own
              conversations.
    """

    mode: Literal["api_key", "dev"] = "api_key"
    api_keys: dict[str, SecretStr] = Field(default_factory=dict)


# ─── Root settings ───────────────────────────────────────────────────────────


def _add_long_names(env_vars: Mapping[str, str | None]) -> dict[str, str | None]:
    """Copy each short name's value (e.g. DATABASE_URL) to its long name.

    The long name keeps its own value if it is already set. Names are compared
    in lower case because that is how pydantic-settings stores them.
    """
    result = dict(env_vars)
    for short_name, long_name in SHORT_NAMES.items():
        short_key, long_key = short_name.lower(), long_name.lower()
        if result.get(short_key) and not result.get(long_key):
            result[long_key] = result[short_key]
    return result


class Settings(BaseSettings):
    """All application settings. See the top of this file for how they are loaded."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Which environment this is: dev, prod or test.
    env: Literal["dev", "prod", "test"] = Field(default="prod", alias="ENV")

    api: APISettings = Field(default_factory=APISettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    phoenix: PhoenixSettings = Field(default_factory=PhoenixSettings)
    prompt_store: PromptStoreSettings = Field(default_factory=PromptStoreSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Say where settings come from, highest priority first.

        Before reading, the short names (DATABASE_URL, ...) are translated to
        their long names, separately for the environment and for .env, so the
        normal rule "environment beats .env" also holds for short names.
        """
        for source in (env_settings, dotenv_settings):
            if isinstance(source, EnvSettingsSource):  # the .env source is a subclass
                source.env_vars = _add_long_names(source.env_vars)
        return (init_settings, env_settings, dotenv_settings)

    @model_validator(mode="after")
    def _share_llm_keys_with_embedding(self) -> Settings:
        """Let the embedding model reuse the LLM's key and address.

        Only when both use the same provider (e.g. both "openai:..."), so an
        Anthropic key is never sent to OpenAI. Values set in EMBEDDING__ win.
        """
        emb, llm = self.embedding, self.llm
        if emb.model.partition(":")[0] == llm.model.partition(":")[0]:
            emb.api_key = emb.api_key or llm.api_key
            emb.base_url = emb.base_url or llm.base_url
            emb.azure_endpoint = emb.azure_endpoint or llm.azure_endpoint
        emb.azure_api_version = emb.azure_api_version or llm.azure_api_version
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the app's one shared Settings object (built on first use)."""
    return Settings()
