"""Every setting the app reads, in one place.

What it is:
    Settings are grouped in sections (api, llm, database, auth, ...). Each
    has a default here, and any of them can be changed with an environment
    variable named SECTION__SETTING (two underscores), in capitals:
        LLM__MODEL=openai:gpt-4o   ->  settings.llm.model
        AUTH__MODE=dev             ->  settings.auth.mode
    Lists and dicts are written as JSON: API__CORS_ORIGINS='["http://localhost:3000"]'.
    Who wins: a real environment variable, then the .env file in the project
    root, then the default here. A few common short names also work, e.g.
    DATABASE_URL for DATABASE__URL (see SHORT_NAMES); the long name wins if
    both are set in the same place.
    ENV is "dev", "test" or "prod". It defaults to "prod", so a forgotten
    setting never switches on a local-only shortcut in a real deployment.

When to use it:
    Read settings through get_settings() (or the container); never read
    os.environ directly. Put the LLM key in LLM__API_KEY; a provider's own
    variable (OPENAI_API_KEY, ...) only works as a real environment
    variable, not in .env (see llm/factory.py).

How to use it:
    Copy .env.example to .env and edit it (.env holds secrets; never commit it).

        settings = get_settings()
        print(settings.llm.model, settings.api.port)

How to change it:
    Add a field to the right section below (or a new section class plus a
    field on Settings), with a default and a one-line comment. It can then be
    set as SECTION__FIELD.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from genai_template.mcp.settings import MCPSettings

# The folder with pyproject.toml, .env and prompts/ (three folders up from this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Always read .env from the project root, so the folder you start the app in doesn't matter.
ENV_FILE = PROJECT_ROOT / ".env"

# Familiar short variable names that most tools use, and the long name each one stands for.
SHORT_NAMES: dict[str, str] = {
    "AZURE_SEARCH_ENDPOINT": "VECTOR_STORE__AZURE_SEARCH_ENDPOINT",
    "AZURE_SEARCH_API_KEY": "VECTOR_STORE__AZURE_SEARCH_API_KEY",
    "DATABASE_URL": "DATABASE__URL",
    "REDIS_URL": "REDIS__URL",
    "PHOENIX_COLLECTOR_ENDPOINT": "PHOENIX__COLLECTOR_ENDPOINT",
}

# Environments where unsafe local-only shortcuts are allowed: auth "dev" mode and
# the MCP HTTP transport (which has no login). Anywhere else the app refuses them.
DEV_MODE_ALLOWED_ENVS = frozenset({"dev", "test"})

# A text setting with spaces and line breaks removed from both ends. Used for
# keys, addresses and model names, because a key pasted with a stray newline
# is not a valid HTTP header and makes every LLM call fail.
Trimmed = Annotated[str, StringConstraints(strip_whitespace=True)]


# Settings sections. Each is a plain pydantic model; only the root Settings
# class at the bottom reads the environment and .env, and fills in every section.


class APISettings(BaseModel):
    """The web server. Variables start with API__."""

    # Network address to listen on. 0.0.0.0 means every network interface.
    host: str = "0.0.0.0"
    # Port to listen on.
    port: int = 8000
    # Turns on the /docs and /redoc pages. Keep it off in production.
    debug: bool = False
    # Websites (origins) whose pages may call this API from a browser.
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    # Let browsers send cookies with calls from other websites. Off, because
    # this API logs in with the Authorization header, not cookies.
    cors_allow_credentials: bool = False
    # Every API route starts with this path.
    api_prefix: str = "/api/v1"

    @model_validator(mode="after")
    def _no_wildcard_origin_with_credentials(self) -> APISettings:
        """Refuse "*" (any website) together with cookies.

        That would let any website make logged-in calls for a visitor, and
        browsers reject it anyway.
        """
        if self.cors_allow_credentials and "*" in self.cors_origins:
            raise ValueError(
                'API__CORS_ORIGINS can\'t contain "*" while API__CORS_ALLOW_CREDENTIALS '
                "is true. List the exact web pages instead, e.g. "
                "'[\"https://app.example.com\"]', or turn credentials off."
            )
        return self


class LLMSettings(BaseModel):
    """The LLM the agents talk to. Variables start with LLM__.

    Pick it with LLM__MODEL as "<provider>:<model name>", e.g. "openai:gpt-4o",
    "azure:my-gpt4o-deployment", "anthropic:claude-sonnet-4-5", or "test" (a
    fake offline model, no key needed). llm/factory.py lists every option.
    """

    # "<provider>:<model name>" (the pydantic-ai model string), or "test".
    model: Trimmed = "openai:gpt-4o"
    # The provider's API key. If empty, the provider reads its own usual
    # environment variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, ...).
    api_key: Trimmed = ""
    # Address of an OpenAI-compatible server (Ollama, vLLM, LM Studio, ...).
    # Only used with "openai:" models. If empty, the real OpenAI API is used.
    base_url: Trimmed = ""
    # Azure OpenAI only (models written "azure:<deployment name>"): your
    # resource address, e.g. https://my-resource.openai.azure.com, and API version.
    azure_endpoint: Trimmed = ""
    azure_api_version: str = "2024-12-01-preview"

    # 0 gives nearly the same answer every time; higher gives more varied answers.
    temperature: float = 0.1
    # Longest answer the model may write, in tokens (pieces of words; LLMs
    # count and charge by tokens).
    max_tokens: int = 4096
    # Seconds to wait for the model before giving up.
    timeout: int = 60
    # How many times to retry a failed model call.
    max_retries: int = 3


class DatabaseSettings(BaseModel):
    """The Postgres database. Variables start with DATABASE__."""

    # Connection string. Short name: DATABASE_URL.
    url: str = "postgresql+asyncpg://genai:genai@localhost:5432/genai_template"
    # Print every SQL query to the console. Handy when debugging.
    echo: bool = False
    # Connections kept open and ready.
    pool_size: int = 10
    # Extra connections allowed on top of pool_size when busy.
    max_overflow: int = 20
    # Replace a connection with a fresh one after this many seconds.
    pool_recycle: int = 3600


class RedisSettings(BaseModel):
    """Redis, the fast cache for recent chat messages. Variables start with REDIS__."""

    # Connection string. Short name: REDIS_URL.
    url: str = "redis://localhost:6379/0"
    # How long an idle chat session stays in the cache, in seconds.
    session_ttl_seconds: int = 1800


class MemorySettings(BaseModel):
    """How much of a conversation the LLM gets to see. Variables start with MEMORY__."""

    # How many of the newest messages are sent to the LLM (and kept in the
    # Redis cache). Older ones stay in the database but are not sent. 50 is
    # only an example. A rolling summary (memory/manager.py) can fold older
    # messages into one short note so their gist is not lost.
    history_limit: int = Field(default=50, ge=1)


class VectorStoreSettings(BaseModel):
    """Where document chunks are saved and searched. Variables start with VECTOR_STORE__."""

    # in_memory: works out of the box (matches on shared words; data is lost on
    # restart). azure_search: a skeleton to complete; until then, picking it
    # stops the app with a message that explains how to finish it.
    provider: Literal["in_memory", "azure_search"] = "in_memory"
    # Name of the search index.
    index_name: str = "knowledge-base"
    # The most results one search may return. The LLM picks how many it wants
    # (5 by default) but is held to this limit, so it can't flood the prompt.
    search_top_k: int = Field(default=20, ge=1)
    # Azure AI Search only: let its "semantic ranker" re-order results by meaning.
    use_semantic_ranker: bool = True

    # Azure AI Search. Short names: AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY.
    azure_search_endpoint: Trimmed = ""
    azure_search_api_key: Trimmed = ""


class PhoenixSettings(BaseModel):
    """Tracing: send a record of every request and LLM call to Arize Phoenix.

    Phoenix is a free tool that shows these records (traces) in a web page.
    Variables start with PHOENIX__.
    """

    # Off by default, so the app never tries to reach a Phoenix server you
    # haven't started.
    enabled: bool = False
    # Where to send traces. Short name: PHOENIX_COLLECTOR_ENDPOINT.
    collector_endpoint: str = "http://localhost:6006/v1/traces"
    # Name and version shown for this app in Phoenix.
    service_name: str = "genai-template"
    service_version: str = "0.1.0"


class PromptStoreSettings(BaseModel):
    """Where prompt text is loaded from. Variables start with PROMPT_STORE__."""

    # Folder with the prompt YAML files. A relative path starts at the project root.
    yaml_dir: Path = Field(default=Path("prompts"), validate_default=True)
    # Re-read prompt files automatically when you edit them (handy in dev).
    hot_reload: bool = False
    # Also look in the database for prompts; a database prompt wins over the file.
    db_enabled: bool = False

    @field_validator("yaml_dir")
    @classmethod
    def _from_project_root(cls, value: Path) -> Path:
        """Turn a relative folder into a full path inside the project root."""
        return value if value.is_absolute() else PROJECT_ROOT / value


class EmbeddingSettings(BaseModel):
    """The embedding model. Variables start with EMBEDDING__.

    An embedding is a list of numbers that captures the meaning of a text;
    similar texts get similar numbers. Options for EMBEDDING__MODEL:
        fake                                  no real model, returns zeros; free, offline (default)
        openai:text-embedding-3-small         OpenAI
        azure:<embedding deployment name>     Azure OpenAI
        google-gla:gemini-embedding-001       Google (needs the google extra)
        bedrock:amazon.titan-embed-text-v2:0  AWS Bedrock (needs the bedrock extra)

    Leave the key, base URL and Azure fields empty to copy them from the LLM
    section when both use the same provider, so one LLM__API_KEY is enough.
    """

    # "fake" or "<provider>:<model name>" (the pydantic-ai embedding model string).
    model: Trimmed = "fake"
    # How many numbers in each embedding. Must match the model.
    dimensions: int = 1536
    # Texts sent per API call. Bigger means fewer calls but more memory.
    batch_size: int = 100

    # Leave empty to reuse the LLM section's values (same provider only).
    api_key: Trimmed = ""
    base_url: Trimmed = ""
    azure_endpoint: Trimmed = ""
    azure_api_version: str = ""


def _strip_text(value: object) -> object:
    """Remove spaces and line breaks from both ends of a text value; leave anything else alone."""
    return value.strip() if isinstance(value, str) else value


class AuthSettings(BaseModel):
    """Who may call the API. Variables start with AUTH__.

    Attributes:
        mode: "api_key" (the safe default): every request must send a known
            key as "Authorization: Bearer <key>", or it gets a 401.
            "dev": no key needed; every request runs as one fixed "dev-user".
            Only for your own machine; the app refuses to start in this mode
            unless ENV is "dev" or "test".
        api_keys: Each user ID and that user's secret key, as JSON, e.g.
            AUTH__API_KEYS='{"alice": "some-long-random-string"}'. The key
            tells the API who is calling, so users only see their own
            conversations.
    """

    mode: Literal["api_key", "dev"] = "api_key"
    api_keys: dict[str, Annotated[SecretStr, BeforeValidator(_strip_text)]] = Field(
        default_factory=dict
    )


# Root settings


def _add_long_names(env_vars: Mapping[str, str | None]) -> dict[str, str | None]:
    """Copy each short name's value (e.g. DATABASE_URL) to its long name.

    A long name that is already set keeps its value. Names are lower case
    here because that is how pydantic-settings stores them.
    """
    result = dict(env_vars)
    for short_name, long_name in SHORT_NAMES.items():
        short_key, long_key = short_name.lower(), long_name.lower()
        if result.get(short_key) and not result.get(long_key):
            result[long_key] = result[short_key]
    return result


class Settings(BaseSettings):
    """All app settings, one field per section. See the top of this file for how they load.

    Example:
        settings = Settings(llm={"model": "test"})  # values passed in beat everything
    """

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
        """Return where settings come from, highest priority first.

        Values passed to Settings(...), then environment variables, then .env.
        Short names (DATABASE_URL, ...) are turned into long names separately
        in each source, so "environment beats .env" holds for them too.
        """
        for source in (env_settings, dotenv_settings):
            if isinstance(source, EnvSettingsSource):  # the .env source is a subclass of it
                source.env_vars = _add_long_names(source.env_vars)
        return (init_settings, env_settings, dotenv_settings)

    @model_validator(mode="after")
    def _share_llm_keys_with_embedding(self) -> Settings:
        """Let the embedding model reuse the LLM's key and address.

        Only when both use the same provider (e.g. both "openai:..."), so an
        Anthropic key is never sent to OpenAI. Values set in EMBEDDING__ win.
        The Azure API version is always copied if empty; it is not a secret.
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
    """Return the app's one shared Settings object, built on first use.

    Example:
        model = get_settings().llm.model
    """
    return Settings()
