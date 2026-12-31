"""Dependency Injection container — the composition root for the application.

All external resources and services are wired here. This is intentionally explicit
(no auto-discovery) so new engineers can see exactly how the system is assembled.

───────────────────────────────────────────────────────────────────────────────
WHAT IS DEPENDENCY INJECTION, IN THIS FILE?
───────────────────────────────────────────────────────────────────────────────
Normally, a class builds whatever it needs itself, e.g.:
    class ChatService:
        def __init__(self):
            self.db = create_engine(...)   # ChatService decides how the DB is built

With dependency injection, a class only *declares* what it needs, and something
else (this file) decides how to build it and hands it over:
    class ChatService:
        def __init__(self, conversation_manager):  # just receives it as an argument
            self.conversation_manager = conversation_manager

That "something else" is the `ApplicationContainer` below. Each `providers.Singleton(...)`
or `providers.Factory(...)` line is a recipe: "to build X, call this function/class with
these arguments" — and those arguments are themselves other providers defined earlier
in this file. This is why the file reads top-to-bottom as a dependency chain: raw
infrastructure (DB, Redis) first, then things built from it (agents, services) later.

Usage in FastAPI (see main.py):
    container = ApplicationContainer()
    container.settings.override(providers.Object(settings))  # the app's one Settings object

Then in route handlers, FastAPI asks the container for a ready-to-use object —
the route never builds one itself:
    @router.post("/chat")
    async def chat(service: ChatService = Depends(Provide[Container.chat_service])):
        ...

───────────────────────────────────────────────────────────────────────────────
HOW TO ADD A NEW SPECIALIST AGENT
───────────────────────────────────────────────────────────────────────────────
Worked example: adding a "billing" agent. Two files need to be CREATED first,
then three edits are made HERE in containers.py (search for "STEP" below).

CREATE FILE 1 — src/genai_template/agents/billing_agent.py
    Copy qa_agent.py as a template. This file holds:
      - the structured output model (like QAAnswer), e.g. BillingOutput, with
        a to_text() method that returns the reply text (see agents/base.py)
      - the factory function, e.g. create_billing_agent(model, mcp_servers=None)
      - any domain-specific tools registered via agent.tool(...)
    Note: the LLM provider/model/temperature/API key are NOT set in this file —
    they come from the single shared `llm_model` provider below (built from the
    one `llm` section of the settings, i.e. the LLM__* variables). Every agent uses the same model
    unless you deliberately build a second `llm_model`-like provider for it.

CREATE FILE 2 — prompts/system/billing_agent.yaml
    Copy prompts/system/qa_agent.yaml as a template. Holds the system prompt
    text (and optional model_hints like temperature/max_tokens). Your agent
    factory loads it by name at runtime via:
        ctx.deps.prompt_store.render("system/billing_agent")

STEP 1 (in containers.py) — Add an entry to _AGENT_REGISTRY_DESCRIPTIONS:
    The key ("billing") is the intent name the router will use.
    The value is a short description that goes into the router's system prompt.
        "billing": "Handle billing, invoice, and payment-related questions",

STEP 2 (in containers.py) — Import the factory from CREATE FILE 1 and add a
    Singleton provider for it:
    billing_agent = providers.Singleton(create_billing_agent, model=llm_model)

STEP 3 (in containers.py) — Add your agent to the _agent_registry dict provider,
    using the SAME key you chose in Step 1 — this is what lets the router's
    decision ("billing") resolve to the right agent object at runtime:
    _agent_registry = providers.Dict(
        qa=qa_agent,
        billing=billing_agent,   # ← same key as Step 1
    )

STEP 4 — No changes needed to orchestrate_service, router_agent, or
    AgentOrchestrator — they all read from the registry automatically.

That's it.  The router's system prompt is rebuilt from _AGENT_REGISTRY_DESCRIPTIONS
every time create_router_agent() is called (at startup), so it learns about the
new intent automatically. This is the single authoritative copy of this guide —
README.md and agents/orchestrator.py only link back here, to avoid drift.
───────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

from dependency_injector import containers, providers

from genai_template.agents.orchestrator import AgentOrchestrator, create_router_agent
from genai_template.agents.qa_agent import create_qa_agent
from genai_template.llm.factory import build_model
from genai_template.mcp.client import build_mcp_servers
from genai_template.memory.conversation_repo import ConversationRepo
from genai_template.memory.manager import ConversationManager
from genai_template.memory.session_cache import SessionCache
from genai_template.persistence.database import create_engine, create_session_factory
from genai_template.prompts.composite import build_prompt_store
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.rag.embedder import build_embedder
from genai_template.services.chat_service import ChatService
from genai_template.services.ingestion_service import IngestionService
from genai_template.services.orchestrate_service import OrchestrateService
from genai_template.settings import VectorStoreSettings, get_settings
from genai_template.vectorstore.base import VectorStore

# ───────────────────────────────────────────────────────────────────────────────
# STEP 1 — Agent registry: intent name → short capability description.
#
# These descriptions are injected into the router agent's system prompt so the
# LLM knows what each specialist agent can handle.  Keep descriptions concise
# (one sentence) and distinct so the router can tell them apart.
#
# The key you pick here (e.g. "billing") MUST reappear as the same key in the
# _agent_registry dict in STEP 3 below — that's how a routing decision made from
# this description gets resolved to an actual agent object at runtime.
# ───────────────────────────────────────────────────────────────────────────────
_AGENT_REGISTRY_DESCRIPTIONS: dict[str, str] = {
    "qa": "Answer questions and retrieve information from the knowledge base",
    # ── Add new agents below ("billing" is a worked example, see STEP 2/3) ────
    # "billing":   "Handle billing, invoice, and payment-related questions",
    # "support":   "Handle technical support, troubleshooting, and bug reports",
    # "hr":        "Answer HR, payroll, benefits, and policy questions",
    # "summarise": "Summarise long documents, articles, or meeting transcripts",
    # ── End of agent registry ──────────────────────────────────────────────────
}


def _build_redis_client(url: str) -> object:
    """Create the Redis client used by the session cache (REDIS_URL).

    redis://host:port/db  a real Redis server (use this in production).
    memory://             a pretend Redis that lives inside the app, for the
                          demo and quick local runs. Nothing to install or
                          start, but the cache is empty again after a restart
                          and it is not shared between app processes. It uses
                          the fakeredis package (a dev dependency).
    """
    if url.startswith("memory://"):
        try:
            from fakeredis import FakeAsyncRedis
        except ImportError as exc:
            raise RuntimeError(
                "REDIS_URL=memory:// needs the fakeredis package, which comes with the "
                "dev dependencies (uv sync). For production, set REDIS_URL to a real "
                "Redis server, e.g. redis://localhost:6379/0."
            ) from exc
        return FakeAsyncRedis(decode_responses=True)

    import redis.asyncio as aioredis

    # Short timeouts: if Redis is down, give up in about 2 seconds and use the
    # database instead (see memory/manager.py), rather than hang the request.
    return aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)


def _build_vector_store(settings: VectorStoreSettings) -> VectorStore:
    """Build the document store picked by VECTOR_STORE__PROVIDER.

      in_memory    — the default. Works with no setup; keyword search; data is
                     lost when the app stops. Fine for demos and small apps.
      azure_search — not built yet. Raises NotImplementedError; its file
                     (vectorstore/azure_search.py) explains how to build it.
      qdrant       — not built yet. Raises NotImplementedError.

    To add a new store:
    1. Write a class with the methods of the VectorStore protocol
       (vectorstore/base.py) in vectorstore/<your_store>.py
    2. Add its name to VectorStoreSettings.provider in settings.py
    3. Add a branch for it here
    4. Set VECTOR_STORE__PROVIDER to that name
    """
    s = settings

    if s.provider == "in_memory":
        from genai_template.vectorstore.in_memory import InMemoryVectorStore

        return InMemoryVectorStore()

    elif s.provider == "azure_search":
        from genai_template.vectorstore.azure_search import AzureAISearchStore

        return AzureAISearchStore(settings=s)  # raises NotImplementedError until built

    elif s.provider == "qdrant":
        raise NotImplementedError(
            "The qdrant vector store is not built yet. "
            "Use VECTOR_STORE__PROVIDER=in_memory for now, or build it: write a class "
            "with the methods in vectorstore/base.py and add a branch for it in "
            "_build_vector_store() in containers.py."
        )

    else:
        raise ValueError(
            f"Unknown vector_store.provider: {s.provider!r}. "
            "Use 'in_memory', 'azure_search', or 'qdrant'."
        )


class ApplicationContainer(containers.DeclarativeContainer):
    """Root DI container — wires all application components together."""

    # ─── Settings ────────────────────────────────────────────────────────────
    # The same shared object that get_settings() returns, so the container and
    # the rest of the app can never disagree about a setting. main.py also
    # overrides this with the exact Settings object the app was built with.
    settings = providers.Singleton(get_settings)

    # ─── Database ────────────────────────────────────────────────────────────
    db_engine = providers.Singleton(
        create_engine,
        settings=settings.provided.database,
    )

    db_session_factory = providers.Singleton(
        create_session_factory,
        engine=db_engine,
    )

    # ─── Redis ───────────────────────────────────────────────────────────────
    redis_client = providers.Singleton(
        _build_redis_client,
        url=settings.provided.redis.url,
    )

    # ─── Vector Store ────────────────────────────────────────────────────────
    # Provider is selected by the VECTOR_STORE__PROVIDER setting:
    #   "in_memory"    — the default: keyword search, no external service needed
    #   "azure_search" — not built yet (skeleton with build steps)
    #   "qdrant"       — not built yet
    vector_store = providers.Singleton(
        _build_vector_store,
        settings=settings.provided.vector_store,
    )

    # ─── Embedding Service ───────────────────────────────────────────────────
    # Converts text chunks to vectors for the ingestion pipeline.
    # Model set by the EMBEDDING__MODEL setting:
    #   "fake"                           zero vectors, the default (fine with the in_memory store)
    #   "openai:text-embedding-3-small"  or any other pydantic-ai embedding model string
    embedder = providers.Singleton(
        build_embedder,
        settings=settings.provided.embedding,
    )

    # ─── Prompt Stores ───────────────────────────────────────────────────────
    yaml_prompt_store = providers.Singleton(
        YamlPromptStore,
        prompts_dir=settings.provided.prompt_store.yaml_dir,
        hot_reload=settings.provided.prompt_store.hot_reload,
    )

    db_prompt_store = providers.Singleton(
        DbPromptStore,
        session_factory=db_session_factory,
    )

    # Database prompts are only used when PROMPT_STORE__DB_ENABLED=true;
    # otherwise the database is never asked for prompts.
    prompt_store = providers.Singleton(
        build_prompt_store,
        yaml_store=yaml_prompt_store,
        db_store=db_prompt_store,
        db_enabled=settings.provided.prompt_store.db_enabled,
    )

    # ─── LLM Model ───────────────────────────────────────────────────────────
    llm_model = providers.Singleton(
        build_model,
        settings=settings.provided.llm,
    )

    # ─── MCP Client Servers ──────────────────────────────────────────────────
    # Builds pydantic-ai MCPServer objects from the mcp.client_servers config.
    # Returns an empty list when mcp.enabled is False (safe default).
    #
    # These are passed to agent factories so agents get MCP tools automatically.
    # To give a specific agent access to MCP tools, pass mcp_servers to its
    # factory function (already done for qa_agent below).
    #
    # To disable MCP for a specific agent, pass mcp_servers=[] explicitly.
    mcp_servers = providers.Singleton(
        build_mcp_servers,
        configs=settings.provided.mcp.client_servers,
        enabled=settings.provided.mcp.enabled,
    )

    # ─── Agents ──────────────────────────────────────────────────────────────
    # Existing specialist agents
    # mcp_servers is passed through so agents can call external MCP tools.
    # When mcp.enabled is False, mcp_servers resolves to [] — no overhead.
    qa_agent = providers.Singleton(
        create_qa_agent,
        model=llm_model,
        mcp_servers=mcp_servers,
    )

    # STEP 2 — Add new specialist agent singletons here (the agent file itself,
    # e.g. agents/billing_agent.py, must already exist — see the module docstring above):
    # billing_agent = providers.Singleton(create_billing_agent, model=llm_model, mcp_servers=mcp_servers)

    # ─── Multi-agent orchestration ───────────────────────────────────────────
    # STEP 3 — Add the new agent to this dict, using the SAME key as STEP 1
    # (e.g. "billing": "billing" here must match "billing" in _AGENT_REGISTRY_DESCRIPTIONS).
    # The dict provider builds a regular Python dict at resolution time.
    _agent_registry = providers.Dict(
        qa=qa_agent,
        # billing=billing_agent,  # ← uncomment and add your agent here
    )

    # Router agent: uses the description dict to build its system prompt.
    # It receives the same LLM model as specialist agents; swap to a cheaper
    # model here if you want faster/cheaper routing:
    #   router_model = providers.Singleton(build_model, settings=fast_llm_settings)
    #   router_agent = providers.Singleton(create_router_agent, model=router_model, ...)
    router_agent = providers.Singleton(
        create_router_agent,
        model=llm_model,
        agent_registry=providers.Object(_AGENT_REGISTRY_DESCRIPTIONS),
    )

    # Orchestrator: holds both the router and the specialist agent registry.
    orchestrator = providers.Singleton(
        AgentOrchestrator,
        router_agent=router_agent,
        agent_registry=_agent_registry,
    )

    # ─── Memory / Conversation ───────────────────────────────────────────────
    conversation_repo = providers.Singleton(
        ConversationRepo,
        session_factory=db_session_factory,
    )

    session_cache = providers.Singleton(
        SessionCache,
        redis_client=redis_client,
        ttl_seconds=settings.provided.redis.session_ttl_seconds,
        max_messages=settings.provided.memory.history_limit,
    )

    conversation_manager = providers.Singleton(
        ConversationManager,
        conversation_repo=conversation_repo,
        session_cache=session_cache,
        history_limit=settings.provided.memory.history_limit,
    )

    # ─── Services ────────────────────────────────────────────────────────────
    # Factory (not Singleton): each request gets its own ChatService instance,
    # cheap to build and avoids any state leaking between unrelated requests.
    # Original single-agent chat service (unchanged)
    chat_service = providers.Factory(
        ChatService,
        agent=qa_agent,
        conversation_manager=conversation_manager,
        prompt_store=prompt_store,
        vector_store=vector_store,
    )

    # Multi-agent orchestration service — powers /chat/orchestrate and /chat/fan-out
    orchestrate_service = providers.Factory(
        OrchestrateService,
        orchestrator=orchestrator,
        conversation_manager=conversation_manager,
        prompt_store=prompt_store,
        vector_store=vector_store,
    )

    # RAG ingestion service — powers POST /ingest
    # Singleton so the embedder client is reused across requests. It keeps no
    # state of its own: which chunks belong to a source lives in the store.
    ingestion_service = providers.Singleton(
        IngestionService,
        vector_store=vector_store,
        embedder=embedder,
    )
