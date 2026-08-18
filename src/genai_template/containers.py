"""Dependency Injection container — the composition root for the application.

All external resources and services are wired here. This is intentionally explicit
(no auto-discovery) so new engineers can see exactly how the system is assembled.

Usage in FastAPI:
    container = ApplicationContainer()
    container.config.from_pydantic(settings)
    container.wire(modules=[...])

Then in route handlers:
    @router.post("/chat")
    async def chat(service: ChatService = Depends(Provide[Container.chat_service])):
        ...

─────────────────────────────────────────────────────────────────────────────
HOW TO ADD A NEW SPECIALIST AGENT
─────────────────────────────────────────────────────────────────────────────
Follow these four steps (search for "STEP" comments below):

STEP 1 — Add an entry to _AGENT_REGISTRY_DESCRIPTIONS:
    The key is the intent name the router will use.
    The value is a short description that goes into the router's system prompt.

STEP 2 — Import your agent factory and add a Singleton provider:
    my_agent = providers.Singleton(create_my_agent, model=llm_model)

STEP 3 — Add your agent to the _agent_registry dict provider:
    _agent_registry = providers.Dict(
        qa=qa_agent,
        my_intent=my_agent,   # ← add this
    )

STEP 4 — No changes needed to orchestrate_service, router_agent, or
    AgentOrchestrator — they all read from the registry automatically.

That's it.  The router's system prompt is rebuilt from _AGENT_REGISTRY_DESCRIPTIONS
every time create_router_agent() is called (at startup), so it learns about the
new intent automatically.
─────────────────────────────────────────────────────────────────────────────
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
from genai_template.prompts.composite import CompositePromptStore
from genai_template.prompts.db_store import DbPromptStore
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.rag.embedder import build_embedder
from genai_template.services.chat_service import ChatService
from genai_template.services.ingestion_service import IngestionService
from genai_template.services.orchestrate_service import OrchestrateService
from genai_template.settings import Settings

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Agent registry: intent name → short capability description.
#
# These descriptions are injected into the router agent's system prompt so the
# LLM knows what each specialist agent can handle.  Keep descriptions concise
# (one sentence) and distinct so the router can tell them apart.
#
# To add a new agent:
#   "my_intent": "Handle requests related to <your domain>",
# ─────────────────────────────────────────────────────────────────────────────
_AGENT_REGISTRY_DESCRIPTIONS: dict[str, str] = {
    "qa": "Answer questions and retrieve information from the knowledge base",
    # ── Add new agents below ──────────────────────────────────────────────────
    # "billing":   "Handle billing, invoice, and payment-related questions",
    # "support":   "Handle technical support, troubleshooting, and bug reports",
    # "hr":        "Answer HR, payroll, benefits, and policy questions",
    # "summarise": "Summarise long documents, articles, or meeting transcripts",
    # ── End of agent registry ─────────────────────────────────────────────────
}


def _build_redis_client(url: str) -> object:
    """Create an async Redis client."""
    import redis.asyncio as aioredis

    return aioredis.from_url(url, decode_responses=True)


def _build_vector_store(settings: object) -> object:
    """Build the vector store from configuration.

    Supports three providers controlled by vector_store.provider in config:
      in_memory    — keyword-based, no external dependencies (dev/test default)
      azure_search — Azure AI Search (production, requires Azure credentials)
      qdrant       — Qdrant vector database (self-hosted alternative)

    To add a new vector store:
    1. Implement the VectorStore protocol in vectorstore/<your_store>.py
    2. Add a branch here for your provider name
    3. Set vector_store.provider in config
    """
    from genai_template.settings import VectorStoreSettings

    s: VectorStoreSettings = settings  # type: ignore[assignment]

    if s.provider == "in_memory":
        from genai_template.vectorstore.in_memory import InMemoryVectorStore
        return InMemoryVectorStore()

    elif s.provider == "azure_search":
        from genai_template.vectorstore.azure_search import AzureAISearchStore
        return AzureAISearchStore(settings=s)

    elif s.provider == "qdrant":
        # Qdrant adapter is not yet implemented — contributions welcome.
        # See vectorstore/base.py for the protocol to implement.
        raise NotImplementedError(
            "Qdrant vector store is not yet implemented. "
            "See vectorstore/base.py for the VectorStore protocol. "
            "Use 'in_memory' for dev or 'azure_search' for production."
        )

    else:
        raise ValueError(
            f"Unknown vector_store.provider: {s.provider!r}. "
            "Use 'in_memory', 'azure_search', or 'qdrant'."
        )


class ApplicationContainer(containers.DeclarativeContainer):
    """Root DI container — wires all application components together."""

    # Configuration populated from Settings at startup
    config = providers.Configuration()

    # ─── Settings (full pydantic model for nested access) ────────────────────
    settings = providers.Singleton(Settings)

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
    # Provider is selected by vector_store.provider in config:
    #   "in_memory"    — dev/test, keyword search, no external service needed
    #   "azure_search" — production, requires Azure credentials
    #   "qdrant"       — self-hosted alternative (not yet implemented)
    vector_store = providers.Singleton(
        _build_vector_store,
        settings=settings.provided.vector_store,
    )

    # ─── Embedding Service ───────────────────────────────────────────────────
    # Converts text chunks to vectors for the ingestion pipeline.
    # Provider set by embedding.provider in config:
    #   "fake"        — zero vectors, dev mode (works with in_memory store)
    #   "openai"      — OpenAI embeddings API
    #   "azure_openai" — Azure OpenAI embedding deployment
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

    prompt_store = providers.Singleton(
        CompositePromptStore,
        yaml_store=yaml_prompt_store,
        db_store=db_prompt_store,
    )

    # ─── LLM Model ──────────────────────────────────────────────────────────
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

    # STEP 2 — Add new specialist agent singletons here:
    # my_agent = providers.Singleton(create_my_agent, model=llm_model, mcp_servers=mcp_servers)

    # ─── Multi-agent orchestration ───────────────────────────────────────────

    # STEP 3 — Add the new agent to this dict (key must match _AGENT_REGISTRY_DESCRIPTIONS).
    # The dict provider builds a regular Python dict at resolution time.
    _agent_registry = providers.Dict(
        qa=qa_agent,
        # my_intent=my_agent,  # ← uncomment and add your agent here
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
        max_messages=settings.provided.redis.max_cached_messages,
    )

    conversation_manager = providers.Singleton(
        ConversationManager,
        conversation_repo=conversation_repo,
        session_cache=session_cache,
    )

    # ─── Services ────────────────────────────────────────────────────────────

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
    # Singleton so the embedder client is reused and the in-memory source
    # index persists across requests within the same process.
    ingestion_service = providers.Singleton(
        IngestionService,
        vector_store=vector_store,
        embedder=embedder,
    )
