"""The one place where every part of the app is built and connected.

What it is:
    ApplicationContainer lists how to build each part (database, Redis, vector
    store, LLM, agents, services) and what each part needs. This is dependency
    injection: a class only takes what it needs as arguments, and this file
    builds those arguments and hands them over. Read it top to bottom: basic
    connections first, then the agents and services built from them.

When to use it:
    To see how the app fits together, or to swap one part for your own.
    Routes never build services themselves; they ask the container.

How to use it:
    main.py creates the container and stores it on app.state; routes then call it:
        container = ApplicationContainer()
        container.settings.override(providers.Object(settings))
        service = container.chat_service()   # e.g. get_chat_service() in api/v1/chat.py
    Singleton parts are built once and shared; Factory parts are new each call.

How to change it (add a specialist agent, e.g. "billing"):
    First create agents/billing_agent.py (copy qa_agent.py: an output model
    with to_text(), and create_billing_agent(model, mcp_servers=None)), and
    prompts/system/billing_agent.yaml (copy qa_agent.yaml). The agent loads
    its prompt with ctx.deps.prompt_store.render("system/billing_agent").
    Every agent shares the one llm_model below (the LLM__* settings).
    Then, in this file (search for "STEP"):
    1. Add "billing": "<one-sentence description>" to _AGENT_REGISTRY_DESCRIPTIONS.
       The router agent reads these to pick an agent.
    2. Import create_billing_agent and add
       billing_agent = providers.Singleton(create_billing_agent, model=llm_model)
    3. Add billing=billing_agent to _agent_registry, with the same key as step 1.
    4. Nothing else: the router, orchestrator and API read the registry.
    To swap another part (e.g. the vector store), change its builder function
    or provider line below.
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

# STEP 1: each agent's name and what it handles. The router agent's prompt is
# built from these, so keep each one short and clearly different from the
# others. Each key must match a key in _agent_registry (STEP 3) below.
_AGENT_REGISTRY_DESCRIPTIONS: dict[str, str] = {
    "qa": "Answer questions and retrieve information from the knowledge base",
    # Add new agents below ("billing" is the example used in STEP 2 and 3).
    # "billing":   "Handle billing, invoice, and payment-related questions",
    # "support":   "Handle technical support, troubleshooting, and bug reports",
    # "hr":        "Answer HR, payroll, benefits, and policy questions",
    # "summarise": "Summarise long documents, articles, or meeting transcripts",
}


def _build_redis_client(url: str) -> object:
    """Create the Redis client for the chat history cache, from REDIS_URL.

    - redis://host:port/db: a real Redis server. Use this in production.
    - memory://: a pretend Redis inside the app (the fakeredis dev package),
      for demos and quick local runs. Nothing to install, but the cache is
      empty after a restart and not shared between app processes.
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

    # Short timeouts: if Redis is down, give up after about 2 seconds and use
    # the database instead (see memory/manager.py), rather than hang the request.
    return aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)


def _build_vector_store(settings: VectorStoreSettings) -> VectorStore:
    """Build the vector store picked by VECTOR_STORE__PROVIDER.

    - in_memory: the default. No setup; matches on shared words; data is lost
      when the app stops. Fine for demos and tests.
    - azure_search: a skeleton to complete. Until then it raises
      NotImplementedError; vectorstore/azure_search.py explains how to finish it.

    To add your own store:
    1. Write a class with the methods of VectorStore (vectorstore/base.py)
       in vectorstore/<your_store>.py.
    2. Add its name to VectorStoreSettings.provider in settings.py.
    3. Add a branch for it here.
    4. Set VECTOR_STORE__PROVIDER to that name.
    """
    s = settings

    if s.provider == "in_memory":
        from genai_template.vectorstore.in_memory import InMemoryVectorStore

        return InMemoryVectorStore()

    elif s.provider == "azure_search":
        from genai_template.vectorstore.azure_search import AzureAISearchStore

        return AzureAISearchStore(settings=s)  # raises NotImplementedError until finished

    else:
        raise ValueError(
            f"Unknown vector_store.provider: {s.provider!r}. Use 'in_memory' or 'azure_search'."
        )


class ApplicationContainer(containers.DeclarativeContainer):
    """Build and connect every part of the app. See the top of this file."""

    # Settings: the same shared object get_settings() returns, so the container
    # and the rest of the app always agree. main.py overrides it with the exact
    # Settings object the app was built with.
    settings = providers.Singleton(get_settings)

    # Database
    db_engine = providers.Singleton(
        create_engine,
        settings=settings.provided.database,
    )

    db_session_factory = providers.Singleton(
        create_session_factory,
        engine=db_engine,
    )

    # Redis
    redis_client = providers.Singleton(
        _build_redis_client,
        url=settings.provided.redis.url,
    )

    # Vector store, picked by VECTOR_STORE__PROVIDER: "in_memory" (default)
    # or "azure_search" (a skeleton to complete).
    vector_store = providers.Singleton(
        _build_vector_store,
        settings=settings.provided.vector_store,
    )

    # Embedder: turns text chunks into embeddings (lists of numbers that capture
    # meaning) when documents are ingested. Picked by EMBEDDING__MODEL; the
    # default "fake" returns zeros, which is fine because in_memory ignores them.
    embedder = providers.Singleton(
        build_embedder,
        settings=settings.provided.embedding,
    )

    # Prompt stores
    yaml_prompt_store = providers.Singleton(
        YamlPromptStore,
        prompts_dir=settings.provided.prompt_store.yaml_dir,
        hot_reload=settings.provided.prompt_store.hot_reload,
    )

    db_prompt_store = providers.Singleton(
        DbPromptStore,
        session_factory=db_session_factory,
    )

    # The database is only asked for prompts when PROMPT_STORE__DB_ENABLED=true.
    prompt_store = providers.Singleton(
        build_prompt_store,
        yaml_store=yaml_prompt_store,
        db_store=db_prompt_store,
        db_enabled=settings.provided.prompt_store.db_enabled,
    )

    # LLM, built from the LLM__* settings and shared by every agent.
    llm_model = providers.Singleton(
        build_model,
        settings=settings.provided.llm,
    )

    # MCP servers: outside tool servers the agents may call (MCP is a standard
    # way to share tools with AI apps). Empty list unless MCP__ENABLED is true.
    # Pass mcp_servers to an agent's factory to give it these tools, or
    # mcp_servers=[] to keep an agent without them.
    mcp_servers = providers.Singleton(
        build_mcp_servers,
        configs=settings.provided.mcp.client_servers,
        enabled=settings.provided.mcp.enabled,
    )

    # Specialist agents
    qa_agent = providers.Singleton(
        create_qa_agent,
        model=llm_model,
        mcp_servers=mcp_servers,
    )

    # STEP 2: add new specialist agents here. Their file (e.g. agents/billing_agent.py)
    # must already exist; see the top of this file.
    # billing_agent = providers.Singleton(
    #     create_billing_agent, model=llm_model, mcp_servers=mcp_servers
    # )

    # STEP 3: add the new agent here, with the same key as in STEP 1, so the
    # router's choice ("billing") finds the right agent.
    _agent_registry = providers.Dict(
        qa=qa_agent,
        # billing=billing_agent,
    )

    # Router agent: reads the descriptions from STEP 1 to pick an agent. It uses
    # the same LLM as the specialists; for faster, cheaper routing you could
    # give it a smaller model:
    #   router_model = providers.Singleton(build_model, settings=fast_llm_settings)
    #   router_agent = providers.Singleton(create_router_agent, model=router_model, ...)
    router_agent = providers.Singleton(
        create_router_agent,
        model=llm_model,
        agent_registry=providers.Object(_AGENT_REGISTRY_DESCRIPTIONS),
    )

    # Orchestrator: asks the router which agent to use and runs it, or runs
    # several agents at once (fan-out).
    orchestrator = providers.Singleton(
        AgentOrchestrator,
        router_agent=router_agent,
        agent_registry=_agent_registry,
    )

    # Chat history: saved in the database, recent messages cached in Redis.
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

    # Services. Factory, not Singleton: each request gets its own service
    # object, which is cheap and keeps requests from sharing state.
    # Single-agent chat with the QA agent.
    chat_service = providers.Factory(
        ChatService,
        agent=qa_agent,
        conversation_manager=conversation_manager,
        prompt_store=prompt_store,
        vector_store=vector_store,
    )

    # Multi-agent chat: powers /chat/orchestrate and /chat/fan-out.
    orchestrate_service = providers.Factory(
        OrchestrateService,
        orchestrator=orchestrator,
        conversation_manager=conversation_manager,
        prompt_store=prompt_store,
        vector_store=vector_store,
    )

    # Document ingestion: powers POST /ingest. A Singleton so the embedder
    # client is reused; it keeps no state itself (the store tracks the chunks).
    ingestion_service = providers.Singleton(
        IngestionService,
        vector_store=vector_store,
        embedder=embedder,
    )
