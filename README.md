# GenAI Application Starter Kit

A **production-ready Python backend template** for building GenAI applications. Fork it, replace the example domain logic, and ship. No UI — pure backend.

**What you get out of the box:**

- A working Q&A chat agent with conversation memory
- A full RAG pipeline (ingest documents → ask questions)
- Multi-agent orchestration (route requests to specialist agents)
- MCP (Model Context Protocol) integration — consume and expose tools
- Structured observability (traces, logs, metrics)
- Layered configuration, dependency injection, and a test suite

This is a **template, not a product**. Every piece is documented and designed to be replaced or extended for your specific use case.

---

## What Can I Build With This?

| Use Case | How |
|---|---|
| **Q&A chatbot over your documents** | Ingest docs via `/ingest`, ask via `/chat` |
| **Customer support agent** | Add a support specialist agent, point it at your KB |
| **RAG-powered search** | Use the ingestion pipeline + vector store directly |
| **Multi-agent system** | Add specialist agents; the router dispatches automatically |
| **Claude Desktop integration** | Run the built-in MCP server, connect in `claude_desktop_config.json` |
| **Structured data extraction** | Define a Pydantic output model; the agent returns typed JSON |
| **Any domain-specific assistant** | Swap the system prompt and tools; everything else stays |

---

## Architecture

```
HTTP Client
    │
    ▼
FastAPI  (/api/v1/chat, /ingest, /sessions, /health)
    │
    ├── ChatService          — single-agent Q&A
    ├── OrchestrateService   — multi-agent routing + fan-out
    └── IngestionService     — RAG document ingestion
          │
          ├── AgentOrchestrator
          │     ├── RouterAgent      — classifies intent
          │     └── Specialist Agents (QA, …your agents here)
          │           └── Pydantic AI Agent
          │                 ├── LLM (Azure OpenAI / OpenAI / Anthropic)
          │                 ├── Tools (search_knowledge_base, …)
          │                 └── MCP Servers (filesystem, GitHub, Postgres, …)
          │
          ├── ConversationManager
          │     ├── Redis       — fast session cache (last N messages)
          │     └── PostgreSQL  — durable conversation history
          │
          ├── VectorStore
          │     ├── InMemoryVectorStore  — dev/test (keyword search, no deps)
          │     └── Azure AI Search      — production (semantic search)
          │
          ├── EmbeddingService
          │     ├── FakeEmbeddingService    — dev/test (zero vectors)
          │     ├── OpenAIEmbeddingService  — OpenAI API
          │     └── AzureOpenAIEmbeddingService
          │
          └── PromptStore
                ├── YAML files  — version-controlled prompts
                └── Database    — runtime prompt overrides
```

Observability (Arize Phoenix) auto-instruments every LLM call, tool execution, database query, and HTTP request.

---

## Project Structure

```
genai-starter-kit/
│
├── src/genai_template/
│   ├── main.py                   # FastAPI app entry point
│   ├── containers.py             # Dependency injection — all wiring in one place
│   ├── settings.py               # Typed config (pydantic-settings)
│   ├── exceptions.py             # Custom exception types
│   │
│   ├── api/
│   │   ├── router.py             # Registers all route modules
│   │   ├── deps.py               # Reusable FastAPI dependencies (auth, request ID)
│   │   ├── middleware.py         # Logging, request ID injection
│   │   ├── exception_handlers.py # Global error → HTTP response mapping
│   │   └── v1/
│   │       ├── chat.py           # POST /chat, /chat/stream, /chat/orchestrate, /chat/fan-out
│   │       ├── ingest.py         # POST /ingest, /ingest/file, DELETE /ingest/{source}
│   │       ├── sessions.py       # GET /sessions, DELETE /sessions/{id}
│   │       └── health.py         # GET /health, /health/ready
│   │
│   ├── agents/
│   │   ├── base.py               # AgentDeps — shared dependency dataclass
│   │   ├── qa_agent.py           # Example: Q&A specialist agent
│   │   ├── orchestrator.py       # Router agent + AgentOrchestrator (fan-out, routing)
│   │   └── tools/
│   │       ├── retrieval.py      # search_knowledge_base tool
│   │       └── parallel.py       # run_tools_parallel — async tool fan-out helper
│   │
│   ├── services/
│   │   ├── chat_service.py       # Single-agent chat pipeline
│   │   ├── orchestrate_service.py# Multi-agent orchestration pipeline
│   │   └── ingestion_service.py  # RAG ingestion: chunk → embed → upsert
│   │
│   ├── rag/
│   │   ├── chunker.py            # chunk_document() — fixed-size + paragraph strategies
│   │   └── embedder.py           # EmbeddingService (fake / openai / azure_openai)
│   │
│   ├── vectorstore/
│   │   ├── base.py               # VectorStore protocol (interface definition)
│   │   ├── in_memory.py          # TF-IDF keyword store — zero deps, dev/test
│   │   └── azure_search.py       # Azure AI Search adapter — production
│   │
│   ├── memory/
│   │   ├── manager.py            # ConversationManager — Redis + Postgres
│   │   ├── session_cache.py      # Redis session cache
│   │   ├── conversation_repo.py  # PostgreSQL conversation repository
│   │   ├── session.py            # Session data models
│   │   └── token_utils.py        # Token estimation helpers
│   │
│   ├── mcp/
│   │   ├── client.py             # build_mcp_servers() — connect to external MCP servers
│   │   ├── server.py             # FastMCP server — expose this app as an MCP server
│   │   └── settings.py           # MCPServerConfig, MCPSettings
│   │
│   ├── prompts/
│   │   ├── yaml_store.py         # Load prompts from YAML files (hot-reload in dev)
│   │   ├── db_store.py           # Load prompts from database (runtime overrides)
│   │   └── composite.py          # Merges yaml + db stores (db takes precedence)
│   │
│   ├── persistence/
│   │   ├── database.py           # Async SQLAlchemy engine + session factory
│   │   └── models.py             # ORM models (conversations, messages, prompts)
│   │
│   ├── llm/
│   │   ├── factory.py            # build_model() — creates the right LLM from config
│   │   └── retry.py              # Tenacity retry wrappers for LLM calls
│   │
│   └── observability/
│       ├── logging.py            # Structlog setup (JSON in prod, pretty in dev)
│       ├── tracing.py            # OpenTelemetry + Arize Phoenix setup
│       └── metrics.py            # Custom metrics helpers
│
├── prompts/
│   ├── system/qa_agent.yaml      # System prompt for the QA agent
│   └── user/qa_user_template.yaml# User message template
│
├── config/
│   ├── base.yaml                 # Default config for all environments
│   ├── dev.yaml                  # Dev overrides (hot-reload, in-memory stores)
│   ├── staging.yaml              # Staging overrides
│   └── prod.yaml                 # Production overrides
│
├── tests/
│   ├── conftest.py               # Shared test fixtures
│   ├── unit/                     # Fast tests — no network, no Docker
│   └── integration/              # Full HTTP cycle with TestClient
│
├── .env.example                  # Copy to .env and fill in secrets
├── docker-compose.yml            # Postgres + Redis + Phoenix
├── Dockerfile                    # Production container
├── Makefile                      # Common dev commands
└── pyproject.toml                # Dependencies, ruff, mypy, pytest config
```

---

## Tech Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12+ |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| Agent framework | [Pydantic AI](https://ai.pydantic.dev/) |
| API | FastAPI + Uvicorn |
| Dependency injection | dependency-injector |
| Config | pydantic-settings + layered YAML |
| Database | PostgreSQL (SQLAlchemy 2.0 async + asyncpg) |
| Cache | Redis (redis.asyncio) |
| Vector store | In-memory (dev) / Azure AI Search (prod) |
| Observability | Arize Phoenix + OpenInference + structlog |
| Testing | pytest + Pydantic AI TestModel (no API calls) |
| Linter / formatter | Ruff |
| Type checker | mypy (strict) |

---

## Quickstart

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (install with `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Docker (for Postgres, Redis, Phoenix)

### 1. Install dependencies

```bash
uv sync --all-extras
```

> `--all-extras` installs optional packages for Azure AI Search and MCP.
> For a minimal install without Azure or MCP: `uv sync`

### 2. Set up environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your credentials. At minimum you need one of:
- `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_DEPLOYMENT`
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`

For local development with the in-memory vector store, you don't need Azure Search credentials.

### 3. Start infrastructure

```bash
docker compose up -d
```

This starts:
- **PostgreSQL** on port `5432` — conversation history
- **Redis** on port `6379` — session cache
- **Arize Phoenix** on port `6006` — LLM traces and observability

### 4. Run database migrations

```bash
make migrate
```

### 5. Start the server

```bash
make run
```

The API is now live at **http://localhost:8000**

Browse the auto-generated API docs at **http://localhost:8000/docs**

View LLM traces at **http://localhost:6006**

---

## API Endpoints

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Send a message, get a response |
| `POST` | `/api/v1/chat/stream` | Streaming response (SSE) |
| `POST` | `/api/v1/chat/orchestrate` | Route to the right specialist agent automatically |
| `POST` | `/api/v1/chat/fan-out` | Send to multiple agents in parallel and combine results |

**Example — basic chat:**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?", "session_id": "user-123"}'
```

**Example — orchestrated (router picks the right agent):**
```bash
curl -X POST http://localhost:8000/api/v1/chat/orchestrate \
  -H "Content-Type: application/json" \
  -d '{"message": "I need help with my invoice", "session_id": "user-123"}'
```

### RAG — Ingest Documents

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/ingest` | Ingest text into the knowledge base |
| `POST` | `/api/v1/ingest/file` | Ingest a file from the server filesystem |
| `DELETE` | `/api/v1/ingest/{source}` | Remove a document from the knowledge base |
| `GET` | `/api/v1/ingest/sources` | List all ingested document sources |

**Example — ingest a document, then ask about it:**
```bash
# 1. Ingest
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Our refund policy allows returns within 30 days of purchase...",
    "source": "refund_policy.txt"
  }'

# 2. Ask
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?"}'
```

### Sessions

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/sessions` | List active sessions |
| `DELETE` | `/api/v1/sessions/{id}` | Delete a session and its history |

### Health

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Basic liveness check (load balancer probe) |
| `GET` | `/health/ready` | Readiness check (verifies DB + Redis are reachable) |

---

## Configuration

Configuration is layered: `base.yaml` → `{env}.yaml` → environment variables → `.env` (dev only).

**Environment variables always win.** Secrets (API keys, passwords) must come from environment variables only — never from YAML files.

### Switch the LLM Provider

In `config/dev.yaml` or via env vars:

```yaml
# Azure OpenAI (default)
llm:
  provider: "azure_openai"
  model_name: "gpt-4o"

# OpenAI direct
llm:
  provider: "openai"
  model_name: "gpt-4o-mini"

# Anthropic Claude
llm:
  provider: "anthropic"
  model_name: "claude-sonnet-4-20250514"
```

Required environment variables per provider:

| Provider | Required env vars |
|---|---|
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |

### Switch the Vector Store

```yaml
vector_store:
  provider: "in_memory"    # dev — keyword search, no external service needed
  # provider: "azure_search"  # production — requires Azure credentials
```

### Switch the Embedding Provider

```yaml
embedding:
  provider: "fake"          # dev — zero vectors, no API calls
  # provider: "openai"      # requires OPENAI_API_KEY
  # provider: "azure_openai"# requires Azure OpenAI credentials
  model: "text-embedding-3-small"
```

For local development you can use `vector_store.provider: "in_memory"` with `embedding.provider: "fake"` — the in-memory store uses keyword scoring so embeddings aren't needed.

---

## How-To Guides

### Add a New Specialist Agent

Adding a new agent takes 4 steps. Everything else (routing, fan-out, API) updates automatically.

**Step 1** — Add a description to `_AGENT_REGISTRY_DESCRIPTIONS` in `containers.py`:
```python
_AGENT_REGISTRY_DESCRIPTIONS: dict[str, str] = {
    "qa": "Answer questions and retrieve information from the knowledge base",
    "billing": "Handle billing, invoice, and payment-related questions",  # ← add this
}
```

**Step 2** — Create your agent factory in `src/genai_template/agents/billing_agent.py`:
```python
from pydantic import BaseModel
from pydantic_ai import Agent
from genai_template.agents.base import AgentDeps

class BillingOutput(BaseModel):
    answer: str
    invoice_id: str | None = None

def create_billing_agent(model, mcp_servers=None):
    agent = Agent(
        model,
        result_type=BillingOutput,
        system_prompt="You are a billing assistant...",
        mcp_servers=mcp_servers or [],
    )
    return agent
```

**Step 3** — Add a Singleton provider in `containers.py`:
```python
from genai_template.agents.billing_agent import create_billing_agent

billing_agent = providers.Singleton(create_billing_agent, model=llm_model, mcp_servers=mcp_servers)
```

**Step 4** — Register in the agent registry dict in `containers.py`:
```python
_agent_registry = providers.Dict(
    qa=qa_agent,
    billing=billing_agent,   # ← add this
)
```

That's it. The router agent learns about the new agent from the description in Step 1, and `/chat/orchestrate` will start routing billing questions to your new agent.

### Add a System Prompt

Create a YAML file in `prompts/system/`:

```yaml
# prompts/system/billing_agent.yaml
name: system/billing_agent
version: v1
template: |
  You are a billing assistant for {{ company_name }}.
  You help customers with invoices, payments, and subscription questions.
  Always verify the invoice ID before making any changes.
model_hints:
  temperature: 0.1
  max_tokens: 1024
metadata:
  author: your-name
  description: System prompt for the billing agent
  tags: [billing, v1]
```

Load it in your agent:
```python
prompt = await ctx.deps.prompt_store.get("system/billing_agent")
rendered = prompt.render(company_name="Acme Corp")
```

Prompts support Jinja2 templating. Increment `version` when making changes — the store always serves the latest.

### Add a Tool to an Agent

```python
# src/genai_template/agents/tools/invoice_tool.py
from pydantic_ai import RunContext
from genai_template.agents.base import AgentDeps

async def get_invoice(ctx: RunContext[AgentDeps], invoice_id: str) -> dict:
    """Retrieve invoice details by ID. The docstring is the tool description shown to the LLM."""
    # Use ctx.deps to access vector_store, conversation_manager, etc.
    result = await ctx.deps.vector_store.search(f"invoice {invoice_id}", top_k=1)
    return {"invoice_id": invoice_id, "details": result}

# Register on your agent:
agent.tool(get_invoice)
```

### Swap the Vector Store

1. Implement the `VectorStore` protocol from `src/genai_template/vectorstore/base.py`:
```python
class YourVectorStore:
    async def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> list[SearchResult]: ...
    async def upsert(self, documents: list[dict]) -> list[str]: ...
    async def delete(self, ids: list[str]) -> None: ...
    async def count(self) -> int: ...
```

2. Add a branch in `_build_vector_store()` in `containers.py`:
```python
elif s.provider == "qdrant":
    from genai_template.vectorstore.qdrant import QdrantStore
    return QdrantStore(settings=s)
```

3. Set `vector_store.provider: "qdrant"` in your config.

---

## RAG Pipeline

The RAG (Retrieval-Augmented Generation) pipeline lets your agents answer questions about your own documents.

```
Your Document
    │
    ▼
POST /api/v1/ingest
    │
    ├── 1. Chunker      — splits text into overlapping pieces
    ├── 2. Embedder     — converts each chunk to a vector
    └── 3. Vector Store — stores chunks + vectors + metadata
                              │
                              ▼
                    POST /api/v1/chat
                         │
                         ▼
                    QA Agent calls search_knowledge_base()
                         │
                         ▼
                    Vector Store returns top-K relevant chunks
                         │
                         ▼
                    LLM answers using the retrieved context
```

### Chunking Strategies

Two strategies are available via the `chunk_strategy` field on the ingest request:

- `"fixed"` (default) — splits every N characters with overlap. Reliable for any document type.
- `"paragraph"` — splits on double newlines. Better for articles, policies, and prose.

```bash
# Ingest with paragraph chunking and custom chunk size
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "text": "...",
    "source": "policy.txt",
    "chunk_strategy": "paragraph",
    "chunk_size": 800
  }'
```

### Adding More File Types

The `POST /api/v1/ingest/file` endpoint currently supports `.txt`, `.md`, and `.rst`. To add PDF or DOCX support, extend `_read_file()` in `services/ingestion_service.py` (instructions are in the file comments).

---

## Multi-Agent Orchestration

The orchestration layer lets you run several specialist agents behind a single API endpoint. A router agent (backed by an LLM) reads the user's message and decides which specialist should handle it.

### How It Works

```
User message
    │
    ▼
RouterAgent  — "This is a billing question"
    │
    ▼
BillingAgent — answers the question
    │
    ▼
Response returned to user
```

For `/chat/fan-out`, the message is sent to multiple agents in parallel and all responses are returned:

```
User message
    ├── QA Agent      → answer 1
    ├── BillingAgent  → answer 2   (all running at the same time)
    └── SupportAgent  → answer 3
             │
             ▼
    All results returned together
```

---

## MCP Integration

[MCP (Model Context Protocol)](https://modelcontextprotocol.io/) lets your agents use external tools, and lets external clients (like Claude Desktop) talk to this app.

### Use External MCP Servers (Agent Gets New Tools)

Enable in `config/dev.yaml`:

```yaml
mcp:
  enabled: true
  client_servers:
    - name: filesystem
      transport: stdio
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/your/data"]

    - name: github
      transport: stdio
      command: npx
      args: ["-y", "@modelcontextprotocol/server-github"]
      env:
        GITHUB_TOKEN: "${GITHUB_TOKEN}"
```

Once enabled, agents automatically get the MCP server's tools — no code changes needed.

### Expose This App as an MCP Server (Claude Desktop Integration)

Run the MCP server:

```bash
# stdio mode (for Claude Desktop)
python -m genai_template.mcp.server

# HTTP mode (for shared team access)
python -m genai_template.mcp.server --transport http --port 8001
```

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "genai-template": {
      "command": "python",
      "args": ["-m", "genai_template.mcp.server"],
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

The MCP server exposes a `chat` tool and a `search_knowledge_base` tool, plus a `conversation://` resource for reading history.

---

## Memory and Conversation History

Every chat session is automatically persisted. The memory layer has two levels:

- **Redis** — stores the last N messages in memory for fast access (configurable via `redis.max_cached_messages`). Sessions expire after `redis.session_ttl_seconds` (default: 30 minutes).
- **PostgreSQL** — stores the full conversation history durably. Survives restarts.

When a new message comes in, the ConversationManager loads recent messages from Redis (fast), and falls back to Postgres if the session isn't cached.

```yaml
# config/base.yaml
redis:
  session_ttl_seconds: 1800   # 30 minutes
  max_cached_messages: 50     # messages kept in Redis per session
```

---

## Observability

### Traces (Arize Phoenix)

Open **http://localhost:6006** after starting Docker.

Every LLM call, tool execution, database query, and HTTP request is traced automatically. You can see exactly what your agent called, with what arguments, and how long it took.

### Structured Logs

Logs are JSON in production and human-readable in development. Every log line includes `request_id`, `conversation_id`, and trace correlation IDs so you can jump from a log line directly to the relevant trace.

```bash
# Development logs look like:
[2024-01-01 12:00:00] INFO  chat_service  Starting chat  session_id=abc123
[2024-01-01 12:00:01] INFO  qa_agent      Tool called    tool=search_knowledge_base query="refund policy"
[2024-01-01 12:00:02] INFO  chat_service  Chat complete  duration_ms=1240
```

---

## Testing

```bash
# Run all tests
make test

# Run with HTML coverage report
uv run pytest --cov=src --cov-report=html
# Open htmlcov/index.html to view

# Run a specific test file
uv run pytest tests/unit/test_qa_agent.py -v
```

### Key Patterns

**TestModel** replaces the LLM with a deterministic fake — no API key needed, tests run instantly:

```python
from pydantic_ai.models.test import TestModel

def test_agent_returns_structured_output():
    agent = create_qa_agent(model=TestModel())
    result = agent.run_sync("What is the policy?", deps=fake_deps)
    assert isinstance(result.data, QAResponse)
```

**DI overrides** let you swap any component for a fake in tests:

```python
# In conftest.py
container.vector_store.override(providers.Object(FakeVectorStore()))
container.redis_client.override(providers.Object(fakeredis.FakeRedis()))
```

---

## Development Commands

```bash
make install       # Install all dependencies
make run           # Start dev server with hot reload (http://localhost:8000)
make test          # Run tests with coverage
make lint          # Check code with ruff
make fmt           # Auto-format code (ruff)
make typecheck     # Run mypy strict type checking
make migrate       # Apply database migrations
make migration     # Create a new migration (usage: make migration msg="add users table")
make compose-up    # Start Postgres + Redis + Phoenix
make compose-down  # Stop infrastructure
make compose-logs  # Tail Docker logs
make pre-commit    # Run all pre-commit hooks
make clean         # Remove build artifacts and caches
make help          # Show all commands
```

---

## Deployment

### Environment Variables (Required in Production)

| Variable | Description |
|---|---|
| `ENV` | Environment name: `dev`, `staging`, or `prod` |
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL` | Redis connection string |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource URL (if using Azure) |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
| `AZURE_OPENAI_DEPLOYMENT` | Deployment name |
| `OPENAI_API_KEY` | OpenAI API key (if using OpenAI directly) |
| `ANTHROPIC_API_KEY` | Anthropic API key (if using Anthropic) |
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search endpoint (if using Azure Search) |
| `AZURE_SEARCH_API_KEY` | Azure AI Search API key |
| `PHOENIX_COLLECTOR_ENDPOINT` | OTLP endpoint for traces (e.g. `http://phoenix:6006/v1/traces`) |

### Docker

```bash
# Build
docker build -t genai-template .

# Run
docker run -p 8000:8000 --env-file .env genai-template
```

### Infrastructure Requirements

- **PostgreSQL 16+** — conversation history and prompt overrides
- **Redis 7+** — session cache
- **Azure AI Search** (or use `in_memory` for simple deployments)
- **Arize Phoenix** or any OTLP-compatible collector

### Scaling

The app is stateless — scale horizontally behind a load balancer. Session state lives in Redis so any instance can serve any user.

```bash
# Production: run with gunicorn
gunicorn genai_template.main:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

Tune `database.pool_size` and Redis pool size in `config/prod.yaml` to match your worker count.

---

## License

MIT
