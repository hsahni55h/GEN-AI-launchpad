# GenAI Application Starter Kit

[![CI](https://github.com/hsahni55h/GEN-AI-launchpad/actions/workflows/ci.yml/badge.svg)](https://github.com/hsahni55h/GEN-AI-launchpad/actions/workflows/ci.yml)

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
│   │       ├── ingest.py         # POST /ingest, DELETE /ingest/{source}
│   │       ├── sessions.py       # GET /sessions, DELETE /sessions/{id}
│   │       └── health.py         # GET /api/v1/health, /api/v1/ready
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
│   │   └── embedder.py           # EmbeddingService (fake, or any pydantic-ai embedding model)
│   │
│   ├── vectorstore/
│   │   ├── base.py               # VectorStore protocol (interface definition)
│   │   ├── in_memory.py          # TF-IDF keyword store — zero deps, the default
│   │   └── azure_search.py       # Azure AI Search skeleton — not built yet, steps inside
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
│   │   ├── reliable_model.py     # Timeout, retries and clear errors around the LLM
│   │   ├── errors.py             # Turns LLM failures into API errors (502/504/429)
│   │   └── retry.py              # Which errors to retry, and how (tenacity)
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
├── tests/
│   ├── conftest.py               # Shared test fixtures
│   ├── unit/                     # Fast tests — no network, no Docker
│   └── integration/              # Full HTTP cycle with TestClient
│
├── .env.example                  # Every setting, explained. Copy to .env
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

Just want to try it first? Run `make demo`. It starts the API with no API key
and nothing else to install (fake AI, SQLite file, in-memory stores), so you
can skip the rest of these steps.

`.env.example` lists every setting with a short explanation. The copy is already
set up for your laptop (`ENV=dev`, no API key needed to call the API). Open `.env`
and pick a model: set `LLM__MODEL` (e.g. `openai:gpt-4o-mini` or `azure:<deployment>`)
and put its key in `LLM__API_KEY`. `.env.example` has one example per provider.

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

View LLM traces at **http://localhost:6006** (set `PHOENIX__ENABLED=true` in `.env` first; tracing is off by default)

---

## API Endpoints

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Send a message, get a response |
| `POST` | `/api/v1/chat/stream` | Streaming response (SSE): text pieces, then a `done` event (or an `error` event) |
| `POST` | `/api/v1/chat/orchestrate` | Route to the right specialist agent automatically |
| `POST` | `/api/v1/chat/fan-out` | Send to multiple agents in parallel and combine results |

**Example — basic chat:**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?"}'
```

The reply has a `conversation_id`. Send it back with the next message to
continue the same conversation:
`{"message": "And for sale items?", "conversation_id": "<id from the reply>"}`.
Unknown fields are rejected with a 422, so a typo can't be silently ignored.

**Example — orchestrated (router picks the right agent):**
```bash
curl -X POST http://localhost:8000/api/v1/chat/orchestrate \
  -H "Content-Type: application/json" \
  -d '{"message": "I need help with my invoice", "fallback_agent": "qa"}'
```

### RAG — Ingest Documents

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/ingest` | Ingest text into the knowledge base |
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
| `GET` | `/api/v1/sessions` | List your conversations, newest first (`?limit=20&offset=0`) |
| `GET` | `/api/v1/sessions/{id}` | One conversation |
| `GET` | `/api/v1/sessions/{id}/messages` | Its messages, oldest first |
| `DELETE` | `/api/v1/sessions/{id}` | Delete a session and its history |

### Health

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Basic liveness check (load balancer probe) |
| `GET` | `/api/v1/ready` | Readiness check: DB, Redis and vector store; 503 names what failed |

---

## Configuration

All settings come from environment variables. Every setting has a default in
`src/genai_template/settings.py`, and one rule decides who wins:

**environment variable > `.env` file (in the project root) > default in code.**

Names are `SECTION__SETTING` in capitals, e.g. `LLM__MODEL` or `API__PORT`.
Well-known short names such as `DATABASE_URL` and `REDIS_URL`
also work. See `.env.example` for the full list. `ENV` is `dev` or `prod`
(`test` is used by the automated tests).

### Switch the LLM Provider

Set `LLM__MODEL` to pydantic-ai's `"<provider>:<model name>"` string and put the
key in `LLM__API_KEY`. Any provider pydantic-ai supports works; see
`src/genai_template/llm/factory.py` and `.env.example` for every example.

```bash
LLM__MODEL=openai:gpt-4o-mini                 # OpenAI
LLM__MODEL=azure:gpt-4o                       # Azure OpenAI: also set LLM__AZURE_ENDPOINT
LLM__MODEL=anthropic:claude-sonnet-4-5        # needs: uv sync --extra anthropic
LLM__MODEL=google-gla:gemini-2.5-flash        # needs: uv sync --extra google
LLM__MODEL=bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0   # needs: uv sync --extra bedrock
LLM__MODEL=openai:llama3.2                    # Ollama: also set LLM__BASE_URL=http://localhost:11434/v1
LLM__MODEL=test                               # fake offline model, no key
```

### Switch the Vector Store

```bash
VECTOR_STORE__PROVIDER=in_memory      # default — keyword search, no external service needed
# VECTOR_STORE__PROVIDER=azure_search  # not built yet — see vectorstore/azure_search.py
```

### Switch the Embedding Provider

```bash
EMBEDDING__MODEL=fake                                # dev — zero vectors, no API calls
# EMBEDDING__MODEL=openai:text-embedding-3-small     # reuses LLM__API_KEY when LLM__MODEL is openai too
# EMBEDDING__MODEL=azure:<embedding deployment>      # reuses the LLM's Azure settings
```

For local development you can use `VECTOR_STORE__PROVIDER=in_memory` with `EMBEDDING__MODEL=fake` — the in-memory store uses keyword scoring so embeddings aren't needed.

---

## How-To Guides

### Add a New Specialist Agent

Adding a new agent takes 4 steps. Everything else (routing, fan-out, API) updates automatically.
The full step-by-step guide (with code samples) lives in the top-of-file docstring in
`src/genai_template/containers.py` — that's the authoritative copy, since most of the
steps are edits made in that file. In short: describe the agent's intent, write its
factory function, register both under the same key, done.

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
    async def search(
        self, query: str, top_k: int = 5, filters: dict | None = None
    ) -> list[SearchResult]: ...
    async def upsert(self, documents: list[dict]) -> list[str]: ...
    async def delete(self, ids: list[str]) -> None: ...
    async def delete_by_source(self, source: str, *, keep_ids: Collection[str] = ()) -> int: ...
    async def list_sources(self) -> list[str]: ...
    async def ping(self) -> None: ...
```

2. Add its name to `VectorStoreSettings.provider` in `settings.py`, and a branch in
   `_build_vector_store()` in `containers.py`. For example, if you added a Qdrant store:
```python
elif s.provider == "qdrant":
    from genai_template.vectorstore.qdrant import QdrantStore
    return QdrantStore(settings=s)
```

3. Set `VECTOR_STORE__PROVIDER=<your_store>` in your `.env`.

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

The API only accepts plain text. There is no endpoint that reads a file from the server's disk by path, because that would let a caller read any file the server can see. To ingest a PDF, DOCX or other file, extract its text on your side and send it to `POST /api/v1/ingest`.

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

Enable in `.env` (the server list is JSON):

```bash
MCP__ENABLED=true
MCP__CLIENT_SERVERS='[
  {"name": "filesystem", "transport": "stdio", "command": "npx",
   "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/your/data"]},
  {"name": "github", "transport": "stdio", "command": "npx",
   "args": ["-y", "@modelcontextprotocol/server-github"],
   "env": {"GITHUB_TOKEN": "your-github-token"}}
]'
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
        "LLM__MODEL": "openai:gpt-4o-mini",
        "LLM__API_KEY": "sk-..."
      }
    }
  }
}
```

The MCP server exposes a `chat` tool and a `search_knowledge_base` tool, plus a `conversation://` resource for reading history.

---

## Memory and Conversation History

Every chat session is automatically persisted. The memory layer has two levels:

- **Redis** — stores the last N messages in memory for fast access (how many: `MEMORY__HISTORY_LIMIT`, default 50, the same number the model is sent). Sessions expire after `REDIS__SESSION_TTL_SECONDS` (default: 30 minutes).
- **PostgreSQL** — stores the full conversation history durably. Survives restarts.

When a new message comes in, the ConversationManager loads recent messages from Redis (fast), and falls back to Postgres if the session isn't cached.

```bash
REDIS__SESSION_TTL_SECONDS=1800   # 30 minutes
MEMORY__HISTORY_LIMIT=50          # newest messages sent to the model (and cached); 50 is just an example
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
make demo          # Run the API with no keys or services (fake AI, SQLite)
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
| `ENV` | Environment name: `dev` or `prod` (default `prod`) |
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL` | Redis connection string |
| `LLM__MODEL` | The model, e.g. `azure:gpt-4o` or `openai:gpt-4o-mini` |
| `LLM__API_KEY` | The key for that model's provider |
| `LLM__AZURE_ENDPOINT` | Azure OpenAI resource URL (only for `azure:` models) |
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search endpoint (if using Azure Search) |
| `AZURE_SEARCH_API_KEY` | Azure AI Search API key |
| `PHOENIX__ENABLED` | `true` to send traces to Phoenix (off by default) |
| `PHOENIX_COLLECTOR_ENDPOINT` | OTLP endpoint for traces (e.g. `http://phoenix:6006/v1/traces`) |

### Docker

```bash
# Build
docker build -t genai-template .

# Create the database tables, then run
docker run --rm --env-file .env genai-template alembic upgrade head
docker run -p 8000:8000 --env-file .env genai-template
```

Or run the API with Postgres and Redis in one go (migrations run on start):

```bash
docker compose --profile full up -d --build
```

### Infrastructure Requirements

- **PostgreSQL 16+** — conversation history and prompt overrides
- **Redis 7+** — session cache
- **A vector store** — `in_memory` works today; `azure_search` is a skeleton you finish first
- **Arize Phoenix** or any OTLP-compatible collector

### Scaling

The app is stateless — scale horizontally behind a load balancer. Session state lives in Redis so any instance can serve any user.

```bash
# Production: run with gunicorn
gunicorn "genai_template.main:create_app()" \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

Tune `DATABASE__POOL_SIZE` and `DATABASE__MAX_OVERFLOW` to match your worker count (see the production section of `.env.example`).

---

## License

MIT. See [LICENSE](LICENSE).
