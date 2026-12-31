# GEN-AI Launchpad

**Production-ready building blocks to build GenAI applications right away:
agents, RAG, chat memory and MCP, with any LLM.**

[![Open in GitHub Codespaces](https://img.shields.io/badge/Open_in-Codespaces-2ea44f?logo=github)](https://codespaces.new/hsahni55h/GEN-AI-launchpad) [![CI](https://github.com/hsahni55h/GEN-AI-launchpad/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hsahni55h/GEN-AI-launchpad/actions/workflows/ci.yml) [![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## The idea behind this repository

I've been working in the GenAI space for a long time now, and one thing kept
bothering me. Every new project starts the same way: setting up the project
structure, choosing and installing packages, connecting a model, storing chat
history, adding document search, wiring up tools, handling errors, and
getting it ready to deploy. Countless tutorials and videos repeat that same
setup before they get to the part that matters: your actual idea.

The idea behind this repository is simple: GEN-AI Launchpad does all of that
for you, once and properly. It gives you production-ready building blocks for
agents, RAG, multi-agent systems and MCP, so you plug in your own LLM provider
and database and go straight to building a production-ready application. It
will save you a lot of time.

It is a backend: your web app, mobile app or any HTTP client talks to it over
HTTP, and AI apps such as Claude Desktop can use it over MCP. I built it
following solid software-engineering and design principles, so it stays
robust as your project grows:

- **Clear layers, swappable parts.** API, services, then agents, memory and
  RAG; the vector store, embedder, prompt store and agents sit behind small
  interfaces, and one container (dependency injection) connects them.
- **Settings checked at startup.** Every setting comes from environment
  variables (or a `.env` file) and is type-checked; a bad value stops the app
  with a clear message, and it defaults to safe production settings.
- **Strict code quality.** Strict type checks (mypy), linting with docstring
  rules and formatting (ruff), run by pre-commit hooks and in CI.
- **Tested on every change.** 280+ automated tests that run offline, including
  every demo, plus a Docker build on every pull request; `main` only accepts
  changes that pass.
- **Resilient and easy to watch.** LLM calls get timeouts, retries with
  backoff and clean errors; chat keeps working from the database if Redis is
  down; logs are structured, and every request can be traced.
- **Secure by default.** API-key login is on unless you choose dev mode, keys
  stay out of logs and tracebacks, and the repository has secret scanning,
  Dependabot and a security policy.
- **Reproducible.** One uv lock file pins every package, and a small
  multi-stage Docker image runs as a non-root user.
- **Explained in plain English.** Every folder has a short README and every
  file starts with a plain explanation, so you can change any part with
  confidence.

## Key features

Everything below ships today, is covered by tests, and works with the LLM
provider and database you plug in.

- **Any LLM provider.** OpenAI, Azure OpenAI, Anthropic, Google, AWS Bedrock,
  Groq, or a free local model through Ollama, picked with one setting.
- **Agents with tools.** A QA agent that searches your documents, a router
  that sends each message to the right agent, and fan-out that asks several
  agents at once.
- **RAG built in.** Add documents through the API; answers come with their
  sources.
- **Chat memory.** Conversations are saved in Postgres (or SQLite) and cached
  in Redis, and each user sees only their own.
- **MCP both ways.** Run the app as an MCP server for Claude Desktop and other
  MCP apps, and let your agents use tools from other MCP servers.
- **Built for real traffic.** API-key login, timeouts and retries for LLM
  calls, clear errors (429, 502, 504) when a provider is busy or down, and
  health and readiness checks.
- **Observability.** Structured logs with a request ID on every line, and
  optional traces of every request and LLM call in Arize Phoenix.
- **Docker ready.** A small production image, and one command to run the API
  with Postgres, Redis and Phoenix.
- **Runs with no keys.** A built-in fake LLM lets you try everything, and run
  the tests, offline and for free.

## What you can build with it

| You want... | Start from |
|---|---|
| A support bot or internal assistant that remembers the conversation | [Demo 1: chatbot](examples/1_chatbot/README.md) |
| Chat with your own documents (policies, manuals, wikis) | [Demo 2: chat with your docs](examples/2_chat_with_docs/README.md) |
| A team of agents, with a router that picks the right specialist | [Demo 3: agent team](examples/3_agent_team/README.md) |
| Your knowledge base as a tool in Claude Desktop or any MCP app | [Demo 4: MCP](examples/4_mcp/README.md) |
| Your own specialised agent with its own tools | [Demo 5: build your own agent](examples/5_build_your_own_agent/README.md) |

## From idea to production

Four steps from a first try to a production-ready app. You bring the LLM
provider and the database; the rest is already in place.

1. **Try it.** Run `make demo`, or open it in Codespaces with one click. No
   keys needed. See [Quick start](#quick-start-no-api-keys-needed).
2. **Plug in your provider.** Set `LLM__MODEL` and `LLM__API_KEY`, and pick
   your database and vector store. See [Plug in your own](#plug-in-your-own).
3. **Add your own agent.** Write its prompt, its code and its tools, and
   register it. See [Demo 5](examples/5_build_your_own_agent/README.md) and
   [agents/](src/genai_template/agents/README.md).
4. **Deploy.** Ship the Docker image with Postgres and Redis, turn on API-key
   login and tracing. See [Running in production](#running-in-production).

## Contents

- [The idea behind this repository](#the-idea-behind-this-repository)
- [Key features](#key-features)
- [What you can build with it](#what-you-can-build-with-it)
- [From idea to production](#from-idea-to-production)
- [What's inside](#whats-inside)
- [Built with](#built-with)
- [How a chat request flows](#how-a-chat-request-flows)
- [Quick start](#quick-start-no-api-keys-needed)
- [Install only what you need](#install-only-what-you-need)
- [Demos](#demos)
- [Building blocks](#building-blocks)
- [Plug in your own](#plug-in-your-own)
- [Configuration](#configuration)
- [Running in production](#running-in-production)
- [Design choices and how to extend them](#design-choices-and-how-to-extend-them)
- [Project layout](#project-layout)
- [Development commands](#development-commands)
- [Actively maintained](#actively-maintained)

## What's inside

```mermaid
flowchart LR
    client([Your app or curl]) --> api[HTTP API<br/>FastAPI]
    mcpclient([Claude Desktop or<br/>another MCP app]) --> mcpserver[MCP server]
    api --> services[Services]
    mcpserver --> services
    services --> agents[Agents]
    services --> memory[Chat memory]
    services --> rag[RAG: chunk + embed]
    agents --> llm[LLM provider<br/>OpenAI, Anthropic, ...]
    agents --> prompts[Prompts<br/>YAML files]
    agents --> store[(Vector store)]
    agents -.-> mcptools([Outside MCP tools])
    rag --> store
    memory --> db[(Database<br/>Postgres or SQLite)]
    memory --> cache[(Redis cache)]
```

- **API**: the HTTP endpoints (chat, add documents, list conversations, health).
- **Services**: the steps behind each endpoint, such as "load the history,
  run the agent, save the answer".
- **Agents**: an LLM plus instructions plus **tools** (functions the LLM may
  call). The example QA agent answers questions from your documents.
- **RAG** (retrieval-augmented generation): find the parts of your documents
  that relate to a question and give them to the LLM, so it answers from them
  instead of guessing.
- **Vector store**: where document pieces are stored and searched.
- **Chat memory**: saves each conversation, so the LLM knows what was said.
- **MCP** (Model Context Protocol, a standard way for AI apps to share tools):
  your agents can use tools from other MCP servers, and other AI apps can use
  this one.
- **Observability**: logs, plus optional traces (a timeline of each request
  and LLM call) in Arize Phoenix.

## Built with

| Tool | Used for | Why |
|---|---|---|
| [Python](https://www.python.org/) 3.12 + [uv](https://docs.astral.sh/uv/) | Language and package manager | uv installs everything in seconds from one lock file. |
| [FastAPI](https://fastapi.tiangolo.com/) | The HTTP API, including streamed replies | Fast, async, and writes the API docs for you. |
| [pydantic-ai](https://ai.pydantic.dev/) | Agents, tools and LLM calls | One API for every LLM provider; switch with one setting. |
| [Pydantic](https://docs.pydantic.dev/) + pydantic-settings | Data checks and settings from env vars | Bad input or settings fail early with a clear message. |
| [SQLAlchemy](https://www.sqlalchemy.org/) (async) + [Alembic](https://alembic.sqlalchemy.org/) | Saving conversations; database migrations | Works with Postgres in production and SQLite for the demo and tests. |
| [Redis](https://redis.io/) | Cache of recent chat messages | Fast reads; chat still works from the database if it is down. |
| [dependency-injector](https://python-dependency-injector.ets-labs.org/) | Wiring the blocks together in `containers.py` | Swap a part in one place; tests can plug in fakes. |
| [structlog](https://www.structlog.org/) + [OpenTelemetry](https://opentelemetry.io/) / [Arize Phoenix](https://phoenix.arize.com/) | Logs and traces | Readable logs in dev, JSON in production; see every LLM call on a timeline. |
| [MCP](https://modelcontextprotocol.io/) Python SDK | The MCP server and outside MCP tools | The standard way to share tools between AI apps. |
| [Docker](https://www.docker.com/), pytest, ruff, mypy | The app image and local Postgres, Redis, Phoenix; tests and checks | Same setup on every machine; CI runs the same checks. |

## How a chat request flows

What happens on `POST /api/v1/chat`:

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant S as ChatService
    participant M as Chat memory
    participant Q as QA agent
    participant L as LLM
    participant V as Vector store
    C->>A: POST /api/v1/chat
    A->>A: check the API key
    A->>S: chat(message, user)
    S->>M: load earlier messages
    S->>Q: run(message, history)
    Q->>L: question + instructions
    L-->>Q: "call search_knowledge_base"
    Q->>V: search
    V-->>Q: matching document pieces
    Q->>L: the pieces
    L-->>Q: answer
    S->>M: save the question and answer
    A-->>C: answer + conversation_id
```

Adding a document and answering from it (RAG):

```mermaid
flowchart TB
    subgraph add [Add a document: POST /api/v1/ingest]
        direction LR
        doc[Your text] --> chunk[Cut into chunks] --> embed[Embed each chunk]
    end
    store[(Vector store)]
    subgraph ask [Answer a question: POST /api/v1/chat]
        direction LR
        q[Question] --> agent[QA agent] --> answer[Answer]
    end
    embed --> store
    agent -->|search| store
    store -->|best chunks| agent
```

A **chunk** is a small piece of a document. An **embedding** is a list of
numbers that captures the meaning of a text, so a store can search by meaning.

## Quick start (no API keys needed)

**Try it in your browser.** One click opens a ready copy of the project in
GitHub Codespaces (an online VS Code), with everything installed:

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/hsahni55h/GEN-AI-launchpad)

When it has finished setting up, run `make demo` in its terminal. The fake AI
needs no key. For a real AI, add your own `LLM__MODEL` and `LLM__API_KEY` as
[Codespaces secrets](https://github.com/settings/codespaces) and allow them
for this repository before you open it (for example `openai:gpt-4o-mini` and
your key).

**Or on your own computer.** You need Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/)
(a fast Python package manager).

```bash
git clone https://github.com/hsahni55h/GEN-AI-launchpad.git
cd GEN-AI-launchpad
uv sync --all-extras
make demo
```

`--all-extras` installs every optional part. To install less, see
[Install only what you need](#install-only-what-you-need).

`make demo` starts the API on http://127.0.0.1:8000 with nothing else to
install: a fake LLM (it answers with placeholder text), a SQLite file
(`demo.db`) instead of Postgres, an in-app stand-in for Redis, and no login.
In a second terminal:

```bash
curl http://127.0.0.1:8000/api/v1/ready

curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "Returns are accepted within 30 days of purchase.", "source": "refund_policy.txt"}'

curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?"}'
```

The chat reply has a `conversation_id`. Send it back with the next message to
continue the same conversation. With the fake LLM the answer is placeholder
text; the next step makes it real.

**Use a real LLM.** Copy the example settings and pick a model:

```bash
cp .env.example .env
# in .env:  LLM__MODEL=openai:gpt-4o-mini   and   LLM__API_KEY=sk-...
make run
```

`make run` reads `.env` and restarts when you change code. The copied `.env`
turns on the interactive API docs at http://localhost:8000/docs. It points at
Postgres and Redis by default, so either start them with `make compose-up`
(needs Docker) and run `make migrate` once, or put
`DATABASE_URL=sqlite+aiosqlite:///./local.db` and `REDIS_URL=memory://` in
`.env` and run `make migrate`.

## Install only what you need

A plain `uv sync` gives you the API, agents, RAG, chat memory, the database
and Redis, logging and tracing, and the LLM providers OpenAI, Azure OpenAI and
any OpenAI-compatible server (such as Ollama). Add extras for the rest:

| I want to build... | Command |
|---|---|
| A simple chatbot with OpenAI or Ollama | `uv sync` |
| ...with Claude, Gemini, Bedrock or Groq | `uv sync --extra anthropic` (or `google`, `bedrock`, `groq`) |
| An MCP server, or agents that use outside MCP tools | `uv sync --extra mcp` |
| A store on Azure AI Search (you finish the skeleton) | `uv sync --extra azure` |
| Everything | `uv sync --all-extras` |

Extras can be combined: `uv sync --extra anthropic --extra mcp`. With pip:
`pip install -e ".[anthropic,mcp]"`. `uv sync` also installs the dev tools
(pytest, ruff, mypy); `make install` installs everything plus the git hooks.
With pip, use `pip install --group dev` (pip 25.1 or newer).

**Dropping a block.** Skipping an extra is enough for MCP and the extra
providers: the code only loads them when you turn them on. To delete code too:

- **MCP:** delete [`mcp/`](src/genai_template/mcp/README.md), then the
  `MCPSettings` lines in `settings.py` and `mcp_servers` in `containers.py`.
- **RAG (a plain chatbot):** delete [`rag/`](src/genai_template/rag/README.md),
  `api/v1/ingest.py` and its line in `api/router.py`,
  `services/ingestion_service.py`, `embedder` and `ingestion_service` in
  `containers.py`, and the `search_knowledge_base` tool in `agents/qa_agent.py`.

Then run `make typecheck lint test` to find anything left over (and delete
the tests for the removed code).

## Demos

Five small, runnable examples in [examples/](examples/). Demos 1 to 3 talk to
the app over HTTP: start it with `make demo`, then run the script in a
second terminal. Each works with the fake LLM and shows how to switch to a
real one (OpenAI, Claude, or a free local model with Ollama).

| Demo | What you'll see | Run it |
|---|---|---|
| [1. Chatbot](examples/1_chatbot/README.md) | A chat that remembers your name, a streamed answer, saved conversations | `uv run python examples/1_chatbot/run.py` |
| [2. Chat with your docs](examples/2_chat_with_docs/README.md) | RAG: add a document, ask about it, see the source, remove it | `uv run python examples/2_chat_with_docs/run.py` |
| [3. Agent team](examples/3_agent_team/README.md) | A router picking an agent, and several agents answering at once | `uv run python examples/3_agent_team/run.py` |
| [4. MCP](examples/4_mcp/README.md) | Claude Desktop searching your knowledge base | Step-by-step guide |
| [5. Build your own agent](examples/5_build_your_own_agent/README.md) | Adding a math helper agent with its own tool, step by step | `uv run python examples/5_build_your_own_agent/run.py` |

The tests run every demo, so they keep working as the code changes.

## Building blocks

Each folder has its own README with a small example and how to change it.

| Folder | What it gives you |
|---|---|
| [`api/`](src/genai_template/api/README.md) | The HTTP endpoints, login with API keys, error handling. |
| [`services/`](src/genai_template/services/README.md) | The steps behind each endpoint (chat, multi-agent chat, adding documents). |
| [`agents/`](src/genai_template/agents/README.md) | The QA agent, a router that picks an agent, and agent tools. |
| [`rag/`](src/genai_template/rag/README.md) | Cutting documents into chunks and embedding them. |
| [`vectorstore/`](src/genai_template/vectorstore/README.md) | Storing and searching document chunks. |
| [`llm/`](src/genai_template/llm/README.md) | Picking the LLM from settings, with timeouts and retries. |
| [`memory/`](src/genai_template/memory/README.md) | Saving and loading conversation history. |
| [`prompts/`](src/genai_template/prompts/README.md) | Loading the agents' instructions from YAML files (the files live in [`prompts/`](prompts/README.md)). |
| [`mcp/`](src/genai_template/mcp/README.md) | Using outside MCP tools, and running this app as an MCP server. |
| [`persistence/`](src/genai_template/persistence/README.md) | The database tables and connection ([migrations how-to](src/genai_template/persistence/migrations/README.md)). |
| [`observability/`](src/genai_template/observability/README.md) | Logs and traces. |

Three files tie them together: [`settings.py`](src/genai_template/settings.py)
(every setting), [`containers.py`](src/genai_template/containers.py) (builds
each part and connects them; the one place to swap an implementation) and
[`main.py`](src/genai_template/main.py) (creates the web app).

### API endpoints

All routes start with `/api/v1`. Outside dev mode every request except the
health checks needs `Authorization: Bearer <key>` (see
[api/](src/genai_template/api/README.md)).

| Method and path | What it does |
|---|---|
| `POST /chat` | Ask the QA agent. |
| `POST /chat/stream` | The same, sent back piece by piece (server-sent events). |
| `POST /chat/orchestrate` | A router agent picks the best agent for the message. |
| `POST /chat/fan-out` | Ask several agents at once and get every answer. |
| `POST /ingest` | Add a document (plain text) to the knowledge base. |
| `GET /ingest/sources` | List the documents in the knowledge base. |
| `DELETE /ingest/{source}` | Remove a document. |
| `GET /sessions` | List your conversations, newest first. |
| `GET /sessions/{id}`, `GET /sessions/{id}/messages` | One conversation and its messages. |
| `DELETE /sessions/{id}` | Delete a conversation. |
| `GET /health`, `GET /ready` | Is the app up? Are the database, cache and store reachable? |

## Plug in your own

**LLM provider.** Set `LLM__MODEL` to `"<provider>:<model name>"` and the key
in `LLM__API_KEY`. Any provider [pydantic-ai](https://ai.pydantic.dev/models/)
supports works. OpenAI, Azure OpenAI and OpenAI-compatible servers need no
extra install; for others run `uv sync --extra <name>` first.

```bash
LLM__MODEL=openai:gpt-4o-mini                     # OpenAI
LLM__MODEL=anthropic:claude-sonnet-4-5            # extra: anthropic
LLM__MODEL=google:gemini-2.5-flash                # extra: google
LLM__MODEL=bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0   # extra: bedrock, uses your AWS login
LLM__MODEL=groq:llama-3.3-70b-versatile           # extra: groq
LLM__MODEL=azure:<your deployment>                # also set LLM__AZURE_ENDPOINT
LLM__MODEL=openai:llama3.2                        # any OpenAI-compatible server (Ollama, vLLM, ...):
LLM__BASE_URL=http://localhost:11434/v1           #   also set its address
```

Use `LLM__API_KEY` rather than the provider's own variable (such as
`OPENAI_API_KEY`): the provider's variable is only read from the real
environment, not from `.env`. [`.env.example`](.env.example) has a full
example for each provider. Embeddings work the same way with
`EMBEDDING__MODEL` and reuse the LLM's key when both use the same provider
(see [rag/](src/genai_template/rag/README.md)).

**Database.** Any database SQLAlchemy supports with an async driver. Postgres
(the default) and SQLite are the ones tested: set `DATABASE_URL`, then run
`make migrate`. See [persistence/](src/genai_template/persistence/README.md).

**Vector store.** `in_memory` (the default) works with no setup but matches
words, not meaning, and forgets everything on restart. `azure_search` is a
ready skeleton: choosing it stops with the steps to complete it. To use
another store (for example pgvector or a hosted vector database), write a
class with the methods in
[`vectorstore/base.py`](src/genai_template/vectorstore/base.py) and select it
in `containers.py`; the [vectorstore README](src/genai_template/vectorstore/README.md)
shows how.

**Agents, tools and prompts.** Copy the QA agent to make your own, and
register it in `containers.py`; the router and the API pick it up. See
[agents/](src/genai_template/agents/README.md) and
[prompts/](src/genai_template/prompts/README.md).

## Configuration

All settings come from environment variables, with defaults in
[`settings.py`](src/genai_template/settings.py). The order is:
**environment variable > `.env` file > default in code.** Names are
`SECTION__SETTING` with two underscores, for example `LLM__MODEL`; a few
well-known short names also work (`DATABASE_URL`, `REDIS_URL`,
`AZURE_SEARCH_ENDPOINT`, `PHOENIX_COLLECTOR_ENDPOINT`). Every setting is listed
and explained in [`.env.example`](.env.example).

`ENV` is `dev` (your laptop) or `prod` (the default, so a forgotten setting
never leaves a server in laptop mode). Settings worth knowing:

| Setting | What it does |
|---|---|
| `AUTH__MODE`, `AUTH__API_KEYS` | `api_key` (default) needs a key on every request; `dev` needs none and is only allowed when `ENV=dev`. |
| `MEMORY__HISTORY_LIMIT` | How many of the newest messages are sent to the LLM (default 50). |
| `VECTOR_STORE__SEARCH_TOP_K` | The most results one search may return (default 20). |
| `API__DEBUG` | Turns on the `/docs` and `/redoc` pages. Keep it off in production. |
| `API__CORS_ORIGINS`, `API__CORS_ALLOW_CREDENTIALS` | Which web pages may call the API from a browser, and whether browsers may send cookies (off; login uses the header). |
| `PROMPT_STORE__HOT_RELOAD` | Re-read prompt files when you edit them. Dev only: it needs `watchdog` from the dev dependencies, which the Docker image doesn't include. |
| `PHOENIX__ENABLED` | Send traces to Arize Phoenix (`make compose-up` starts it on http://localhost:6006). |

## Running in production

The [`Dockerfile`](Dockerfile) builds a small image that runs the app with
gunicorn as a normal (non-root) user:

```bash
docker build -t genai-template .
docker run --rm --env-file .env genai-template alembic upgrade head   # create the tables
docker run -p 8000:8000 --env-file .env genai-template
```

`docker compose --profile full up -d --build` runs the API together with
Postgres, Redis and Phoenix, and creates the tables for you.

For a real deployment, set settings as environment variables or secrets on
your platform (the end of `.env.example` lists them): `ENV=prod`,
`AUTH__MODE=api_key` with `AUTH__API_KEYS`, a real LLM, a real Postgres
(`DATABASE_URL`) and Redis (`REDIS_URL`). Run `alembic upgrade head` before
each new version starts.

One thing to plan for: the built-in `in_memory` vector store lives inside
one process. Keep one worker (the image's default,
`WEB_CONCURRENCY=1`) while you use it. To run several workers or servers,
first plug in a shared store (see [Plug in your own](#plug-in-your-own)).
Conversations are already shared, because they live in Postgres and Redis.

## Design choices and how to extend them

These choices keep the code easy to read and change. Each one says how to
take it further when your app needs more.

- **Memory is a sliding window.** The LLM sees the newest 50 messages of a
  conversation, trimmed further to fit a token budget. Change the number with
  `MEMORY__HISTORY_LIMIT`. Older messages stay in the database. Redis only
  caches recent messages to make reads fast; if it is down, chat reads from
  the database (see [memory/](src/genai_template/memory/README.md)).
  Summarising old messages is built in and ready to switch on; see the
  commented-out call in
  [`services/chat_service.py`](src/genai_template/services/chat_service.py).
- **One shared knowledge base.** Every user searches the same documents,
  which suits a company wiki or help centre. To keep documents per user or
  per team, store an owner with each chunk and filter searches by it.
- **The MCP server is its own process.** With the `in_memory` store it keeps
  its own knowledge base, separate from the API's. Plug in a shared store and
  both see the same documents. Its `chat` tool
  saves conversations as one user (`MCP__SERVER_USER_ID`), in the same
  database and Redis as the API (see [mcp/](src/genai_template/mcp/README.md)).
- **Busy providers get a clean 429.** When the LLM provider still says "too
  many requests" after the retries, the API answers 429 with a friendly
  message. If your clients need the provider's `Retry-After` header, pass it
  on in [`api/exception_handlers.py`](src/genai_template/api/exception_handlers.py).
- **Metrics have a ready place.** Traces already show timings;
  [`observability/metrics.py`](src/genai_template/observability/metrics.py)
  is where you add your own counters.
- **Plain text in.** `POST /ingest` takes plain text. For PDFs or Word files,
  add a text extractor in front of it.

## Project layout

```text
src/genai_template/   the app: one folder per building block (see the table above)
  main.py             creates the FastAPI app
  containers.py       builds every part and connects them
  settings.py         all settings
prompts/              the agents' instructions (YAML files)
examples/             five runnable demos (see Demos above)
tests/                unit/ (single parts) and integration/ (full HTTP calls)
.env.example          every setting, explained; copy it to .env
docker-compose.yml    Postgres, Redis and Phoenix for local development
Dockerfile            the production image
Makefile              the commands below
```

## Development commands

```bash
make install      # install everything, plus the git pre-commit hooks
make demo         # run the API with no keys or services
make run          # run the API with your .env, restarting on code changes
make test         # run the tests (no API keys or Docker needed)
make lint         # check the code with ruff
make fmt          # format the code
make typecheck    # check types with mypy (strict)
make pre-commit   # run every check that runs before a commit
make migrate      # create or update the database tables
make migration msg="add users table"   # write a new migration
make compose-up   # start Postgres, Redis and Phoenix (compose-down stops them)
make help         # list all commands
```

## Actively maintained

I use this and keep improving it, so expect regular updates as the tools and
good practices move on. Feedback, issues and pull requests are very welcome;
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to get started. Found a
security problem? Please report it privately, as described in
[SECURITY.md](SECURITY.md).

If this saves you time, please give it a ⭐. It helps others find it.

## License

MIT. See [LICENSE](LICENSE).
