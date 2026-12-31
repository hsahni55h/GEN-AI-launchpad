# Services

The steps between an API endpoint and the agents: load the conversation, run
the agent, save the result.

## What it is

A **service** holds the work one request needs, so the
[API](../api/README.md) code only deals with HTTP and the
[agents](../agents/README.md) only deal with answering.

- **ChatService:** one agent (the QA agent) answers. It loads the conversation
  history, trimmed to fit the model's **context window** (the most text an LLM
  can read at once), runs the agent, and saves the question and reply with
  token counts and timing. It can also stream the reply piece by piece.
- **OrchestrateService:** the same, but the answer comes from the
  orchestrator: a router picks one agent, or several agents run at once.
  History is kept as text only, because each turn may be answered by a
  different agent with different tools.
- **IngestionService:** adds documents to the knowledge base. It splits text
  into **chunks** (small overlapping pieces), turns each into an
  **embedding** (a list of numbers that captures its meaning) and saves them
  in the [vector store](../vectorstore/README.md).

If an agent fails, nothing is saved, so no question is left without an answer.

## When to use it

| Endpoint (under `/api/v1`) | Service and method |
|---|---|
| `POST /chat`, `POST /chat/stream` | `ChatService.chat()`, `chat_stream()` |
| `POST /chat/orchestrate`, `POST /chat/fan-out` | `OrchestrateService.chat()`, `fan_out()` |
| `POST /ingest`, `GET /ingest/sources`, `DELETE /ingest/{source}` | `IngestionService.ingest_text()`, `list_sources()`, `delete_document()` |

Also call them from your own scripts or jobs, e.g. to load documents in bulk.

## How to use it

Get a service from the container (routes do this with `get_chat_service()`
in `api/v1/chat.py`):

```python
chat = container.chat_service()
conversation_id, answer = await chat.chat("What is our refund policy?", user_id="alice")
# Pass conversation_id back to continue the same conversation.
conversation_id, answer = await chat.chat("And for sale items?", "alice", conversation_id)

routed = container.orchestrate_service()
_, result = await routed.chat("Where is my invoice?", "alice", fallback_agent="qa")
print(result.agent_name, result.to_text())

ingest = container.ingestion_service()
doc = await ingest.ingest_text("Refunds within 30 days...", source="refund_policy.txt")
print(doc.chunk_count)
```

Settings that matter: `MEMORY__HISTORY_LIMIT` (how many past messages are
loaded; see [memory](../memory/README.md)), and the settings of the parts the
services use: `LLM__MODEL`, `VECTOR_STORE__PROVIDER`, `EMBEDDING__MODEL`.

## How to swap or extend it

- **Use another agent for `/chat`:** pass it as `agent=` to `ChatService` in
  [`containers.py`](../containers.py).
- **Give agents more inputs:** add a field to `AgentDeps`
  (`agents/base.py`) and fill it in the service's `_prepare()` method.
- **Combine routing and fan-out:** add a method to `OrchestrateService`, for
  example call `fan_out()` only when `result.routing.confidence` is low.
- **Change ingestion:** chunking is in [rag](../rag/README.md)
  (`rag/chunker.py`), the embedding model in `rag/embedder.py`.
- **Add a new service:** write a class that takes its parts as constructor
  arguments, add a `providers.Factory(...)` line for it in `containers.py`,
  and call it from a route.

## Files in this folder

| File | What it does |
|---|---|
| `chat_service.py` | `ChatService`: one agent answers, with `chat()` and streaming `chat_stream()`. |
| `orchestrate_service.py` | `OrchestrateService`: routed (`chat()`) or multi-agent (`fan_out()`) turns. |
| `ingestion_service.py` | `IngestionService`: chunk, embed, save, list and delete documents. |
| `__init__.py` | Marks the folder as a package and lists the files above. |
