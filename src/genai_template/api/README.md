# API

The HTTP endpoints of the app: how a request comes in, who is calling, and
which service does the work.

## What it is

The app's front door, built with FastAPI and the only folder that talks
HTTP. Each endpoint checks the request, finds out who is calling, and hands
the real work to a service in [services](../services/README.md). The
endpoints are in `v1/` and live under `/api/v1` (the `API__API_PREFIX`
setting): chat with the [agents](../agents/README.md), your conversations,
document ingestion for [RAG](../rag/README.md), and health checks.

```mermaid
flowchart LR
    C[Client] --> M["RequestContextMiddleware<br/>request ID + timer"]
    M --> R["router.py<br/>picks the v1/ route"]
    R --> A["deps.py + auth.py<br/>CurrentUser, or 401"]
    A --> H["route in v1/<br/>checks the body"]
    H <--> S["service<br/>from containers.py"]
    H --> M
    H -. error .-> E["exception_handlers.py<br/>standard JSON error"] --> M
    M --> C
```

A route gets what it needs by listing it as a parameter (a **dependency**,
which FastAPI fills in): `user: CurrentUser`, or a service via
`Depends(get_chat_service)`. Every error comes back as
`{"error_code", "message", "request_id", "details"}`.

## When to use it

Use it to call the app over HTTP (from a UI, a script or another service),
to add an endpoint, or to change how callers log in. Don't put business logic
here: put it in a service, where it can be tested and reused without HTTP.

## How to use it

Run the demo (fake LLM, SQLite, no keys; `AUTH__MODE=dev`, so every request
is `dev-user`), then call it:

```bash
make demo   # serves http://127.0.0.1:8000

curl -X POST http://127.0.0.1:8000/api/v1/ingest -H "Content-Type: application/json" \
  -d '{"text": "Refunds are possible within 30 days.", "source": "refund_policy.txt"}'

curl -X POST http://127.0.0.1:8000/api/v1/chat -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?"}'
# {"conversation_id": "...", "answer": {"answer": "...", "citations": [], "confidence": 0.0}}
```

Send the returned `conversation_id` back to continue the conversation.
Every response has an `X-Request-ID` header to quote when reporting a problem.

With `AUTH__MODE=api_key` (the default), each caller sends its key, and the
key tells the app which user is calling:

```bash
# .env:  AUTH__MODE=api_key  and  AUTH__API_KEYS='{"alice": "a-long-random-key"}'
curl -H "Authorization: Bearer a-long-random-key" http://127.0.0.1:8000/api/v1/sessions
```

A missing or unknown key gets a 401. The app refuses to start with
`AUTH__MODE=dev` unless `ENV` is `dev` or `test`. Browsers may call the API
only from the origins in `API__CORS_ORIGINS`.

## How to swap or extend it

- **New endpoints:** create `v1/<name>.py` with `router = APIRouter(prefix="/<name>")`,
  get your service from `request.app.state.container`, and add one
  `include_router` line in `router.py`.
- **New error status:** add your exception class to `_STATUS_MAP` in
  `exception_handlers.py`.
- **Real login (for example OIDC/JWT tokens from your identity provider):**
  change `authenticate()` in `auth.py` to check the token and return a `User`.
  Routes only ever ask for a `User`, so none of them change.

## Files in this folder

| File | What it does |
|---|---|
| `router.py` | Joins all `v1/` routers into `api_router`, which `main.py` mounts under `API__API_PREFIX`. |
| `auth.py` | Checks the `Authorization: Bearer <key>` header and returns the `User`; blocks unsafe dev mode at startup. |
| `deps.py` | The `CurrentUser` and `RequestId` dependencies that routes ask for. |
| `middleware.py` | Gives every request an ID, adds it to all its log lines, and times it. |
| `exception_handlers.py` | Turns every error into the standard JSON error with the right HTTP status. |
| `v1/chat.py` | `/chat` (one answer), `/chat/stream` (piece by piece), `/chat/orchestrate` (a router agent picks), `/chat/fan-out` (several agents at once). |
| `v1/sessions.py` | `/sessions`: list, read and delete your own conversations (someone else's give 404). |
| `v1/ingest.py` | `/ingest`: add, delete and list documents in the knowledge base. |
| `v1/health.py` | `/health` (is the process up?) and `/ready` (can it reach the database, Redis and the [vector store](../vectorstore/README.md)?). |
| `__init__.py`, `v1/__init__.py` | Mark the folders as packages and list their files. |
