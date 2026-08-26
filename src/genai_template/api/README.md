# API Layer — How a Request Flows Through This App

This folder is the **front door** of the application. It's the only part of
the code that talks HTTP. Its job is simple:

1. Receive an HTTP request
2. Hand it off to the right service (in `services/`) to do the real work
3. Turn whatever the service gives back into an HTTP response

No business logic lives here — just "translate HTTP in, translate HTTP out."

## What's in this folder

| File | What it's for, in plain words |
|---|---|
| `router.py` | Collects every endpoint file below into one big list of routes, so `main.py` only has to mount one thing |
| `deps.py` | Small reusable functions that supply common values to routes — who's calling, what's their request ID |
| `middleware.py` | Code that runs on the way in AND the way out of *every single request*, no matter which endpoint was called |
| `exception_handlers.py` | If something goes wrong anywhere, this decides what error message and status code the client actually sees |
| `v1/health.py` | "Are you alive?" checks |
| `v1/sessions.py` | View or delete a saved conversation |
| `v1/ingest.py` | Upload documents into the knowledge base |
| `v1/chat.py` | Send a message, get an answer back |

## The journey of one request, step by step

Picture a client sending `POST /api/v1/chat` with a message. Here's exactly
what happens, in order:

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Middleware
    participant R as Router
    participant D as Dependencies
    participant H as Route handler
    participant S as Service

    C->>M: 1. Sends the HTTP request
    M->>M: 2. Assigns a request ID, starts a timer
    M->>R: 3. Passes the request onward
    R->>R: 4. Matches the URL + method to the right function
    R->>D: 5. Gathers everything that function needs
    D->>H: 6. Hands those values to the function
    H->>S: 7. Calls the service to do the actual work
    S-->>H: 8. Returns a result
    H-->>M: 9. Result is packaged as a response
    M->>M: 10. Logs how long it took, adds response headers
    M-->>C: 11. Sends the response back
```

Walking through each step in plain language:

1. **The client sends a request.** A JSON body, a URL, an HTTP method (`POST`, `GET`, etc.).
2. **Middleware runs first, always.** It gives this request a unique ID (so it can be traced later in logs) and starts a stopwatch.
3. **The request moves inward.** Middleware doesn't do the actual work — it just wraps around everything else, like a security guard checking you in and out of a building.
4. **The router figures out which function should handle this.** `POST /chat` maps to a specific Python function in `chat.py`.
5. **Before that function runs, FastAPI gathers its "ingredients."** Things like: who is the user, what's the request ID, which service object should be used. This is what `Depends()` means in the code — "go get this value for me first."
6. **Those ingredients are handed to the function as arguments.**
7. **The function itself is short — it just calls a service** (e.g. `ChatService`) that does the real work: talking to the AI model, saving to the database, etc.
8. **The service finishes and returns a result** (e.g. an answer to the question).
9. **The route function wraps that result into a clean response shape** and returns it.
10. **Control passes back out through the middleware**, which now knows how long everything took, and stamps the response with a request ID and timing info.
11. **The client receives the final response.**

If anything goes wrong at any point in steps 4-9, it never reaches the client
as a raw crash — `exception_handlers.py` catches it and turns it into a
clean, readable error message instead.

## What is `Depends()`, really?

You'll see this pattern everywhere in the route files:
```python
async def chat(
    body: ChatRequest,
    user: CurrentUser,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
```
Think of it like ordering at a restaurant: you don't cook your own food, you
just say what you want, and the kitchen (FastAPI) brings it to your table
before you start eating (before your function body runs).

- `user: CurrentUser` → FastAPI runs a small function in `deps.py` that
  figures out who's making the request, and hands you the result.
- `service: ChatService = Depends(get_chat_service)` → FastAPI runs
  `get_chat_service()`, which fetches the one shared "toolbox" the whole app
  uses (the DI container), and pulls the `ChatService` out
  of it.

You never build these things yourself inside the route function — you just
declare "I need one of these," and it appears as a ready-to-use argument.

## Where different responsibilities live

- **"Is this input shaped correctly?"** → Pydantic models (`ChatRequest`,
  `IngestTextRequest`, etc.). If the JSON doesn't match, the client gets an
  automatic error before your code even runs.
- **"Who is making this request?"** → `deps.get_current_user()`.
- **"Are they allowed to touch this specific piece of data?"** → checked
  individually inside each route that needs it (e.g. `sessions.py` checks
  that a conversation actually belongs to the requesting user before
  returning or deleting it).
- **"Something broke — what do we tell the client?"** →
  `exception_handlers.py`. It looks at what kind of error occurred and
  returns a matching HTTP status code (like 404 for "not found", 422 for
  "bad input") along with a readable message.

## Why middleware wraps everything

`middleware.py`'s one job is to run **before and after** every request,
without exception. Structurally, it looks like this:
```python
async def dispatch(self, request, call_next):
    # ... anything here runs BEFORE the route ...
    response = await call_next(request)   # this line IS the route running
    # ... anything here runs AFTER the route ...
    return response
```
Everything between those two comments — routing, dependency lookup, your
function, the service, even error handling — happens *inside* that single
`call_next(request)` call. That's why middleware can measure total request
time and guarantee logging happens for literally every request, regardless
of which endpoint was hit or whether it succeeded or failed.
