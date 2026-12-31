# Observability

Logs and traces, so you can see what the app is doing and why an answer was
slow or wrong.

## What it is

- **Structured logs:** every log line is an event with named fields (time,
  level, module, your own details), not just a sentence. With `ENV=dev` they
  are coloured text; otherwise one JSON object per line, ready for a log
  collector. Built on structlog.
- **Traces:** a trace is a timeline of one request: which route ran, which
  LLM calls and tools it used, and how long each step (a **span**) took.
  Traces are sent with OpenTelemetry (the standard tracing library) to
  Arize Phoenix, a free web app that shows them.

When tracing is on, each log line also gets the `trace_id` and `span_id` of
its request, so you can jump from a log line to its trace.

## When to use it

- **Logging:** everywhere. Use `get_logger()` instead of `print()`.
- **Tracing:** when you need to inspect requests and LLM calls. It is off by
  default; when off, nothing runs and `start_span()` and `@traced` record
  nothing.

`create_app()` in `main.py` already calls `setup_logging()`, `setup_tracing()`
and `instrument_app()`, which traces FastAPI, httpx and pydantic-ai calls
automatically.

## How to use it

```python
from genai_template.observability.logging import get_logger
from genai_template.observability.tracing import start_span, traced

logger = get_logger(__name__)


@traced("rerank")
async def rerank(results): ...


with start_span("ingest", {"source": "policy.pdf"}):
    logger.info("Document ingested", source="policy.pdf", chunks=12)
```

To see traces, start Phoenix (`make compose-up`, or
`docker run -p 6006:6006 arizephoenix/phoenix`), then set in `.env`:

```bash
PHOENIX__ENABLED=true
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces   # the default
PHOENIX__SERVICE_NAME=genai-template                         # name shown in Phoenix
```

Open http://localhost:6006 to browse the traces.

## How to swap or extend it

- **Another tracing backend:** any OpenTelemetry backend that accepts OTLP
  over HTTP works; point `PHOENIX_COLLECTOR_ENDPOINT` at it, or change the
  exporter in `setup_tracing()`.
- **Trace another library:** add its OpenTelemetry instrumentor to
  `instrument_app()`.
- **Add a field to every log line:** add a step to `shared_processors` in
  `setup_logging()`, like `_add_otel_context()`.
- **Metrics** (counts over time, such as requests per minute): nothing ships
  yet. You could add counters in `metrics.py` with the OpenTelemetry metrics
  API or a Prometheus client.

## Files in this folder

| File | What it does |
|---|---|
| `logging.py` | `setup_logging()` and `get_logger()`: structured logs with trace ids. |
| `tracing.py` | `setup_tracing()`, `instrument_app()`, `start_span()` and `@traced`: traces sent to Phoenix. |
| `metrics.py` | A ready place for your own metrics (counters, timings). |
| `__init__.py` | Marks the folder as a package and lists the files above. |
