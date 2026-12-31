"""Tracing: record each request and LLM call and send it to Arize Phoenix.

What it is:
    A trace is a timeline of one request: which route ran, which LLM calls
    and tools it used, and how long each step (a "span") took. Traces are
    sent with OpenTelemetry (the standard tracing library) to Arize Phoenix,
    a free web app that shows these timelines.

When to use it:
    To see why an answer was slow or wrong. Tracing is off by default; when
    it is off nothing here runs (no background thread, no network calls),
    but start_span() and @traced still work and simply record nothing.

How to use it:
    Start Phoenix (e.g. `docker run -p 6006:6006 arizephoenix/phoenix`),
    then set PHOENIX__ENABLED=true and, if Phoenix is elsewhere,
    PHOENIX_COLLECTOR_ENDPOINT (default http://localhost:6006/v1/traces).
    create_app() in main.py calls setup_tracing() and instrument_app().
    To add your own step to the timeline:

        with start_span("ingest", {"source": source}):
            ...

How to change it:
    To send traces to another OpenTelemetry backend, point the exporter in
    setup_tracing() at it. To trace another library, add its instrumentor
    to instrument_app().
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

if TYPE_CHECKING:
    from fastapi import FastAPI

    from genai_template.settings import Settings

_tracer_provider: TracerProvider | None = None


def setup_tracing(settings: Settings) -> TracerProvider | None:
    """Start sending traces to Phoenix, if PHOENIX__ENABLED is true.

    Spans are sent in batches by a background thread, so requests don't wait.

    Returns:
        The TracerProvider (the object that collects and sends spans), or
        None if tracing is off.
    """
    global _tracer_provider

    if not settings.phoenix.enabled:
        return None

    resource = Resource.create(
        {
            "service.name": settings.phoenix.service_name,
            "service.version": settings.phoenix.service_version,
            "deployment.environment": settings.env,
        }
    )

    _tracer_provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=settings.phoenix.collector_endpoint)
    _tracer_provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(_tracer_provider)

    return _tracer_provider


def instrument_app(app: FastAPI) -> None:
    """Turn on automatic tracing for FastAPI, httpx and pydantic-ai.

    Call it only when setup_tracing() returned a provider (main.py does
    this). A library whose tracing package is not installed is skipped.
    """
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except ImportError:
        pass

    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        HTTPXClientInstrumentor().instrument()
    except ImportError:
        pass

    try:
        # The openinference package doesn't list this class as exported, so
        # mypy can't see it. The import itself works.
        from openinference.instrumentation.pydantic_ai import (  # type: ignore[attr-defined]
            PydanticAIInstrumentor,
        )

        PydanticAIInstrumentor().instrument()
    except ImportError:
        pass


def shutdown_tracing() -> None:
    """Send any spans still waiting, then stop tracing. Called at app shutdown."""
    global _tracer_provider
    if _tracer_provider:
        _tracer_provider.shutdown()
        _tracer_provider = None


def get_tracer(name: str = "genai-template") -> trace.Tracer:
    """Return a tracer, the OpenTelemetry object that creates spans."""
    return trace.get_tracer(name)


def traced[F: Callable[..., Any]](name: str) -> Callable[[F], F]:
    """Record every call of the decorated function as a span named `name`.

    Works on normal and async functions, and keeps the function's exact
    type, so callers and mypy see the same signature.

    Example:
        @traced("rerank")
        async def rerank(results: list[SearchResult]) -> list[SearchResult]:
            ...
    """

    def decorator(func: F) -> F:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.start_as_current_span(name):
                return await func(*args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.start_as_current_span(name):
                return func(*args, **kwargs)

        import inspect

        if inspect.iscoroutinefunction(func):
            return cast(F, async_wrapper)
        return cast(F, sync_wrapper)

    return decorator


@contextmanager
def start_span(
    name: str, attributes: dict[str, Any] | None = None
) -> Generator[trace.Span, None, None]:
    """Record the code inside a `with` block as a span on the timeline.

    Args:
        name: Name of the step, shown in Phoenix.
        attributes: Extra details to attach to the span, e.g. {"user_id": "42"}.

    Yields:
        The span, so you can add more attributes inside the block.

    Example:
        with start_span("chat_service.chat", {"user_id": user_id}):
            answer = await agent.run(message)
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span
