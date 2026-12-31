"""Tracing: records each request and LLM call and sends it to Arize Phoenix.

A "trace" is a timeline of one request: which route ran, which LLM calls it
made, which tools it used and how long each step took. Phoenix is a free web
app that shows these timelines.

ON AND OFF
───────────────────────────────────────────────────────────────────────────────
Tracing is OFF by default. Turn it on with one setting:

    PHOENIX__ENABLED=true
    PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces   (the default)

Start Phoenix first (e.g. `docker run -p 6006:6006 arizephoenix/phoenix`),
otherwise the exporter logs a "connection refused" error for every batch.

When it is off, nothing here runs: no exporter, no background thread, no
network calls. start_span() and @traced still work; they just record nothing.

Nothing happens on import either. create_app() in main.py calls
setup_tracing() and instrument_app(), and the server builds the app with
`uvicorn --factory genai_template.main:create_app`.

WHAT IS HERE
───────────────────────────────────────────────────────────────────────────────
- setup_tracing():  creates the exporter that sends traces to Phoenix.
- instrument_app(): turns on automatic tracing for FastAPI, httpx and Pydantic AI.
- start_span() / @traced: add your own named step to the timeline.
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

    Args:
        settings: Application settings containing the Phoenix tracing
            configuration (enabled flag, service name/version, endpoint).

    Returns:
        The configured TracerProvider, or None if Phoenix tracing is disabled
        in settings.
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
    """Turn on automatic tracing for FastAPI, httpx and Pydantic AI.

    Only call this after setup_tracing() returned a provider (main.py does
    this); with tracing off there is nothing to send the spans to.

    Args:
        app: The FastAPI application instance to instrument.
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
    """Flush pending spans and shut down the tracer provider."""
    global _tracer_provider
    if _tracer_provider:
        _tracer_provider.shutdown()
        _tracer_provider = None


def get_tracer(name: str = "genai-template") -> trace.Tracer:
    """Get an OTel tracer instance.

    Args:
        name: Name to identify the tracer. Default: "genai-template".

    Returns:
        An OpenTelemetry Tracer instance.
    """
    return trace.get_tracer(name)


def traced[F: Callable[..., Any]](name: str) -> Callable[[F], F]:
    """Decorator to wrap a function in a custom OTel span.

    Works on both normal and async functions. The decorated function keeps
    its exact type, so callers and mypy see the same signature as before.

    Args:
        name: Name for the span created around the decorated function.

    Returns:
        A decorator that wraps the target function in an OTel span.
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
    """Context manager for creating a custom span with optional attributes.

    Args:
        name: Name for the created span.
        attributes: Optional key/value attributes to set on the span.

    Returns:
        The created span, yielded for use within the `with` block.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span
