"""Structured logging: every log line is an event with named fields.

What it is:
    Sets up structlog (a library for structured logs) so each log line has
    the time, level, logger name, your own fields and, when tracing is on,
    the trace_id and span_id of the current request. That lets you jump from
    a log line to its trace in Phoenix (see tracing.py).

When to use it:
    Everywhere you want to log. Use get_logger() instead of print() or the
    standard logging module, and pass details as named fields.

How to use it:
    main.py calls setup_logging() once at startup. In any module:

        from genai_template.observability.logging import get_logger

        logger = get_logger(__name__)
        logger.info("Document ingested", source="policy.pdf", chunks=12)

    With ENV=dev the output is coloured and easy to read; otherwise each
    line is one JSON object, ready for a log collector.

How to change it:
    Add a step (a function that edits the event) to shared_processors in
    setup_logging(), as _add_otel_context() does. Change the list of noisy
    libraries at the end of setup_logging() to see more or less of them.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, TextIO

import structlog
from structlog.types import EventDict, WrappedLogger

if TYPE_CHECKING:
    from genai_template.settings import Settings


def _add_otel_context(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Add the trace_id and span_id of the current trace to the log event."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx and ctx.trace_id:
            event_dict["trace_id"] = format(ctx.trace_id, "032x")
            event_dict["span_id"] = format(ctx.span_id, "016x")
    except Exception:
        pass  # Tracing is not set up or not installed; logging must still work.
    return event_dict


def _dev_exception_formatter() -> structlog.typing.ExceptionRenderer:
    """Pick how dev logs draw a traceback.

    When `rich` (a library for pretty terminal output) is installed,
    structlog draws coloured tracebacks with every local variable. We keep
    the colours but leave the variables out: they can hold secrets such as
    API keys, and drawing large objects can take a very long time. Without
    rich, structlog's plain traceback is used.
    """
    default = structlog.dev.default_exception_formatter
    if isinstance(default, structlog.dev.RichTracebackFormatter):
        return structlog.dev.RichTracebackFormatter(show_locals=False)
    return default


def setup_logging(settings: Settings, stream: TextIO | None = None) -> None:
    """Set up logging for the whole app. Call once at startup.

    Logs from other libraries (standard logging) go through the same output,
    so everything looks alike. ENV=dev shows DEBUG and up as coloured text;
    other environments show INFO and up as one JSON object per line.

    Args:
        settings: App settings; only `env` is used.
        stream: Where log lines are written. Default: standard output.
            The MCP server passes sys.stderr, because in stdio mode standard
            output carries the MCP messages and must not contain anything else.

    Example:
        setup_logging(get_settings())
    """
    is_dev = settings.env == "dev"

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_otel_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    # The last steps turn the event into text. In dev, ConsoleRenderer prints
    # exceptions itself and needs the raw exception, so format_exc_info is left
    # out (with it, structlog warns "Remove format_exc_info"). Elsewhere,
    # format_exc_info turns the exception into a text field for the JSON line.
    render_steps: list[structlog.types.Processor]
    if is_dev:
        render_steps = [
            structlog.dev.ConsoleRenderer(exception_formatter=_dev_exception_formatter())
        ]
    else:
        render_steps = [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Send standard-library logs through the same steps, so all lines look alike.
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            *render_steps,
        ],
    )
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.DEBUG if is_dev else logging.INFO)

    # These libraries log every request or query; show only their warnings.
    for lib in ("uvicorn.access", "httpcore", "httpx", "asyncpg", "aiosqlite"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a logger. Pass `__name__` so each line shows which module wrote it.

    Example:
        logger = get_logger(__name__)
        logger.warning("Slow answer", seconds=12.5)
    """
    # structlog types get_logger() as returning Any; this annotation gives the real type.
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
