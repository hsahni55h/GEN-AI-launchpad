"""Structured logging configuration using structlog.

- JSON renderer in production (machine-parseable, ships to log aggregator).
- Pretty console renderer in development (human-readable).
- Injects trace_id/span_id from the current OpenTelemetry context for correlation.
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
    """Inject trace_id and span_id from the active OpenTelemetry span."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx and ctx.trace_id:
            event_dict["trace_id"] = format(ctx.trace_id, "032x")
            event_dict["span_id"] = format(ctx.span_id, "016x")
    except Exception:
        pass  # OTel not initialized yet or not available — skip silently
    return event_dict


def setup_logging(settings: Settings, stream: TextIO | None = None) -> None:
    """Configure structlog and stdlib logging based on environment.

    Args:
        settings: Application settings, used to determine the current
            environment (dev vs. other) and select the log renderer accordingly.
        stream: Where log lines are written. Default: standard output.
            The MCP server passes sys.stderr, because in stdio mode standard
            output carries the MCP messages and must not contain anything else.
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

    # The last steps that turn a log event into text.
    # - dev: ConsoleRenderer prints exceptions itself (nicely, if `rich` is
    #   installed). It must get the raw exception, so format_exc_info is NOT
    #   used here; using it makes structlog warn "Remove format_exc_info".
    # - everything else: format_exc_info turns the exception into a plain
    #   "exception" text field, then JSONRenderer writes one JSON line.
    render_steps: list[structlog.types.Processor]
    if is_dev:
        render_steps = [structlog.dev.ConsoleRenderer()]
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

    # Configure stdlib logging to go through structlog's formatter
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

    # Quiet noisy libraries
    for lib in ("uvicorn.access", "httpcore", "httpx", "asyncpg", "aiosqlite"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a bound structlog logger.

    Args:
        name: Optional logger name. Default: None.

    Returns:
        A bound structlog logger instance.
    """
    # structlog types get_logger() as returning Any; the annotation says what it is.
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
