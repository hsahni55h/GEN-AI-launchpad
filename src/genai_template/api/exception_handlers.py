"""Global exception handlers — turn errors into structured JSON responses.

Every error response has the same shape:

    {"error_code": "LLM_TIMEOUT", "message": "...", "request_id": "...", "details": null}

- App errors (exceptions.py) get the status code from _STATUS_MAP, e.g.
  LLMTimeoutError -> 504. The message is the error's own short text.
- LLM errors raised by pydantic-ai outside a model call (for example an answer
  that doesn't fit the output type) are translated by llm/errors.py first.
- Anything else is a bug: generic 500, full traceback in the log.

Logging: 5xx errors are logged as errors with the real cause; expected client
errors (404, 422) only as info and 429 as a warning, so they don't look like
outages in your logs.

To give a new error its own status, add it to _STATUS_MAP.
"""

from __future__ import annotations

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic_ai.exceptions import AgentRunError

from genai_template.exceptions import (
    AppError,
    ConversationNotFoundError,
    LLMProviderError,
    LLMTimeoutError,
    PromptNotFoundError,
    RateLimitExceededError,
    ValidationFailedError,
    VectorStoreError,
)
from genai_template.llm.errors import PROVIDER_ERROR_MESSAGE, to_app_error

logger = structlog.get_logger(__name__)

# Map exception classes to HTTP status codes. Subclasses inherit their
# parent's code (AgentRoutingError -> LLMProviderError -> 502).
_STATUS_MAP: dict[type[AppError], int] = {
    ValidationFailedError: 422,
    PromptNotFoundError: 404,
    ConversationNotFoundError: 404,
    RateLimitExceededError: 429,
    LLMTimeoutError: 504,
    LLMProviderError: 502,
    VectorStoreError: 502,
}


def status_code_for(exc: AppError) -> int:
    """Return the HTTP status for an app error (its class or nearest parent), else 500."""
    for cls in type(exc).__mro__:
        if cls in _STATUS_MAP:
            return _STATUS_MAP[cls]
    return 500


def app_error_response(request: Request, exc: AppError) -> JSONResponse:
    """Log an app error at the right level and build its JSON response."""
    status_code = status_code_for(exc)
    request_id = getattr(request.state, "request_id", "unknown")
    cause = exc.__cause__
    log = (
        logger.error
        if status_code >= 500
        else logger.warning
        if status_code == 429
        else logger.info
    )
    log(
        "Application error",
        error_code=exc.error_code,
        message=str(exc),
        status_code=status_code,
        request_id=request_id,
        # The real reason (e.g. the provider's own error), for the log only.
        cause=f"{type(cause).__name__}: {cause}" if cause else None,
    )

    return JSONResponse(
        status_code=status_code,
        content={
            "error_code": exc.error_code,
            "message": str(exc),
            "request_id": request_id,
            "details": exc.details,
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        """Handle known application errors with a structured response."""
        return app_error_response(request, exc)

    @app.exception_handler(AgentRunError)
    async def handle_agent_run_error(request: Request, exc: AgentRunError) -> JSONResponse:
        """Handle pydantic-ai errors raised outside a model call (e.g. an unusable answer)."""
        app_error = to_app_error(exc) or LLMProviderError(PROVIDER_ERROR_MESSAGE)
        app_error.__cause__ = exc
        return app_error_response(request, app_error)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """Handle unexpected errors — log full traceback, return generic 500."""
        request_id = getattr(request.state, "request_id", "unknown")
        logger.exception(
            "Unhandled exception",
            request_id=request_id,
            exc_type=type(exc).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred.",
                "request_id": request_id,
                "details": None,
            },
        )
