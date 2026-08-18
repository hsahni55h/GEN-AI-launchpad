"""Global exception handlers — maps application errors to structured HTTP responses."""

from __future__ import annotations

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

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

logger = structlog.get_logger(__name__)

# Map exception classes to HTTP status codes
_STATUS_MAP: dict[type[AppError], int] = {
    ValidationFailedError: 422,
    PromptNotFoundError: 404,
    ConversationNotFoundError: 404,
    RateLimitExceededError: 429,
    LLMTimeoutError: 504,
    LLMProviderError: 502,
    VectorStoreError: 502,
}


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        """Handle known application errors with structured response."""
        status_code = _STATUS_MAP.get(type(exc), 500)
        request_id = getattr(request.state, "request_id", "unknown")

        logger.error(
            "Application error",
            error_code=exc.error_code,
            message=str(exc),
            status_code=status_code,
            request_id=request_id,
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
