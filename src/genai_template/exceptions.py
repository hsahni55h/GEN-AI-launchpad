"""Application-wide exception hierarchy.

Each exception maps to an HTTP status code via the global exception handler.
Extend this hierarchy for domain-specific errors in your application.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base application error — all custom exceptions inherit from this."""

    error_code: str = "APP_ERROR"
    details: Any = None

    def __init__(self, message: str = "", details: Any = None) -> None:
        self.details = details
        super().__init__(message)


class LLMProviderError(AppError):
    """The LLM provider returned an unexpected error (non-transient)."""

    error_code = "LLM_PROVIDER_ERROR"


class LLMTimeoutError(AppError):
    """The LLM provider did not respond within the configured timeout."""

    error_code = "LLM_TIMEOUT"


class PromptNotFoundError(AppError):
    """Requested prompt template does not exist in any store."""

    error_code = "PROMPT_NOT_FOUND"


class VectorStoreError(AppError):
    """The vector store is unreachable or returned an error."""

    error_code = "VECTOR_STORE_ERROR"


class ConversationNotFoundError(AppError):
    """The requested conversation does not exist."""

    error_code = "CONVERSATION_NOT_FOUND"


class ValidationFailedError(AppError):
    """Input validation failed beyond Pydantic's default handling."""

    error_code = "VALIDATION_FAILED"


class RateLimitExceededError(AppError):
    """The user or system has exceeded the allowed request rate."""

    error_code = "RATE_LIMIT_EXCEEDED"
