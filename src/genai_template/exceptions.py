"""Application-wide exception hierarchy.

Each exception maps to an HTTP status code in api/exception_handlers.py
(_STATUS_MAP). Raise these from services and helpers instead of returning
error values, and the API turns them into a clear JSON error response.

The message of each error is sent to the client, so keep it short and
general (no keys, URLs or stack details). Attach the real cause with
`raise ... from exc`: it is written to the server log, not sent to the client.

To add your own error: subclass AppError (or a closer match below), give it an
error_code, and add it to _STATUS_MAP. A subclass with no entry of its own uses
its parent's status code.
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
    """The LLM provider failed or gave an answer the app could not use (502)."""

    error_code = "LLM_PROVIDER_ERROR"


class AgentRoutingError(LLMProviderError):
    """The router agent picked an agent that does not exist (502).

    This is the model's mistake, not the caller's, so it counts as a bad
    answer from the AI service.
    """

    error_code = "AGENT_ROUTING_ERROR"


class LLMTimeoutError(AppError):
    """The LLM provider did not respond within the configured timeout (504)."""

    error_code = "LLM_TIMEOUT"


class PromptNotFoundError(AppError):
    """Requested prompt template does not exist in any store."""

    error_code = "PROMPT_NOT_FOUND"


class VectorStoreError(AppError):
    """The vector store is unreachable or returned an error (502)."""

    error_code = "VECTOR_STORE_ERROR"


class ConversationNotFoundError(AppError):
    """The requested conversation does not exist (or belongs to someone else) (404)."""

    error_code = "CONVERSATION_NOT_FOUND"


class ValidationFailedError(AppError):
    """Input validation failed beyond Pydantic's default handling (422)."""

    error_code = "VALIDATION_FAILED"


class RateLimitExceededError(AppError):
    """A rate limit was hit, for example the LLM provider's (429)."""

    error_code = "RATE_LIMIT_EXCEEDED"
