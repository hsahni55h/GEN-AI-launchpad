"""The app's own error types, each tied to an HTTP status code.

Raise one of these from a service or helper when something goes wrong. The
API turns it into a clean JSON error with the right status code; the mapping
lives in _STATUS_MAP in api/exception_handlers.py (AppError itself, and any
error not in the map, gives 500).

The error message is sent to the caller, so keep it short and general: no
keys, URLs or stack details. Attach the real cause with `raise ... from exc`;
it is written to the server log, not sent to the caller.

    raise VectorStoreError("The document store is not available right now.") from exc

To add your own error, subclass AppError (or the closest error below), give
it an error_code, and add it to _STATUS_MAP. A subclass that is not in the
map uses its parent's status code.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for every app error (500 unless a subclass maps elsewhere).

    Attributes:
        error_code: Short machine-readable code sent to the caller.
        details: Optional extra data about the error.
    """

    error_code: str = "APP_ERROR"
    details: Any = None

    def __init__(self, message: str = "", details: Any = None) -> None:
        """Keep the message for the caller and any extra details."""
        self.details = details
        super().__init__(message)


class LLMProviderError(AppError):
    """The LLM provider failed or gave an answer the app could not use (502)."""

    error_code = "LLM_PROVIDER_ERROR"


class AgentRoutingError(LLMProviderError):
    """The router agent picked an agent that does not exist (502).

    It is a subclass of LLMProviderError because this is the model's mistake,
    not the caller's.
    """

    error_code = "AGENT_ROUTING_ERROR"


class LLMTimeoutError(AppError):
    """The LLM provider did not respond within the configured timeout (504)."""

    error_code = "LLM_TIMEOUT"


class PromptNotFoundError(AppError):
    """The requested prompt is not in the prompt files or the database (404)."""

    error_code = "PROMPT_NOT_FOUND"


class VectorStoreError(AppError):
    """The vector store is unreachable or returned an error (502)."""

    error_code = "VECTOR_STORE_ERROR"


class ConversationNotFoundError(AppError):
    """The conversation does not exist or belongs to another user (404)."""

    error_code = "CONVERSATION_NOT_FOUND"


class ValidationFailedError(AppError):
    """The input is invalid in a way the automatic request checks did not catch (422)."""

    error_code = "VALIDATION_FAILED"


class RateLimitExceededError(AppError):
    """A rate limit was hit, for example the LLM provider's (429)."""

    error_code = "RATE_LIMIT_EXCEEDED"
