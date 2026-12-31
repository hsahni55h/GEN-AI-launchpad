"""Turn LLM failures into the app's own errors (exceptions.py).

The LLM libraries raise their own exception types: pydantic-ai's
ModelHTTPError (the provider answered with an HTTP error code), ModelAPIError
(the provider could not be reached), timeouts from httpx or asyncio, and so on.
The API only knows the app's errors, so this module is the one place that
translates them:

    provider said 429 (too many requests)   -> RateLimitExceededError  (429)
    request took too long                    -> LLMTimeoutError         (504)
    any other provider failure               -> LLMProviderError        (502)
    the model's answer could not be used     -> LLMProviderError        (502)

The messages are short and general because they are sent to the client; the
real cause stays attached (`raise ... from exc`) and is written to the log.

It is used by ReliableModel (llm/reliable_model.py) around every model call,
and by the API's error handlers for the few errors pydantic-ai raises outside
the model call (for example when the answer doesn't match the output type).
To support a new kind of failure, add a branch to to_app_error().
"""

from __future__ import annotations

from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)

from genai_template.exceptions import (
    AppError,
    LLMProviderError,
    LLMTimeoutError,
    RateLimitExceededError,
)

RATE_LIMITED_MESSAGE = "The AI service is busy right now. Please try again shortly."
TIMEOUT_MESSAGE = "The AI service took too long to answer."
PROVIDER_ERROR_MESSAGE = "The AI service returned an error."
BAD_ANSWER_MESSAGE = "The AI service gave an answer the app could not use."


def is_timeout(exc: BaseException) -> bool:
    """Return True if this error, or an error that caused it, is a timeout.

    Providers wrap timeouts in their own types (e.g. openai's APITimeoutError
    inside pydantic-ai's ModelAPIError, raised with `from`), so we follow the
    chain of causes and look for anything that is a TimeoutError or has
    "Timeout" in its name.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError) or "Timeout" in type(current).__name__:
            return True
        current = current.__cause__
    return False


def to_app_error(exc: BaseException) -> AppError | None:
    """Translate an LLM failure into the matching app error.

    Args:
        exc: The error raised while talking to the model.

    Returns:
        The app error to raise instead (an AppError is returned unchanged),
        or None if this is not an LLM failure (for example a bug in our own
        code), so the caller can let it through as it is.
    """
    if isinstance(exc, AppError):
        return exc
    if isinstance(exc, ModelHTTPError) and exc.status_code == 429:
        return RateLimitExceededError(RATE_LIMITED_MESSAGE)
    if is_timeout(exc):
        return LLMTimeoutError(TIMEOUT_MESSAGE)
    if isinstance(exc, ModelAPIError):
        return LLMProviderError(PROVIDER_ERROR_MESSAGE)
    if isinstance(exc, (UnexpectedModelBehavior, UsageLimitExceeded)):
        return LLMProviderError(BAD_ANSWER_MESSAGE)
    return None
