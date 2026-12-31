"""Turn LLM failures into the app's own errors, so the API answers clearly.

Provider libraries raise many kinds of errors. to_app_error() maps them to:
provider said "too many requests" -> RateLimitExceededError (HTTP 429),
too slow -> LLMTimeoutError (504), anything else from the provider or an
unusable answer -> LLMProviderError (502). Messages are short because the
client sees them; the real cause stays attached and goes to the log.
Used by reliable_model.py and the API error handlers. Add a branch to
to_app_error() to support a new kind of failure.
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
    """Return True if this error, or any error that caused it, is a timeout.

    Providers often wrap a timeout inside their own error type, so this
    follows the chain of causes and looks for a TimeoutError or any error
    whose class name contains "Timeout".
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
    """Return the app error that matches an LLM failure.

    Returns:
        The app error to raise instead (an AppError is returned unchanged),
        or None if this is not an LLM failure (for example a bug in our own
        code), so the caller can re-raise the original error.

    Example:
        try:
            result = await agent.run(question)
        except Exception as exc:
            app_error = to_app_error(exc)
            if app_error is None:
                raise
            raise app_error from exc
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
