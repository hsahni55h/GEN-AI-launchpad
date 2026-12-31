"""Decide when a failed LLM call is retried, and how long to wait in between.

Temporary failures are retried: timeouts, network errors, HTTP 408, 429 (too
many requests) and 5xx (server errors). Others, like a bad API key (401),
would fail the same way again, so they fail at once. The wait grows each
time (about 0.5s, 1s, 2s...) plus a small random extra, so many callers
don't retry at the same moment. ReliableModel uses this for every LLM call;
you can reuse retry_policy() for other calls too (see its example).
"""

from __future__ import annotations

from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from genai_template.llm.errors import is_timeout
from genai_template.observability.logging import get_logger

logger = get_logger(__name__)

# "Try again later" codes besides 5xx: 408 request timeout, 429 too many requests.
_RETRY_STATUS_CODES = {408, 429}


def is_transient(exc: BaseException) -> bool:
    """Return True if a failed call might work when tried again.

    True for timeouts, connection problems and HTTP 408, 429 and 5xx. False
    for every other HTTP 4xx and anything else (for example a bug).
    """
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in _RETRY_STATUS_CODES or exc.status_code >= 500
    if is_timeout(exc):
        return True
    # A ModelAPIError without a status code means the provider couldn't be reached.
    return isinstance(exc, (ModelAPIError, ConnectionError))


def _log_retry(retry_state: RetryCallState) -> None:
    """Log a warning before each retry, so retries are never silent."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Retrying LLM call",
        attempt=retry_state.attempt_number,
        error_type=type(exc).__name__ if exc else None,
        error=str(exc) if exc else None,
    )


def retry_policy(max_retries: int, base_delay: float = 0.5) -> AsyncRetrying:
    """Build a retry loop that runs one call up to `max_retries` extra times.

    Args:
        max_retries: How many times to try again after the first failure
            (LLM__MAX_RETRIES). 0 means try once and never retry.
        base_delay: Seconds to wait before the first retry. It doubles each
            time, up to 20 seconds. Tests pass 0 so they don't wait.

    Returns:
        A tenacity AsyncRetrying loop. If every try fails, the last error is
        raised unchanged, so the caller can translate it.

    Example:
        async for attempt in retry_policy(max_retries=3):
            with attempt:
                results = await client.search(query)
    """
    return AsyncRetrying(
        stop=stop_after_attempt(max_retries + 1),
        wait=wait_exponential_jitter(initial=base_delay, max=20, jitter=base_delay),
        retry=retry_if_exception(is_transient),
        before_sleep=_log_retry,
        reraise=True,
    )
