"""When to retry a failed LLM call, and how long to wait between tries.

Some failures are worth retrying: a brief network blip, a request that timed
out, a provider that is overloaded (HTTP 5xx) or asks us to slow down (HTTP 429).
Others are not: a bad API key (401), a missing model (404) or an invalid
request (400) will fail the exact same way however often you try, so they are
never retried.

Between tries we wait longer each time (exponential backoff: about 0.5s, 1s,
2s, ...), plus a small random extra (jitter), so many callers retrying at once
don't all hit the provider again at the same moment.

This is applied to every LLM call by ReliableModel (llm/reliable_model.py),
using LLM__MAX_RETRIES. To retry another kind of call (for example a real
vector store), reuse the same policy:

    async for attempt in retry_policy(max_retries=3):
        with attempt:
            results = await client.search(...)

and, if needed, change is_transient() to recognise that service's errors.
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

# HTTP status codes that mean "try again later": request timeout, too many
# requests, and every server-side (5xx) error.
_RETRY_STATUS_CODES = {408, 429}


def is_transient(exc: BaseException) -> bool:
    """Return True if a failed call might work when tried again.

    Retried: timeouts, connection problems, HTTP 408, 429 and 5xx.
    Not retried: every other HTTP 4xx and anything else (e.g. bugs).
    """
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in _RETRY_STATUS_CODES or exc.status_code >= 500
    if is_timeout(exc):
        return True
    # A ModelAPIError without a status code means the provider couldn't be reached.
    return isinstance(exc, (ModelAPIError, ConnectionError))


def _log_retry(retry_state: RetryCallState) -> None:
    """Log each retry, so retries are visible instead of silent."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Retrying LLM call",
        attempt=retry_state.attempt_number,
        error_type=type(exc).__name__ if exc else None,
        error=str(exc) if exc else None,
    )


def retry_policy(max_retries: int, base_delay: float = 0.5) -> AsyncRetrying:
    """Build a retry loop for one call: up to `max_retries` extra tries.

    Args:
        max_retries: How many times to try again after the first failure
            (LLM__MAX_RETRIES). 0 = try once, never retry.
        base_delay: Seconds to wait before the first retry; doubled each
            time, up to 20 seconds. Tests pass 0 so they don't wait.

    Returns:
        A tenacity AsyncRetrying. If every try fails, the last error is
        raised as it is (not wrapped), so callers can translate it.
    """
    return AsyncRetrying(
        stop=stop_after_attempt(max_retries + 1),
        wait=wait_exponential_jitter(initial=base_delay, max=20, jitter=base_delay),
        retry=retry_if_exception(is_transient),
        before_sleep=_log_retry,
        reraise=True,
    )
