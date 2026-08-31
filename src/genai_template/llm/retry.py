"""Ready-made retry rules for calling unreliable external services (tenacity-based).

Some failures are worth retrying — a brief network blip, a server that's
momentarily overloaded. Others aren't — a bad API key or invalid input will
fail the exact same way no matter how many times you try. The three policies
below only retry the "might work on the next try" kind of failure
(TimeoutError, ConnectionError, OSError), and each waits longer between
attempts as failures continue (exponential backoff), with a small random
wobble added to the wait time (jitter) so many callers retrying at once
don't all hit the service again at exactly the same moment.

These are decorators you apply to a function, e.g.:

    @llm_retry
    async def call_the_llm(...):
        ...

Note: none of these are actually applied anywhere in this codebase yet —
they're a ready-to-use toolkit. Add the decorator to a function that makes
an external call if you want it retried.
"""

from __future__ import annotations

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from genai_template.observability.logging import get_logger

logger = get_logger(__name__)


def _log_retry(retry_state: RetryCallState) -> None:
    """Log each retry attempt, so retries are visible instead of silent."""
    logger.warning(
        "Retrying external call",
        attempt=retry_state.attempt_number,
        exception=str(retry_state.outcome.exception()) if retry_state.outcome else None,
    )


# LLM calls: slow and expensive already, so it's fine to wait longer (up to 30s)
# between the 3 attempts.
llm_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=30, jitter=2),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
    before_sleep=_log_retry,
    reraise=True,  # raise the original exception, not tenacity's wrapper
)

# Retry policy for vector store calls
vectorstore_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=0.5, max=10, jitter=1),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
    before_sleep=_log_retry,
    reraise=True,
)

# Retry policy for database operations (transient connection issues only)
# it doesn't retry on TimeoutError
db_retry = retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential_jitter(initial=0.5, max=5, jitter=1),
    retry=retry_if_exception_type((ConnectionError, OSError)),
    before_sleep=_log_retry,
    reraise=True,
)
