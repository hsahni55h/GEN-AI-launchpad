"""Retry policies for external service calls using tenacity.

Applies exponential backoff with jitter for transient failures (network errors,
rate limits, 5xx responses). Does NOT retry on validation errors or auth failures.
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
    """Log each retry attempt for observability."""
    logger.warning(
        "Retrying external call",
        attempt=retry_state.attempt_number,
        exception=str(retry_state.outcome.exception()) if retry_state.outcome else None,
    )


# Retry policy for LLM calls — retries on transient network/rate-limit errors
llm_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=30, jitter=2),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
    before_sleep=_log_retry,
    reraise=True,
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
db_retry = retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential_jitter(initial=0.5, max=5, jitter=1),
    retry=retry_if_exception_type((ConnectionError, OSError)),
    before_sleep=_log_retry,
    reraise=True,
)
