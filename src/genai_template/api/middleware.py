"""Give every request an ID, add it to all its log lines, and time it.

Middleware is code that runs around every request. This one picks a request
ID (the client's X-Request-ID header if safe, otherwise a new one), attaches
it to every log line written during the request, logs how long the request
took, and returns the ID and time in the X-Request-ID and X-Response-Time-Ms
response headers. main.py adds it to the app.
"""

from __future__ import annotations

import re
import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from genai_template.observability.logging import get_logger

logger = get_logger(__name__)

# A request ID sent by the client is kept only if it is short and uses safe
# characters (letters, digits, ".", "_", "-"). Anything else, such as a value
# with a newline or a 10 KB string, is replaced so it can't fake log lines.
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")


def choose_request_id(client_value: str | None) -> str:
    """Return the client's X-Request-ID if it is safe, otherwise a new random one.

    Keeping the client's ID lets a caller follow its own request through our
    logs. A new UUID is used when the header is missing or not safe.
    """
    if client_value and _SAFE_REQUEST_ID.fullmatch(client_value):
        return client_value
    return str(uuid.uuid4())


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request ID and timing to the logs and headers of every request."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Set the request ID, run the request, then log and return its timing."""
        request_id = choose_request_id(request.headers.get("x-request-id"))
        # Set before any route runs, so routes, dependencies and error handlers
        # all see this same ID (deps.get_request_id() reads it).
        request.state.request_id = request_id
        start_time = time.perf_counter()

        # Every log line written during this request gets these fields. Clear first
        # so nothing leaks over from the previous request.
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        response = await call_next(request)

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "Request completed",
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        # The client can quote this ID when reporting a problem.
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = str(duration_ms)

        return response
