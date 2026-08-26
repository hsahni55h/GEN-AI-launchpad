"""Middleware — request ID injection, structlog context binding, request timing."""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from genai_template.observability.logging import get_logger

logger = get_logger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Binds request_id and timing info to structlog context for every request."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Process a request — inject context vars and measure timing."""
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        # Set here (before routing/dependencies run) so it's the ONE request ID every
        # route, dependency, and exception handler sees for this request — deps.py's
        # get_request_id() reads this instead of generating its own separate value.
        request.state.request_id = request_id
        start_time = time.perf_counter()

        # Bind context vars for structlog (available in all log calls within this request)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        response = await call_next(request)

        # Compute and log timing
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "Request completed",
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        # Propagate request ID in response headers
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = str(duration_ms)

        return response
