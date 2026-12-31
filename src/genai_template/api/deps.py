"""FastAPI request-scoped dependencies.

These use FastAPI's native Depends() for per-request concerns:
- Request ID propagation
- Authentication (see api/auth.py)
- Current session resolution
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, Request

from genai_template.api.auth import User, authenticate
from genai_template.api.middleware import choose_request_id

__all__ = ["CurrentUser", "RequestId", "User", "get_current_user", "get_request_id"]


async def get_request_id(
    request: Request,
    x_request_id: Annotated[str | None, Header()] = None,
) -> str:
    """Return the request ID that RequestContextMiddleware already assigned.

    RequestContextMiddleware runs for every request and sets request.state.request_id
    before any route or dependency runs, so this just reads that value — it does NOT
    generate a new one, to avoid ending up with two different IDs for the same request
    (one logged by the middleware, a different one in error response bodies).
    The x_request_id/generation fallback only matters if this is called without the
    middleware present (e.g. a unit test invoking the dependency directly).
    """
    existing_id = getattr(request.state, "request_id", None)
    if existing_id:
        return str(existing_id)
    request_id = choose_request_id(x_request_id)
    request.state.request_id = request_id
    return request_id


async def get_current_user(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    """Return the user making this request, or reject the request with 401.

    Reads the "Authorization: Bearer <key>" header and checks it against the
    configured API keys (see api/auth.py for the rules). The settings come from
    app.state.settings, which create_app() sets once at startup.
    """
    settings = request.app.state.settings
    return authenticate(authorization, settings.auth)


# Type alias for use in route signatures
RequestId = Annotated[str, Depends(get_request_id)]
CurrentUser = Annotated[User, Depends(get_current_user)]
