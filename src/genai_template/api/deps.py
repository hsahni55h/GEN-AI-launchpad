"""Small helpers that routes ask for: the current user and the request ID.

FastAPI runs these for each request when a route lists them as a parameter
(this is called a "dependency"). Use the ready-made type aliases in a route:

    async def my_route(user: CurrentUser, request_id: RequestId) -> ...:
        ...

CurrentUser rejects the request with 401 if the API key is missing or wrong.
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
    """Return the request ID that RequestContextMiddleware already set.

    It reads the existing ID instead of making a new one, so the logs and the
    error responses always show the same ID for a request. The fallback below
    only runs without the middleware, for example in a unit test.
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
    """Return the user making this request, or reject it with 401.

    Reads the "Authorization: Bearer <key>" header and checks it against the
    configured API keys (rules in auth.py). The settings come from
    app.state.settings, which create_app() sets once at startup.
    """
    settings = request.app.state.settings
    return authenticate(authorization, settings.auth)


# Use these as parameter types in routes; FastAPI fills them in.
RequestId = Annotated[str, Depends(get_request_id)]
CurrentUser = Annotated[User, Depends(get_current_user)]
