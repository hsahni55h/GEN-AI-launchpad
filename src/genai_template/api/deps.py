"""FastAPI request-scoped dependencies.

These use FastAPI's native Depends() for per-request concerns:
- Request ID propagation
- Authentication (stub — wire to your IdP)
- Current session resolution
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Header, Request
from pydantic import BaseModel


class User(BaseModel):
    """Authenticated user — populated from auth token."""

    id: str
    email: str = ""
    name: str = ""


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
        return existing_id
    request_id = x_request_id or str(uuid.uuid4())
    request.state.request_id = request_id
    return request_id


async def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    """Authenticate the request and return the current user.

    TODO: Replace this stub with actual token validation against your IdP.
    For Entra ID (Azure AD):
    1. Decode the JWT from the Authorization header
    2. Validate signature against JWKS endpoint
    3. Check audience, issuer, expiry
    4. Extract user claims (sub, email, name)

    For now, returns a default user for development.
    """
    if authorization and authorization.startswith("Bearer "):
        # TODO: Validate JWT token here
        # token = authorization.removeprefix("Bearer ")
        # claims = await validate_token(token)
        # return User(id=claims["sub"], email=claims.get("email", ""), name=claims.get("name", ""))
        pass

    # Development fallback — remove in production
    return User(id="dev-user", email="dev@example.com", name="Developer")


# Type alias for use in route signatures
RequestId = Annotated[str, Depends(get_request_id)]
CurrentUser = Annotated[User, Depends(get_current_user)]
