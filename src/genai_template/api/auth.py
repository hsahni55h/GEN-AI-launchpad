"""Check the API key on each request and find out who is calling.

What it is:
    Every caller sends a secret key in a header:

        Authorization: Bearer <key>

    The keys live in the AUTH__API_KEYS setting as {user_id: key}. When a key
    matches, the request runs as that user, so the ownership checks in
    v1/sessions.py keep one user's conversations away from another's. No
    valid key means a "401 Unauthorized" response.

When to use it:
    Routes don't call this file directly. They ask for a `CurrentUser`
    (see deps.py), which uses authenticate() below. main.py calls
    check_auth_settings() once at startup.

How to use it:
    AUTH__API_KEYS='{"alice": "a-long-random-key"}'

        curl -H "Authorization: Bearer a-long-random-key" .../api/v1/sessions

    For local work, AUTH__MODE=dev skips the key check and treats everyone
    as "dev-user". It logs a loud warning, and the app refuses to start with
    it unless ENV is "dev" or "test".

How to change it:
    To use real login tokens (for example OIDC/JWT from your identity
    provider), change authenticate() to check the token and return a `User`.
    No route needs to change, because routes only ever ask for a `User`.
"""

from __future__ import annotations

import secrets

from fastapi import HTTPException, status
from pydantic import BaseModel

from genai_template.observability.logging import get_logger
from genai_template.settings import DEV_MODE_ALLOWED_ENVS, AuthSettings, Settings

logger = get_logger(__name__)

DEV_USER_ID = "dev-user"


class User(BaseModel):
    """The person (or program) making the current request."""

    id: str
    email: str = ""
    name: str = ""


def check_auth_settings(settings: Settings) -> None:
    """Stop the app from starting with an unsafe auth setup.

    Called once at startup. Refuses dev mode outside a dev or test
    environment, and logs a warning for setups that are risky or that will
    reject every request (no keys configured).

    Raises:
        RuntimeError: If dev mode is switched on outside a dev or test environment.
    """
    auth = settings.auth
    if auth.mode == "dev":
        if settings.env not in DEV_MODE_ALLOWED_ENVS:
            raise RuntimeError(
                f"auth.mode is 'dev' but ENV is '{settings.env}'. Dev mode turns off "
                "authentication, so it is only allowed when ENV is 'dev' or 'test'. "
                "Set auth.mode to 'api_key' and configure AUTH__API_KEYS."
            )
        logger.warning(
            "AUTHENTICATION IS OFF (auth.mode=dev). Every request runs as 'dev-user'. "
            "Never use this mode on a server other people can reach."
        )
    elif not auth.api_keys:
        logger.warning(
            "No API keys are configured (auth.api_keys is empty), so every request "
            "will be rejected with 401. Set AUTH__API_KEYS to allow callers in."
        )


def authenticate(authorization: str | None, auth: AuthSettings) -> User:
    """Return the user who sent the request, or reject it with 401.

    Example:
        user = authenticate("Bearer a-long-random-key", settings.auth)
        user.id  # -> "alice"

    Args:
        authorization: The raw "Authorization" header, or None if it was missing.
        auth: The auth settings (mode and the configured keys).

    Returns:
        The user the key belongs to (or the fixed dev user in dev mode).

    Raises:
        HTTPException: 401 if the key is missing, malformed or unknown.
    """
    if auth.mode == "dev":
        return User(id=DEV_USER_ID, email="dev@example.com", name="Developer")

    supplied_key = _read_bearer_key(authorization)
    if supplied_key is None:
        raise _unauthorized()

    user_id = _find_user_for_key(supplied_key, auth)
    if user_id is None:
        raise _unauthorized()
    return User(id=user_id)


def _read_bearer_key(authorization: str | None) -> str | None:
    """Return the key from a "Bearer <key>" header, or None if there isn't one."""
    if not authorization:
        return None
    scheme, _, key = authorization.partition(" ")
    key = key.strip()
    if scheme.lower() != "bearer" or not key:
        return None
    return key


def _find_user_for_key(supplied_key: str, auth: AuthSettings) -> str | None:
    """Return the user ID whose key matches, or None if no key matches.

    secrets.compare_digest takes the same time wherever two keys differ. A
    normal == stops at the first difference, so an attacker could guess a key
    one character at a time by timing responses. Every key is checked, without
    stopping early, for the same reason.
    """
    matched_user: str | None = None
    for user_id, key in auth.api_keys.items():
        if secrets.compare_digest(supplied_key.encode(), key.get_secret_value().encode()):
            matched_user = user_id
    return matched_user


def _unauthorized() -> HTTPException:
    """Build the standard 401 response. It never says which part was wrong."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key",
        headers={"WWW-Authenticate": "Bearer"},
    )
