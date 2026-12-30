"""Checks who is calling the API.

The rule is simple: no valid key, no access (a "401 Unauthorized" response).

Each caller sends a secret key in the header:

    Authorization: Bearer <key>

The keys live in settings.auth.api_keys as {user_id: key}. When a key matches,
the request runs as that user, so the ownership checks in sessions.py really do
keep one user's conversations away from another.

For local development there is a "dev" mode that skips the key check and treats
everyone as one fixed "dev-user". It has to be switched on on purpose
(auth.mode: "dev"), it logs a loud warning, and the app refuses to start with it
outside a dev or test environment.

Later, this can be swapped for real login tokens (OIDC/JWT) from an identity
provider without changing any route: routes only ever ask for a `User`.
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
    """Make sure the auth setup is safe before the app starts.

    Called once at startup. It stops the app from starting in dev mode in a
    real environment, and warns loudly about setups that are risky or that
    will reject every request.

    Args:
        settings: The full application settings.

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
    """Work out which user sent the request, or reject it.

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
    """Pull the key out of a "Bearer <key>" header. Returns None if it isn't there."""
    if not authorization:
        return None
    scheme, _, key = authorization.partition(" ")
    key = key.strip()
    if scheme.lower() != "bearer" or not key:
        return None
    return key


def _find_user_for_key(supplied_key: str, auth: AuthSettings) -> str | None:
    """Return the user ID whose key matches, or None if no key matches.

    Uses secrets.compare_digest, which takes the same time whether the keys
    differ in the first character or the last. A normal == stops at the first
    difference, which could let an attacker guess a key one character at a time
    by measuring response times. We also check every key instead of stopping
    early, for the same reason.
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
