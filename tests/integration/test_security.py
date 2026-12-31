"""Security tests for the REST API.

Covers authentication, the ingest endpoints, request IDs and CORS.

Each test builds the app with its own Settings, so it doesn't depend on which
environment variables happen to be present.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from tests.conftest import FakeVectorStore

from genai_template.api.auth import check_auth_settings
from genai_template.main import create_app
from genai_template.settings import Settings

ALICE_KEY = "alice-test-key-0123456789"
BOB_KEY = "bob-test-key-9876543210"
SOURCES_URL = "/api/v1/ingest/sources"


def make_settings(**overrides: Any) -> Settings:
    """Build test settings: API-key auth with two users, tracing off."""
    values: dict[str, Any] = {
        "ENV": "test",
        "phoenix": {"enabled": False},
        "llm": {"model": "test"},
        "auth": {"mode": "api_key", "api_keys": {"alice": ALICE_KEY, "bob": BOB_KEY}},
    }
    values.update(overrides)
    return Settings(**values)


@asynccontextmanager
async def client_for(settings: Settings) -> AsyncIterator[AsyncClient]:
    """Start the app with the given settings and an in-memory vector store."""
    app = create_app(settings)
    app.state.container.vector_store.override(FakeVectorStore())
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def bearer(key: str) -> dict[str, str]:
    """Build the Authorization header for an API key."""
    return {"Authorization": f"Bearer {key}"}


# ─── Authentication (#4) ─────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        bearer("wrong-key"),
        {"Authorization": ALICE_KEY},  # key without the "Bearer " part
        {"Authorization": f"Basic {ALICE_KEY}"},
        {"Authorization": "Bearer "},
    ],
    ids=["no-header", "unknown-key", "no-scheme", "wrong-scheme", "empty-key"],
)
async def test_requests_without_a_valid_key_get_401(headers: dict[str, str]) -> None:
    async with client_for(make_settings()) as client:
        response = await client.get(SOURCES_URL, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_request_with_a_valid_key_is_allowed() -> None:
    async with client_for(make_settings()) as client:
        response = await client.get(SOURCES_URL, headers=bearer(ALICE_KEY))
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_no_keys_configured_rejects_everyone() -> None:
    settings = make_settings(auth={"mode": "api_key", "api_keys": {}})
    async with client_for(settings) as client:
        response = await client.get(SOURCES_URL, headers=bearer("anything"))
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_default_auth_mode_is_api_key() -> None:
    """With no auth settings at all, the app must fail closed."""
    assert Settings(auth={}).auth.mode == "api_key"
    settings = make_settings(auth={})
    async with client_for(settings) as client:
        response = await client.get(SOURCES_URL)
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_dev_mode_allows_requests_without_a_key() -> None:
    settings = make_settings(auth={"mode": "dev"})
    async with client_for(settings) as client:
        response = await client.get(SOURCES_URL)
    assert response.status_code == 200


def test_dev_mode_refuses_to_start_outside_dev_and_test() -> None:
    settings = make_settings(ENV="prod", auth={"mode": "dev"})
    with pytest.raises(RuntimeError, match="Dev mode turns off authentication"):
        check_auth_settings(settings)
    with pytest.raises(RuntimeError):
        create_app(settings)


@pytest.mark.parametrize("env", ["dev", "test"])
def test_dev_mode_starts_in_dev_and_test(env: str) -> None:
    check_auth_settings(make_settings(ENV=env, auth={"mode": "dev"}))


# ─── Removed server-path ingestion (#3) ──────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_path",
    ["SECRET_FILE", "../../../../etc/passwd", "/etc/hosts"],
)
async def test_ingest_file_endpoint_is_gone(tmp_path: Path, file_path: str) -> None:
    secret = tmp_path / "secret.md"
    secret.write_text("TOP-SECRET-CONTENT")
    if file_path == "SECRET_FILE":
        file_path = str(secret)

    async with client_for(make_settings()) as client:
        response = await client.post(
            "/api/v1/ingest/file", json={"file_path": file_path}, headers=bearer(ALICE_KEY)
        )

    assert response.status_code in (404, 405)
    assert "TOP-SECRET-CONTENT" not in response.text


def test_no_route_reads_server_files() -> None:
    app = create_app(make_settings())
    paths = {getattr(route, "path", "") for route in app.routes}
    assert "/api/v1/ingest/file" not in paths


# ─── Ingest 404 and size limits (#52) ────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_unknown_source_does_not_list_other_sources() -> None:
    async with client_for(make_settings()) as client:
        created = await client.post(
            "/api/v1/ingest",
            json={"text": "Alice's private notes about the roadmap.", "source": "alice-notes.txt"},
            headers=bearer(ALICE_KEY),
        )
        assert created.status_code == 201

        response = await client.delete("/api/v1/ingest/nope.txt", headers=bearer(BOB_KEY))

    assert response.status_code == 404
    assert response.json()["detail"] == "Source not found"
    assert "alice-notes.txt" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"text": "hello", "source": "s" * 501},
        {"text": "hello", "source": "ok.txt", "metadata": {f"k{i}": i for i in range(51)}},
        {"text": "x" * 2_000_001, "source": "big.txt"},
    ],
    ids=["source-too-long", "too-many-metadata-keys", "text-too-long"],
)
async def test_oversized_ingest_input_is_rejected(body: dict[str, Any]) -> None:
    async with client_for(make_settings()) as client:
        response = await client.post("/api/v1/ingest", json=body, headers=bearer(ALICE_KEY))
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_delete_with_oversized_source_is_rejected() -> None:
    async with client_for(make_settings()) as client:
        response = await client.delete("/api/v1/ingest/" + "s" * 501, headers=bearer(ALICE_KEY))
    assert response.status_code == 422


# ─── Request IDs (bug 53) ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_safe_request_id_from_the_client_is_kept() -> None:
    async with client_for(make_settings()) as client:
        response = await client.get("/api/v1/health", headers={"X-Request-ID": "abc-123_x.y"})
    assert response.headers["x-request-id"] == "abc-123_x.y"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_id",
    ["x injected=1", "a" * 129, "<script>", "id;drop", ""],
)
async def test_unsafe_request_id_is_replaced(bad_id: str) -> None:
    async with client_for(make_settings()) as client:
        response = await client.get("/api/v1/health", headers={"X-Request-ID": bad_id})
    returned = response.headers["x-request-id"]
    assert returned != bad_id
    assert uuid.UUID(returned)  # a fresh random id


# ─── CORS (bug 27) ───────────────────────────────────────────────────────────


def test_wildcard_origin_with_credentials_is_refused() -> None:
    with pytest.raises(ValueError, match="CORS_ALLOW_CREDENTIALS"):
        make_settings(api={"cors_origins": ["*"], "cors_allow_credentials": True})


def test_wildcard_origin_without_credentials_is_allowed() -> None:
    settings = make_settings(api={"cors_origins": ["*"]})
    assert settings.api.cors_allow_credentials is False


@pytest.mark.asyncio
async def test_cors_allows_only_the_listed_origin_methods_and_headers() -> None:
    settings = make_settings(api={"cors_origins": ["https://app.example.com"]})
    preflight = {"Access-Control-Request-Method": "POST"}
    async with client_for(settings) as client:
        allowed = await client.options(
            "/api/v1/chat",
            headers={**preflight, "Origin": "https://app.example.com"},
        )
        other_site = await client.options(
            "/api/v1/chat",
            headers={**preflight, "Origin": "https://evil.example.com"},
        )
        put = await client.options(
            "/api/v1/chat",
            headers={"Origin": "https://app.example.com", "Access-Control-Request-Method": "PUT"},
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "access-control-allow-credentials" not in allowed.headers
    assert set(allowed.headers["access-control-allow-methods"].split(", ")) == {
        "GET",
        "POST",
        "DELETE",
    }
    assert other_site.status_code == 400
    assert put.status_code == 400
