"""Integration tests — exercises the full FastAPI stack with DI overrides."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint(async_client: AsyncClient) -> None:
    """Verify the health endpoint returns 200."""
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_readiness_endpoint(async_client: AsyncClient) -> None:
    """Verify the readiness endpoint returns 200."""
    response = await async_client.get("/api/v1/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
