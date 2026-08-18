"""Health check endpoints — liveness and readiness probes."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe — returns 200 if the process is up."""
    return {"status": "ok"}


@router.get("/ready")
async def readiness() -> dict[str, str]:
    """Readiness probe — checks that critical dependencies are reachable.

    TODO: Add actual checks for:
    - Database connectivity (run a simple SELECT 1)
    - Redis connectivity (PING)
    - Vector store reachability
    """
    # Placeholder — in production, verify each dependency
    return {"status": "ready"}
