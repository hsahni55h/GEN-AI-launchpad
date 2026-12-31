"""Health checks that tell Docker, Kubernetes or a load balancer if the app is OK.

/health (liveness): "is the process up?". Cheap and touches nothing else. Use
    it for Docker HEALTHCHECK and Kubernetes livenessProbe; a failure there
    means "restart the app".

/ready (readiness): "can the app serve requests right now?". Checks the
    database, Redis and the vector store at the same time, each with a short
    timeout. Answers 200 when all are fine, or 503 naming what failed:

        {"status": "not_ready",
         "checks": {"database": "ok", "redis": "failed", "vector_store": "ok"}}

    Use it for Kubernetes readinessProbe or a load balancer, so traffic only
    goes to app instances that can reach their dependencies.

To check another dependency, write a small `async def _check_x(container)`
that raises if it is down, and add it to _CHECKS.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from genai_template.containers import ApplicationContainer

logger = get_logger(__name__)

router = APIRouter(tags=["health"])

# Seconds each dependency gets to answer before it counts as down.
CHECK_TIMEOUT_SECONDS = 2.0


@router.get("/health")
async def health() -> dict[str, str]:
    """Return 200 if the app process is running. Checks nothing else."""
    return {"status": "ok"}


async def _check_database(container: ApplicationContainer) -> None:
    """Run `SELECT 1` on the database."""
    async with container.db_engine().connect() as conn:
        await conn.execute(text("SELECT 1"))


async def _check_redis(container: ApplicationContainer) -> None:
    """Send PING to Redis."""
    client: Any = container.redis_client()
    await client.ping()


async def _check_vector_store(container: ApplicationContainer) -> None:
    """Ask the vector store to ping (see VectorStore.ping)."""
    await container.vector_store().ping()


_CHECKS: dict[str, Callable[[ApplicationContainer], Awaitable[None]]] = {
    "database": _check_database,
    "redis": _check_redis,
    "vector_store": _check_vector_store,
}


async def _run_check(name: str, container: ApplicationContainer) -> str:
    """Run one check with a timeout; return "ok" or "failed" (and log why)."""
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
            await _CHECKS[name](container)
    except Exception as exc:
        logger.warning("Readiness check failed", dependency=name, error=repr(exc))
        return "failed"
    return "ok"


@router.get("/ready", response_model=None)
async def readiness(request: Request) -> dict[str, Any] | JSONResponse:
    """Return 200 if the database, Redis and vector store all answer, else 503."""
    container: ApplicationContainer = request.app.state.container
    names = list(_CHECKS)
    results = await asyncio.gather(*(_run_check(name, container) for name in names))
    checks = dict(zip(names, results, strict=True))

    if all(result == "ok" for result in checks.values()):
        return {"status": "ready", "checks": checks}
    return JSONResponse(status_code=503, content={"status": "not_ready", "checks": checks})
