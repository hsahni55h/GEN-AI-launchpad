"""Router aggregation — includes all API v1 route modules."""

from __future__ import annotations

from fastapi import APIRouter

from genai_template.api.v1.chat import router as chat_router
from genai_template.api.v1.health import router as health_router
from genai_template.api.v1.ingest import router as ingest_router
from genai_template.api.v1.sessions import router as sessions_router

api_router = APIRouter()

# Health checks are at the root (no prefix) for load balancer probes
api_router.include_router(health_router)

# Application routes under /api/v1
api_router.include_router(chat_router)
api_router.include_router(sessions_router)
api_router.include_router(ingest_router)
