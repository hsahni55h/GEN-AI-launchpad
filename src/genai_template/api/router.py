"""Join all v1 endpoint files into one router, `api_router`.

main.py mounts `api_router` under the API__API_PREFIX setting (default
/api/v1), so every endpoint, health checks included, lives under it.
To add a new group of endpoints, create a file in v1/ with its own
`router = APIRouter(...)` and add one `include_router` line below.
"""

from __future__ import annotations

from fastapi import APIRouter

from genai_template.api.v1.chat import router as chat_router
from genai_template.api.v1.health import router as health_router
from genai_template.api.v1.ingest import router as ingest_router
from genai_template.api.v1.sessions import router as sessions_router

api_router = APIRouter()

api_router.include_router(health_router)

api_router.include_router(chat_router)
api_router.include_router(sessions_router)
api_router.include_router(ingest_router)
