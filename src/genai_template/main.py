"""FastAPI application factory and entrypoint.

Creates and configures the application:
1. Loads settings
2. Sets up observability (logging + tracing) BEFORE creating clients
   and checks the auth setup is safe (refuses to start if it isn't)
3. Instantiates the DI container and builds the LLM model, so a missing
   API key stops the app at startup
4. Registers middleware, exception handlers, and routers
5. Uses async lifespan for resource init/teardown

There is no module-level `app` object: importing this file does nothing.
Servers call create_app() themselves:

    uvicorn --factory genai_template.main:create_app
    gunicorn "genai_template.main:create_app()" -k uvicorn.workers.UvicornWorker
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dependency_injector import providers
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from genai_template.api.auth import check_auth_settings
from genai_template.api.exception_handlers import register_exception_handlers
from genai_template.api.middleware import RequestContextMiddleware
from genai_template.api.router import api_router
from genai_template.containers import ApplicationContainer
from genai_template.observability.logging import setup_logging
from genai_template.observability.tracing import instrument_app, setup_tracing, shutdown_tracing
from genai_template.settings import Settings, get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application lifecycle — init resources on startup, teardown on shutdown.

    Runs exactly twice per process (once before `yield`, once after) — never per-request.
    """
    # Resources are initialized lazily via the DI container.
    # Add explicit startup tasks here if needed (e.g., run migrations, warm caches).
    yield
    # Shutdown: flush traces and close connections
    shutdown_tracing()
    container: ApplicationContainer = app.state.container
    # Stop the prompt file watcher thread (only running with hot reload on)
    container.yaml_prompt_store().close()
    # Dispose database engine
    engine = container.db_engine()
    from genai_template.persistence.database import dispose_engine

    await dispose_engine(engine)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory — builds the fully-configured FastAPI app.

    Args:
        settings: Settings to use. Leave it out to use the app's shared
            settings from get_settings() (environment variables and .env);
            tests pass their own to try different setups.

    Raises:
        RuntimeError: If the auth setup is unsafe (dev mode outside dev/test).
        ModelConfigError: If LLM__MODEL can't be set up, e.g. its API key is
            missing (see llm/factory.py).
    """
    settings = settings or get_settings()

    # ─── Observability (configure before anything else uses logging) ─────────
    setup_logging(settings)

    # ─── Auth safety check (stop here rather than start an unprotected app) ──
    check_auth_settings(settings)

    # Does nothing unless PHOENIX__ENABLED is true.
    tracing_on = setup_tracing(settings) is not None

    # ─── FastAPI app ─────────────────────────────────────────────────────────
    app = FastAPI(
        title="GenAI Template",
        description="Production-grade GenAI application template",
        version="0.1.0",
        lifespan=lifespan,
        # Swagger/ReDoc are fully disabled (not just hidden) outside debug mode, so the
        # API schema and route list are never exposed in production.
        docs_url="/docs" if settings.api.debug else None,
        redoc_url="/redoc" if settings.api.debug else None,
    )

    # ─── DI Container ────────────────────────────────────────────────────────
    container = ApplicationContainer()
    # Hand the container this exact Settings object, so everything in the app
    # (routes, services, the database, the LLM) reads one and the same settings.
    container.settings.override(providers.Object(settings))
    # app.state is FastAPI's standard place for app-wide objects; route handlers reach
    # the container from here via Depends() in api/deps.py.
    app.state.container = container
    # Read by request dependencies such as get_current_user() in api/deps.py.
    app.state.settings = settings

    # ─── LLM check (fail fast) ───────────────────────────────────────────────
    # Build the model now rather than on the first chat, so a missing API key
    # or endpoint stops the app at startup with a message naming the setting
    # to fix (ModelConfigError), instead of every chat failing later.
    container.llm_model()

    # ─── Middleware ──────────────────────────────────────────────────────────
    # Browsers may call the API only from API__CORS_ORIGINS, and only with
    # the methods and headers this API actually uses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=settings.api.cors_allow_credentials,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestContextMiddleware)

    # ─── Exception handlers ──────────────────────────────────────────────────
    register_exception_handlers(app)

    # ─── Routers ─────────────────────────────────────────────────────────────
    app.include_router(api_router, prefix=settings.api.api_prefix)

    # ─── OpenInference instrumentation (auto-traces LLM, HTTP, etc.) ─────────
    # Wraps every request/response so it shows up as a trace in Phoenix, with no
    # per-route tracing code needed. Skipped when tracing is off.
    if tracing_on:
        instrument_app(app)

    return app
