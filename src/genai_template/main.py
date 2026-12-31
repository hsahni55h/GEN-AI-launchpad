"""The entry point: builds the FastAPI web app.

What it is:
    create_app() puts the whole app together, in this order:
        settings -> logging -> auth safety check -> tracing -> FastAPI app
        -> container -> LLM check -> middleware -> error handlers -> routes
    The container (containers.py) is the one place that builds and connects
    every part. Tracing means recording each request and LLM call so you can
    inspect it in Arize Phoenix. The app refuses to start, with a clear
    message, if the login setup is unsafe or the LLM can't be built (for
    example a missing API key).

When to use it:
    Whenever you start the web server, or in tests that need the whole app.

How to use it:
    There is no module-level `app` object, so importing this file does
    nothing. The server calls create_app() itself:

        uvicorn --factory genai_template.main:create_app
        gunicorn "genai_template.main:create_app()" -k uvicorn.workers.UvicornWorker

    In tests: client = TestClient(create_app(my_settings))

How to change it:
    - New endpoints: add a file in api/v1/ and list it in api/router.py.
    - New middleware or startup checks: add them in create_app().
    - Work to do when the app starts or stops: add it to lifespan().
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
    """Run startup work before `yield` and shutdown work after it.

    Runs once when the app starts and once when it stops, never per request.
    """
    # Nothing to do at startup: the container builds each part on first use.
    # Put startup tasks here if you need them (e.g. warm a cache).
    yield
    # Send any traces still waiting, then close connections.
    shutdown_tracing()
    container: ApplicationContainer = app.state.container
    # Stop the thread that watches prompt files (it only runs with hot reload on).
    container.yaml_prompt_store().close()
    # Close the database connection pool.
    engine = container.db_engine()
    from genai_template.persistence.database import dispose_engine

    await dispose_engine(engine)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and return the fully set-up FastAPI app.

    Args:
        settings: Settings to use. Leave it out to use the app's shared
            settings from get_settings() (environment variables and .env);
            tests pass their own to try different setups.

    Raises:
        RuntimeError: If the auth setup is unsafe (dev mode outside dev/test).
        ModelConfigError: If LLM__MODEL can't be set up, e.g. its API key is
            missing (see llm/factory.py).

    Example:
        app = create_app()  # reads settings from the environment and .env
    """
    settings = settings or get_settings()

    # Logging first, so everything below logs in the configured format.
    setup_logging(settings)

    # Refuse to start an unprotected app (e.g. auth "dev" mode in production).
    check_auth_settings(settings)

    # Tracing does nothing unless PHOENIX__ENABLED is true.
    tracing_on = setup_tracing(settings) is not None

    app = FastAPI(
        title="GenAI Template",
        description="Ready-to-use, well-explained building blocks for GenAI backends",
        version="0.1.0",
        lifespan=lifespan,
        # The /docs and /redoc pages are turned off (not just hidden) unless
        # API__DEBUG is true, so the list of routes is not public in production.
        docs_url="/docs" if settings.api.debug else None,
        redoc_url="/redoc" if settings.api.debug else None,
    )

    container = ApplicationContainer()
    # Give the container this exact Settings object, so every part of the app
    # (routes, services, database, LLM) reads the same settings.
    container.settings.override(providers.Object(settings))
    # app.state is FastAPI's place for app-wide objects. Routes get services
    # from here, e.g. get_chat_service() in api/v1/chat.py.
    app.state.container = container
    # Read by request dependencies such as get_current_user() in api/deps.py.
    app.state.settings = settings

    # Build the LLM now, not on the first chat, so a missing API key or
    # address stops the app at startup with a message naming the setting to
    # fix, instead of every chat failing later.
    container.llm_model()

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

    register_exception_handlers(app)

    app.include_router(api_router, prefix=settings.api.api_prefix)

    # Record every request as a trace in Phoenix, with no tracing code needed
    # in the routes.
    if tracing_on:
        instrument_app(app)

    return app
