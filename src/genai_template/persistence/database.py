"""Sets up the connection to Postgres \u2014 the engine and the session factory.

An "engine" is the connection pool itself. A "session" is one unit of work
(a handful of queries, then a commit) borrowed from that pool. containers.py
builds one engine and one session factory for the whole app's lifetime; every
request borrows a session from the factory rather than opening a new
connection each time.

Uses asyncpg for production, aiosqlite for testing (see tests/conftest.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from genai_template.settings import DatabaseSettings


def create_engine(settings: DatabaseSettings) -> AsyncEngine:
    """Create the async connection pool to Postgres, from the database.* settings.

    Args:
        settings: Database configuration (URL, pool size, overflow, recycle,
            and echo flag).

    Returns:
        A configured async SQLAlchemy engine.
    """
    return create_async_engine(
        settings.url,
        echo=settings.echo,
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        pool_recycle=settings.pool_recycle,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create a factory that hands out a new session, bound to the given engine, on demand.

    Args:
        engine: The async engine sessions from this factory will use.

    Returns:
        A session factory bound to the given engine.
    """
    # expire_on_commit=False: normally, right after commit(), SQLAlchemy marks
    # every loaded object "stale" so touching its fields triggers a fresh query.
    # In async code that re-query can't happen safely once the session that
    # loaded the data has closed, so this keeps using the data already in
    # memory instead \u2014 without it, reading a message's fields after its
    # session has ended would raise a confusing error.
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def dispose_engine(engine: AsyncEngine) -> None:
    """Close every pooled connection \u2014 called once, on app shutdown.

    Args:
        engine: The engine whose pooled connections should be closed.
    """
    await engine.dispose()
