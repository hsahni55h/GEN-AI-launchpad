"""Connect to the database: the connection pool and the sessions that use it.

What it is:
    The engine is the connection pool: a few open database connections the
    app reuses. A session is one unit of work borrowed from the pool (some
    queries, then a commit). Everything is async, so a request waiting on the
    database doesn't block the others.

When to use it:
    You rarely call it yourself. containers.py builds one engine and one
    session factory for the whole app, and the repositories (for example
    memory/conversation_repo.py) borrow a session for each piece of work.

How to use it:
    engine = create_engine(settings.database)
    session_factory = create_session_factory(engine)
    async with session_factory() as session:
        ...
    await dispose_engine(engine)  # on shutdown

How to change it:
    DATABASE_URL picks the database: Postgres with asyncpg in production,
    SQLite with aiosqlite for the demo and tests. Pool size and other
    options are the DATABASE__* settings (DatabaseSettings in settings.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from genai_template.settings import DatabaseSettings


def create_engine(settings: DatabaseSettings) -> AsyncEngine:
    """Create the engine (connection pool) from the DATABASE__* settings.

    Connections are checked before use (pool_pre_ping), so a connection the
    database closed while idle is replaced instead of failing a request.

    Example:
        engine = create_engine(settings.database)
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
    """Create a factory that gives out a new session on this engine each time it is called.

    Example:
        session_factory = create_session_factory(engine)
        async with session_factory() as session:
            ...
    """
    # expire_on_commit=False: by default, after commit() SQLAlchemy reloads an
    # object's fields from the database the next time they are read. In async
    # code that reload fails once the session is closed, so keep the values
    # already loaded instead.
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def dispose_engine(engine: AsyncEngine) -> None:
    """Close every connection in the pool. Call it once, when the app shuts down."""
    await engine.dispose()
