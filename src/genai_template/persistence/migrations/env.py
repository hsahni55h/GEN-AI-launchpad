"""Alembic's start-up script: tells Alembic which database and which tables.

Alembic runs this file for every command (`make migrate`, `make migration`).
It does two things:

1. Picks the database. It uses the app's own setting (DATABASE_URL, or
   DATABASE__URL, from your environment or .env), so the app and its
   migrations can never point at different databases. Code can still pass
   another address with config.set_main_option("sqlalchemy.url", ...), which
   the tests do.
2. Points Alembic at the app's tables (Base.metadata in persistence/models.py),
   so `make migration` can compare models.py with the real database and write
   the difference as a new migration file.

The app talks to the database asynchronously (asyncpg, aiosqlite), so this
script opens an async connection and runs the migrations through it.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from genai_template.persistence.models import Base
from genai_template.settings import get_settings

config = context.config
# Use the log settings from alembic.ini so you see "Running upgrade ..." lines.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)
target_metadata = Base.metadata


def _database_url() -> str:
    """The address set in code (tests) wins; otherwise use the app's setting."""
    return config.get_main_option("sqlalchemy.url") or get_settings().database.url


def _configure(**kwargs: object) -> None:
    """Settings shared by offline and online mode."""
    is_sqlite = _database_url().startswith("sqlite")
    context.configure(
        target_metadata=target_metadata,
        # SQLite can't change a column in place. "Batch mode" makes Alembic
        # rebuild the table instead, so the same migrations work on SQLite
        # (demo, tests) and Postgres (production).
        render_as_batch=is_sqlite,
        # SQLite reports UUID columns back as NUMERIC, which would make
        # `make migration` think every id column changed. Only compare column
        # types on real databases like Postgres.
        compare_type=not is_sqlite,
        **kwargs,  # type: ignore[arg-type]
    )


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    _configure(url=_database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def _run_with_connection(connection: Connection) -> None:
    _configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Connect to the database and apply the migrations."""
    # NullPool: open one connection for this run and close it afterwards.
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(_run_with_connection)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
