"""Alembic's start-up script: which database to change and which tables to expect.

Alembic (the tool that creates and updates the database tables) runs this
file for every command, such as `make migrate` and `make migration`.
It uses the app's own DATABASE_URL setting, so the app and its migrations
always point at the same database (tests may set another address with
config.set_main_option("sqlalchemy.url", ...)). It also hands Alembic the
tables in persistence/models.py, so `make migration` can compare them with the
real database and write the difference as a new migration file.
The app's database drivers are async (asyncpg, aiosqlite), so the
migrations run through an async connection.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from genai_template.persistence.models import Base
from genai_template.settings import get_settings

config = context.config
# Use the log settings in alembic.ini, so you see the "Running upgrade ..." lines.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)
target_metadata = Base.metadata


def _database_url() -> str:
    """Return the database address: one set in code (tests) wins over the app's setting."""
    return config.get_main_option("sqlalchemy.url") or get_settings().database.url


def _configure(**kwargs: Any) -> None:
    """Configure Alembic with the options shared by offline and online mode."""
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
        **kwargs,
    )


def run_migrations_offline() -> None:
    """Print the SQL instead of running it (`alembic upgrade head --sql`)."""
    _configure(url=_database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def _run_with_connection(connection: Connection) -> None:
    """Run the migrations on an open connection."""
    _configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Connect to the database and apply the migrations."""
    # NullPool: no pool to keep around; open one connection and close it after.
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(_run_with_connection)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
