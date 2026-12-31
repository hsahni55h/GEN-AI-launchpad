# Database migrations (Alembic)

A migration is a small script that changes the database tables (add a table,
add a column, and so on) in a repeatable, version-controlled way, instead of
someone editing the database by hand. Alembic (SQLAlchemy's migration tool)
writes and runs these scripts. The tables themselves are described in
`../models.py`; see the [persistence README](../README.md) for the bigger picture.

## What is here

| File | What it does |
|---|---|
| `../../../../alembic.ini` | Alembic's settings (where this folder is, log output). No database address. |
| `env.py` | Start-up script. Uses the app's `DATABASE_URL` and the tables in `persistence/models.py`. |
| `script.py.mako` | The template for new migration files. |
| `versions/` | The migrations, oldest first. `0001` creates `conversations`, `messages` and `prompt_versions`; later ones add columns to `messages`. |

## Everyday use

```bash
# Create or update all tables in the database set by DATABASE_URL
make migrate

# After changing persistence/models.py, write a new migration for the change
make migration msg="add users table"
# ...then read the new file in versions/ before committing it.
```

`DATABASE_URL` can point at Postgres (production) or a SQLite file
(demo and local tests), for example:

```bash
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/genai_template make migrate
DATABASE_URL=sqlite+aiosqlite:///./local.db make migrate
```

`make demo` runs the migrations for you against its own SQLite file (`demo.db`).

## Rules of thumb

- Always read a generated migration before committing it. Alembic's
  comparison is good but not perfect: for example, it sees a renamed column as
  "drop the old column, add a new one", which would delete that column's data.
  Fix such cases by hand.
- Give migrations clear names (`add users table`, `add token columns`). The
  name becomes part of the file name and shows up in `uv run alembic history`.
- Never edit a migration that has already run on a shared database. Other
  databases depend on its exact contents. Write a new migration to fix it.
- `tests/unit/test_migrations.py` fails if `models.py` and the migrations
  drift apart, so a forgotten `make migration` is caught by the tests.
