# Persistence

The database where the app saves conversations, their messages, and prompt
versions.

## What it is

A thin layer over SQLAlchemy (Python's standard database toolkit), fully
async so a request waiting on the database doesn't block the others.

- The **engine** is the connection pool: a few open database connections the
  app reuses. `containers.py` builds one for the whole app.
- A **session** is one unit of work borrowed from the pool: some queries,
  then a commit.
- The **tables** are Python classes in `models.py`: `conversations`,
  `messages` and `prompt_versions`.
- **Migrations** (small scripts that create or change the tables) live in
  `migrations/` and are run with Alembic.

This folder only describes and connects to the data. When to save or load it
is decided by the repositories in [memory](../memory/README.md) (for example
`ConversationRepo`) and by `DbPromptStore` in [prompts](../prompts/README.md).

## When to use it

- **Chat history:** every turn is saved here, so conversations survive a
  restart and `/api/v1/sessions` can list them (see [api](../api/README.md)).
- **Prompts in the database:** with `PROMPT_STORE__DB_ENABLED=true`, prompts
  are read from `prompt_versions`, so they can change without a release.

Document chunks are not stored here; they go to the
[vector store](../vectorstore/README.md). Redis only caches recent messages.

## How to use it

Point the app at a database and create the tables:

```bash
DATABASE_URL=postgresql+asyncpg://genai:genai@localhost:5432/genai_template  # make compose-up starts it
# DATABASE_URL=sqlite+aiosqlite:///./local.db                                # no server needed
DATABASE__POOL_SIZE=10        # connections kept open
DATABASE__ECHO=false          # true prints every SQL query
make migrate                  # create or update all tables
```

`make demo` does this for you with a SQLite file (`demo.db`). In code, borrow
a session from the app's shared session factory:

```python
from sqlalchemy import select
from genai_template.persistence.models import Conversation

session_factory = container.db_session_factory()
async with session_factory() as session:
    result = await session.execute(select(Conversation).where(Conversation.user_id == "alice"))
    conversations = result.scalars().all()
```

Most code should use a repository such as `container.conversation_repo()`
instead of writing queries.

## How to swap or extend it

- **Another database:** set `DATABASE_URL` to a SQLAlchemy async URL.
  Postgres (asyncpg) and SQLite (aiosqlite) are the ones shipped and tested.
  You could try another database with an async driver: install the driver,
  then run `make migrate` and `tests/unit/test_migrations.py` against it to
  check that the column types in `models.py` work there.
- **A new table or column:** change `models.py`, run
  `make migration msg="add users table"`, read the generated file, then run
  `make migrate`. Put the code that reads and writes it in a repository and
  register that in `containers.py`. See the
  [migrations guide](migrations/README.md).

## Files in this folder

| File | What it does |
|---|---|
| `database.py` | `create_engine()`, `create_session_factory()` and `dispose_engine()`: the connection pool and its sessions. |
| `models.py` | The tables as SQLAlchemy classes: `Conversation`, `Message`, `PromptVersion`. |
| `migrations/` | Alembic scripts that create and update the tables; see its [README](migrations/README.md). |
| `__init__.py` | Marks the folder as a package and lists the files above. |
