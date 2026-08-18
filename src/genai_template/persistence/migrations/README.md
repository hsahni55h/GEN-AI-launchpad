# Alembic Migrations

This directory will contain auto-generated Alembic migrations.

## Setup

```bash
# Initialize alembic (already configured in pyproject.toml / alembic.ini)
uv run alembic init src/genai_template/persistence/migrations

# Generate a migration from model changes
make migration msg="initial schema"

# Apply all pending migrations
make migrate
```

## Convention

- Migration files are auto-generated but should be reviewed before committing.
- Name migrations descriptively: `add_conversations_table`, `add_token_columns`, etc.
- Never edit a migration that has already been applied in staging/production.
