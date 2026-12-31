"""Add messages.model_messages: the exact pydantic-ai messages of each turn.

On the next turn these saved messages are sent to the model again, so it
remembers what was said. Existing rows get NULL and are rebuilt from their
role and text instead (see memory/model_messages.py).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# Alembic uses these ids to know the order of the migrations.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the nullable model_messages JSON column to messages."""
    # batch_alter_table lets SQLite (demo and tests) do the change too.
    with op.batch_alter_table("messages") as batch:
        batch.add_column(sa.Column("model_messages", postgresql.JSON(), nullable=True))


def downgrade() -> None:
    """Remove the model_messages column again."""
    with op.batch_alter_table("messages") as batch:
        batch.drop_column("model_messages")
