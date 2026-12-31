"""Add messages.archived: marks messages folded into a rolling summary.

A rolling summary is a short summary that replaces older messages when a chat
gets long. Summarised messages are kept and marked archived=true, so the full
history is never lost. Existing rows get false (not archived).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# Alembic uses these ids to know the order of the migrations.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the archived flag to messages, false for every existing row."""
    # batch_alter_table lets SQLite (demo and tests) do the change too.
    with op.batch_alter_table("messages") as batch:
        batch.add_column(
            sa.Column("archived", sa.Boolean(), nullable=False, server_default=sa.false())
        )


def downgrade() -> None:
    """Remove the archived flag again."""
    with op.batch_alter_table("messages") as batch:
        batch.drop_column("archived")
