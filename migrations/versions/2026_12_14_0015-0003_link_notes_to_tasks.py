"""link notes to tasks

Revision ID: 0003_link_notes_to_tasks
Revises: 0002_add_notes
Create Date: 2026-12-14 00:15:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_link_notes_to_tasks"
down_revision: str | None = "0002_add_notes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("notes", sa.Column("task_id", sa.BigInteger(), nullable=True))
    op.create_foreign_key(
        "fk_notes_task_id_tasks",
        "notes",
        "tasks",
        ["task_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_notes_task_id", "notes", ["task_id"], unique=False)
    op.create_index(
        "ix_notes_user_id_task_id",
        "notes",
        ["user_id", "task_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_notes_user_id_task_id", table_name="notes")
    op.drop_index("ix_notes_task_id", table_name="notes")
    op.drop_constraint("fk_notes_task_id_tasks", "notes", type_="foreignkey")
    op.drop_column("notes", "task_id")
