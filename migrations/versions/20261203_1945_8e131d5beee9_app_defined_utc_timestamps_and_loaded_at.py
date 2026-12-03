"""app defined utc timestamps and loaded_at

Timestamps move from SQLite's CURRENT_TIMESTAMP to application-defined UTC values, and
dataset_versions gains loaded_at so "the current dataset" no longer means "the highest id".

Revision ID: 8e131d5beee9
Revises: 3635f5be6825
Create Date: 2026-12-03 19:45:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "8e131d5beee9"
down_revision: str | Sequence[str] | None = "3635f5be6825"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SQLITE_NOW = sa.text("(CURRENT_TIMESTAMP)")


def upgrade() -> None:
    """Upgrade schema."""
    # added nullable first: existing rows need a value before the column can become NOT NULL
    with op.batch_alter_table("dataset_versions") as batch_op:
        batch_op.add_column(sa.Column("loaded_at", sa.DateTime(), nullable=True))
    # a version that exists was loaded when it was created
    op.execute("UPDATE dataset_versions SET loaded_at = created_at")
    with op.batch_alter_table("dataset_versions") as batch_op:
        batch_op.alter_column("loaded_at", existing_type=sa.DateTime(), nullable=False)
        batch_op.alter_column(
            "created_at", existing_type=sa.DateTime(), server_default=None, existing_nullable=False
        )
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.alter_column(
            "created_at", existing_type=sa.DateTime(), server_default=None, existing_nullable=False
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.alter_column(
            "created_at",
            existing_type=sa.DateTime(),
            server_default=SQLITE_NOW,
            existing_nullable=False,
        )
    with op.batch_alter_table("dataset_versions") as batch_op:
        batch_op.alter_column(
            "created_at",
            existing_type=sa.DateTime(),
            server_default=SQLITE_NOW,
            existing_nullable=False,
        )
        batch_op.drop_column("loaded_at")
