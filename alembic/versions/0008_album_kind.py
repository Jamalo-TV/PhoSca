"""Keep standalone scans in history alongside named albums."""
import sqlalchemy as sa
from alembic import op

revision = "0008_album_kind"
down_revision = "0007_mobile_review_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("albums", sa.Column("kind", sa.String(12), nullable=False, server_default="album"))
    op.execute("UPDATE albums SET kind = 'scan' WHERE name LIKE 'Local analysis %' "
               "AND description = 'Created from the local analyze workspace.'")


def downgrade() -> None:
    op.drop_column("albums", "kind")
