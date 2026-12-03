"""Persist the export destination and processing mode per order."""
import sqlalchemy as sa
from alembic import op

revision = "0011_desktop_folders"
down_revision = "0010_production_order_number"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("albums", sa.Column("output_directory", sa.String(512), nullable=True))
    op.add_column("albums", sa.Column("auto_scan", sa.Boolean(), server_default=sa.false(), nullable=False))


def downgrade() -> None:
    op.drop_column("albums", "auto_scan")
    op.drop_column("albums", "output_directory")
