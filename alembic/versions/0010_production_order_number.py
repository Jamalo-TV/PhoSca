"""Give production orders a stable delivery prefix."""
import sqlalchemy as sa
from alembic import op

revision = "0010_production_order_number"
down_revision = "0009_training_consent"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("albums", sa.Column("order_number", sa.String(12), nullable=True))
    op.create_index("ix_albums_order_number", "albums", ["order_number"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_albums_order_number", table_name="albums")
    op.drop_column("albums", "order_number")
