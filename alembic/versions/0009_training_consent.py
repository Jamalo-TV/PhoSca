"""Record voluntary customer participation in scanner training."""
import sqlalchemy as sa
from alembic import op

revision = "0009_training_consent"
down_revision = "0008_album_kind"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tenants", sa.Column("training_opt_in", sa.Boolean(), nullable=True))
    op.add_column("tenants", sa.Column("training_consent_id", sa.String(32), nullable=True))
    op.add_column("pages", sa.Column("training_edit_consent", sa.String(32), nullable=True))
    # Existing profiles keep using the library with sharing off. A new profile
    # has a NULL choice until its owner answers the welcome notice.
    op.execute("UPDATE tenants SET training_opt_in = false WHERE name LIKE 'phosca/local/%'")


def downgrade() -> None:
    op.drop_column("pages", "training_edit_consent")
    op.drop_column("tenants", "training_consent_id")
    op.drop_column("tenants", "training_opt_in")
