"""Persist appointment trigger separately from purpose and workflow state."""

from alembic import op
import sqlalchemy as sa


revision = "015_appointment_booking_trigger"
down_revision = "014_slot_reservation_processing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "appointments",
        sa.Column("booking_trigger", sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("appointments", "booking_trigger")
