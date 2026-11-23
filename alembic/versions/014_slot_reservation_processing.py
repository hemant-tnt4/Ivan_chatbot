"""Keep slot reservations exclusive during uncertain Calendar operations.

Revision ID: 014_slot_reservation_processing
Revises: 013_remove_yt_sync
"""

from alembic import op

revision = "014_slot_reservation_processing"
down_revision =  "013a_create_slot_reservations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint(
        "excl_slot_reservations_no_overlap",
        "slot_reservations",
    )
    op.drop_constraint(
        "chk_slot_reservations_status",
        "slot_reservations",
        type_="check",
    )
    op.create_check_constraint(
        "chk_slot_reservations_status",
        "slot_reservations",
        "status IN ('active', 'processing', 'confirmed', 'released', 'expired')",
    )
    op.execute(
        "ALTER TABLE slot_reservations ADD CONSTRAINT "
        "excl_slot_reservations_no_overlap EXCLUDE USING gist "
        "(tstzrange(start_time, end_time, '[)') WITH &&) "
        "WHERE (status IN ('active', 'processing', 'confirmed'))"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE slot_reservations SET status = 'active', expires_at = now() "
        "WHERE status = 'processing'"
    )
    op.drop_constraint(
        "excl_slot_reservations_no_overlap",
        "slot_reservations",
    )
    op.drop_constraint(
        "chk_slot_reservations_status",
        "slot_reservations",
        type_="check",
    )
    op.create_check_constraint(
        "chk_slot_reservations_status",
        "slot_reservations",
        "status IN ('active', 'confirmed', 'released', 'expired')",
    )
    op.execute(
        "ALTER TABLE slot_reservations ADD CONSTRAINT "
        "excl_slot_reservations_no_overlap EXCLUDE USING gist "
        "(tstzrange(start_time, end_time, '[)') WITH &&) "
        "WHERE (status IN ('active', 'confirmed'))"
    )
