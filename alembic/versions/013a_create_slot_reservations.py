"""Create the slot_reservations table.

Revision ID: 013a_create_slot_reservations
Revises: 013_remove_yt_sync
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "013a_create_slot_reservations"
down_revision = "013_remove_yt_sync"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "slot_reservations",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "booking_id",
            postgresql.UUID(as_uuid=True),
            nullable=True,
        ),
        sa.Column(
            "start_time",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "end_time",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "timezone",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "calendar_event_id",
            sa.String(length=128),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["booking_id"],
            ["appointments.id"],
            name="fk_slot_reservations_booking_id_appointments",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint(
            "id",
            name="pk_slot_reservations",
        ),
        sa.CheckConstraint(
            "status IN ('active', 'confirmed', 'released', 'expired')",
            name="chk_slot_reservations_status",
        ),
        postgresql.ExcludeConstraint(
            (
                sa.text("tstzrange(start_time, end_time, '[)')"),
                "&&",
            ),
            name="excl_slot_reservations_no_overlap",
            where=sa.text(
                "status IN ('active', 'confirmed')"
            ),
            using="gist",
        ),
    )

    op.create_index(
        "ix_slot_reservations_booking_id",
        "slot_reservations",
        ["booking_id"],
        unique=False,
    )

    op.create_index(
        "ix_slot_reservations_expires_at",
        "slot_reservations",
        ["expires_at"],
        unique=False,
    )

    op.create_index(
        "ix_slot_reservations_status_expires",
        "slot_reservations",
        ["status", "expires_at"],
        unique=False,
    )

    op.create_index(
        "ix_slot_reservations_booking_status",
        "slot_reservations",
        ["booking_id", "status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_slot_reservations_booking_status",
        table_name="slot_reservations",
    )
    op.drop_index(
        "ix_slot_reservations_status_expires",
        table_name="slot_reservations",
    )
    op.drop_index(
        "ix_slot_reservations_expires_at",
        table_name="slot_reservations",
    )
    op.drop_index(
        "ix_slot_reservations_booking_id",
        table_name="slot_reservations",
    )

    op.drop_table("slot_reservations")