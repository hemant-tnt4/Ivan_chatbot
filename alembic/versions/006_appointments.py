"""Persist appointment booking state and confirmed calendar events.

Revision ID: 006_appointments
Revises: 005_guest_session_memory
"""
from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import context, op

revision: str = "006_appointments"
down_revision: Union[str, None] = "005_guest_session_memory"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _create_table() -> None:
    op.create_table(
        "appointments",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            nullable=False
        ),
        sa.Column("contact_id", sa.String(length=255), nullable=True),
        sa.Column("name", sa.String(length=255), nullable=True),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("phone", sa.String(length=32), nullable=True),
        sa.Column("company_name", sa.String(length=255), nullable=True),
        sa.Column("issue", sa.Text(), nullable=True),
        sa.Column("calendar_event_id", sa.String(length=128), nullable=True),
        sa.Column("requested_date", sa.Date(), nullable=True),
        sa.Column("requested_start_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("requested_time_text", sa.String(length=128), nullable=True),
        sa.Column("start_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("end_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("timezone", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("state", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'confirmed', 'failed', 'cancelled')",
            name="chk_appointments_status"
        ),
        sa.CheckConstraint(
            "state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', "
            "'READY_FOR_AVAILABILITY', 'SLOTS_SHOWN', 'SLOT_SELECTED', "
            "'BOOKING_IN_PROGRESS', 'BOOKED', 'BOOKING_FAILED', 'CANCELLED')",
            name="chk_appointments_state"
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id")
    )


def _create_indexes(existing_names: set[str] | None = None) -> None:
    existing_names = existing_names or set()
    if "uq_appointments_pending_conversation" not in existing_names:
        op.create_index(
            "uq_appointments_pending_conversation",
            "appointments",
            ["conversation_id"],
            unique=True,
            postgresql_where=sa.text("status = 'pending'")
        )
    if "idx_appointments_conversation_created" not in existing_names:
        op.create_index(
            "idx_appointments_conversation_created",
            "appointments",
            ["conversation_id", "created_at"]
        )
    if "ix_appointments_calendar_event_id" not in existing_names:
        op.create_index(
            "ix_appointments_calendar_event_id",
            "appointments",
            ["calendar_event_id"],
            unique=True
        )


def upgrade() -> None:
    if context.is_offline_mode():
        _create_table()
        _create_indexes()
        return

    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("appointments"):
        _create_table()
        _create_indexes()
        return

    expected_columns = {
        "id", "conversation_id", "contact_id", "name", "email", "phone",
        "company_name", "issue", "calendar_event_id", "requested_date",
        "requested_start_time", "requested_time_text", "start_time",
        "end_time", "timezone", "status", "state", "created_at", "updated_at"
    }
    actual_columns = {
        column["name"] for column in inspector.get_columns("appointments")
    }
    missing_columns = sorted(expected_columns - actual_columns)
    if missing_columns:
        raise RuntimeError(
            "Existing appointments table is missing required columns: "
            + ", ".join(missing_columns)
        )

    primary_key = inspector.get_pk_constraint("appointments").get("constrained_columns")
    if primary_key != ["id"]:
        raise RuntimeError(
            "Existing appointments table has an unexpected primary key; "
            "review it before applying this migration."
        )

    foreign_keys = inspector.get_foreign_keys("appointments")
    if not any(
        fk.get("constrained_columns") == ["conversation_id"]
        and fk.get("referred_table") == "conversations"
        and fk.get("referred_columns") == ["id"]
        and fk.get("options", {}).get("ondelete", "").upper() == "CASCADE"
        for fk in foreign_keys
    ):
        op.create_foreign_key(
            "fk_appointments_conversation_id_conversations",
            "appointments",
            "conversations",
            ["conversation_id"],
            ["id"],
            ondelete="CASCADE"
        )

    constraints = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("appointments")
    }
    if "chk_appointments_status" in constraints:
        op.drop_constraint(
            "chk_appointments_status",
            "appointments",
            type_="check"
        )
    op.create_check_constraint(
        "chk_appointments_status",
        "appointments",
        "status IN ('pending', 'confirmed', 'failed', 'cancelled')"
    )

    if "chk_appointments_state" in constraints:
        op.drop_constraint(
            "chk_appointments_state",
            "appointments",
            type_="check"
        )
    op.create_check_constraint(
        "chk_appointments_state",
        "appointments",
        "state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', "
        "'READY_FOR_AVAILABILITY', 'SLOTS_SHOWN', 'SLOT_SELECTED', "
        "'BOOKING_IN_PROGRESS', 'BOOKED', 'BOOKING_FAILED', 'CANCELLED')"
    )

    indexes = {
        index["name"] for index in inspector.get_indexes("appointments")
    }
    _create_indexes(indexes)


def downgrade() -> None:
    op.drop_index("ix_appointments_calendar_event_id", table_name="appointments")
    op.drop_index(
        "idx_appointments_conversation_created",
        table_name="appointments"
    )
    op.drop_index(
        "uq_appointments_pending_conversation",
        table_name="appointments"
    )
    op.drop_table("appointments")
