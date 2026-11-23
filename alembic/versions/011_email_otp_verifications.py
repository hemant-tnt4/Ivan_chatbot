"""Persist appointment email OTP verification state.

Revision ID: 011_email_otp_verifications
Revises: d36ee924606a
Create Date: 2026-11-03
"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "011_email_otp_verifications"
down_revision: Union[str, None] = "d36ee924606a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind) if not context.is_offline_mode() else None

    if inspector is None or "phone_verified_at" not in {
        column["name"] for column in inspector.get_columns("appointments")
    }:
        op.add_column("appointments", sa.Column("phone_verified_at", sa.DateTime(timezone=True), nullable=True))

    existing_checks = (
        {constraint["name"] for constraint in inspector.get_check_constraints("appointments")}
        if inspector is not None else {"chk_appointments_state"}
    )
    if "chk_appointments_state" in existing_checks:
        op.drop_constraint("chk_appointments_state", "appointments", type_="check")
    op.create_check_constraint(
        "chk_appointments_state", "appointments",
        "state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', 'EMAIL_VERIFICATION_PENDING', "
        "'READY_FOR_AVAILABILITY', 'SLOTS_SHOWN', 'SLOT_SELECTED', 'BOOKING_IN_PROGRESS', "
        "'BOOKED', 'BOOKING_FAILED', 'CANCELLED')",
    )
    table_exists = inspector is not None and "email_otp_verifications" in inspector.get_table_names()
    if table_exists:
        existing_columns = {
            column["name"] for column in inspector.get_columns("email_otp_verifications")
        }
        expected_columns = {
            "id", "booking_id", "session_hash", "email", "otp_hash", "otp_salt",
            "expires_at", "attempts", "verified_at", "created_at", "updated_at",
        }
        if not expected_columns.issubset(existing_columns):
            raise RuntimeError(
                "Existing email_otp_verifications table has an unexpected schema; refusing adoption."
            )
        existing_foreign_keys = inspector.get_foreign_keys("email_otp_verifications")
        if not any(
            foreign_key.get("constrained_columns") == ["booking_id"]
            and foreign_key.get("referred_table") == "appointments"
            and foreign_key.get("referred_columns") == ["id"]
            and (foreign_key.get("options") or {}).get("ondelete", "").upper() == "CASCADE"
            for foreign_key in existing_foreign_keys
        ):
            raise RuntimeError(
                "Existing email_otp_verifications table is missing its appointment FK; refusing adoption."
            )
        unique_constraints = inspector.get_unique_constraints("email_otp_verifications")
        if not any(constraint.get("column_names") == ["booking_id"] for constraint in unique_constraints):
            raise RuntimeError(
                "Existing email_otp_verifications table is missing its booking uniqueness constraint; refusing adoption."
            )
    else:
        op.create_table(
            "email_otp_verifications",
            sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("booking_id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("session_hash", sa.String(length=64), nullable=False),
            sa.Column("email", sa.String(length=320), nullable=False),
            sa.Column("otp_hash", sa.String(length=128), nullable=False),
            sa.Column("otp_salt", sa.String(length=64), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
            sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.CheckConstraint("attempts >= 0", name="chk_email_otp_attempts_nonnegative"),
            sa.ForeignKeyConstraint(["booking_id"], ["appointments.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("booking_id", name="uq_email_otp_booking_id"),
        )

    index_names = (
        {index["name"] for index in inspector.get_indexes("email_otp_verifications")}
        if inspector is not None and table_exists else set()
    )
    for name, columns in (
        ("ix_email_otp_verifications_session_hash", ["session_hash"]),
        ("ix_email_otp_verifications_email", ["email"]),
        ("ix_email_otp_verifications_expires_at", ["expires_at"]),
        ("ix_email_otp_session_email", ["session_hash", "email"]),
    ):
        if name not in index_names:
            op.create_index(name, "email_otp_verifications", columns)


def downgrade() -> None:
    op.drop_index("ix_email_otp_session_email", table_name="email_otp_verifications")
    op.drop_index("ix_email_otp_verifications_expires_at", table_name="email_otp_verifications")
    op.drop_index("ix_email_otp_verifications_email", table_name="email_otp_verifications")
    op.drop_index("ix_email_otp_verifications_session_hash", table_name="email_otp_verifications")
    op.drop_table("email_otp_verifications")
    op.drop_constraint("chk_appointments_state", "appointments", type_="check")
    op.create_check_constraint(
        "chk_appointments_state", "appointments",
        "state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', 'READY_FOR_AVAILABILITY', "
        "'SLOTS_SHOWN', 'SLOT_SELECTED', 'BOOKING_IN_PROGRESS', 'BOOKED', 'BOOKING_FAILED', 'CANCELLED')",
    )
    op.drop_column("appointments", "phone_verified_at")
