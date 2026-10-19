"""Add conversation fact ledger for exact user-provided facts.

Revision ID: 007_conversation_fact_ledger
Revises: 006_appointments
"""
from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "007_conversation_fact_ledger"
down_revision: Union[str, None] = "006_appointments"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "conversation_facts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False
        ),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("key", sa.String(length=100), nullable=False),
        sa.Column("label", sa.String(length=255), nullable=False),
        sa.Column("original_value", sa.Text(), nullable=False),
        sa.Column("normalized_value", sa.Text(), nullable=False),
        sa.Column("numeric_value", sa.Float(), nullable=True),
        sa.Column("unit", sa.String(length=50), nullable=True),
        sa.Column("currency", sa.String(length=10), nullable=True),
        sa.Column(
            "source_message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("messages.id", ondelete="SET NULL"),
            nullable=True
        ),
        sa.Column("source_turn", sa.Integer(), nullable=True),
        sa.Column("source_excerpt", sa.Text(), nullable=True),
        sa.Column("source_attribution", sa.String(length=50), nullable=False, server_default="user_stated"),
        sa.Column("status", sa.String(length=50), nullable=False, server_default="active"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("correction_status", sa.String(length=50), nullable=False, server_default="original"),
        sa.Column(
            "supersedes_fact_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversation_facts.id", ondelete="SET NULL"),
            nullable=True
        ),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()")
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()")
        ),
        sa.PrimaryKeyConstraint("id")
    )
    op.create_index(
        "idx_conversation_facts_conv_key",
        "conversation_facts",
        ["conversation_id", "key"]
    )
    op.create_index(
        "idx_conversation_facts_conv_category",
        "conversation_facts",
        ["conversation_id", "category"]
    )


def downgrade() -> None:
    op.drop_index("idx_conversation_facts_conv_category", table_name="conversation_facts")
    op.drop_index("idx_conversation_facts_conv_key", table_name="conversation_facts")
    op.drop_table("conversation_facts")
