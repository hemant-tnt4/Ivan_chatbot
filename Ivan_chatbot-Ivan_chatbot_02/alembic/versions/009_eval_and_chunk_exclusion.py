"""Add message_evaluations, chunk_exclusions, chunk_corrections, and is_excluded on document_chunks.

Revision ID: 009_eval_and_chunk_exclusion
Revises: 008_admin_audit_logs
Create Date: 2026-10-15
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "009_eval_and_chunk_exclusion"
down_revision = "008_admin_audit_logs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Add is_excluded column to document_chunks
    op.add_column(
        "document_chunks",
        sa.Column("is_excluded", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.create_index(
        "idx_document_chunks_is_excluded",
        "document_chunks",
        ["is_excluded"],
    )

    # 2. Create chunk_exclusions table
    op.create_table(
        "chunk_exclusions",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("document_name", sa.String(255), nullable=False),
        sa.Column("heading_path", sa.String(512), nullable=True),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("created_by", UUID(as_uuid=True), sa.ForeignKey("admin_users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_chunk_exclusions_doc_heading_hash", "chunk_exclusions", ["document_name", "heading_path", "content_hash"])
    op.create_index(
        "uq_chunk_exclusions_active_hash",
        "chunk_exclusions",
        ["document_name", "heading_path", "content_hash"],
        unique=True,
        postgresql_where=sa.text("active = true"),
    )
    op.create_index("ix_chunk_exclusions_active", "chunk_exclusions", ["active"])
    op.create_index("ix_chunk_exclusions_created_at", "chunk_exclusions", ["created_at"])
    op.create_index("ix_chunk_exclusions_created_by", "chunk_exclusions", ["created_by"])

    # 3. Create chunk_corrections table
    op.create_table(
        "chunk_corrections",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("document_name", sa.String(255), nullable=False),
        sa.Column("heading_path", sa.String(512), nullable=True),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("corrected_content", sa.Text(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="active"),
        sa.Column("created_by", UUID(as_uuid=True), sa.ForeignKey("admin_users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("status IN ('active', 'stale', 'discarded')", name="chk_chunk_corrections_status"),
    )
    op.create_index("ix_chunk_corrections_doc_heading_hash", "chunk_corrections", ["document_name", "heading_path", "content_hash"])
    op.create_index(
        "uq_chunk_corrections_active_hash",
        "chunk_corrections",
        ["document_name", "heading_path", "content_hash"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_index("ix_chunk_corrections_status", "chunk_corrections", ["status"])
    op.create_index("ix_chunk_corrections_created_at", "chunk_corrections", ["created_at"])
    op.create_index("ix_chunk_corrections_created_by", "chunk_corrections", ["created_by"])

    # 4. Create message_evaluations table
    op.create_table(
        "message_evaluations",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("conversation_id", UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("message_id", UUID(as_uuid=True), sa.ForeignKey("messages.id", ondelete="CASCADE"), nullable=False),
        sa.Column("admin_user_id", UUID(as_uuid=True), sa.ForeignKey("admin_users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("is_helpful", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.String(100), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("metadata", JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("message_id", "admin_user_id", name="uq_message_evaluations_message_admin"),
    )
    op.create_index("ix_message_evaluations_conv_id", "message_evaluations", ["conversation_id"])
    op.create_index("ix_message_evaluations_message_id", "message_evaluations", ["message_id"])
    op.create_index("ix_message_evaluations_admin_user_id", "message_evaluations", ["admin_user_id"])
    op.create_index("ix_message_evaluations_created_at", "message_evaluations", ["created_at"])


def downgrade() -> None:
    # Drop message_evaluations
    op.drop_index("ix_message_evaluations_created_at", table_name="message_evaluations")
    op.drop_index("ix_message_evaluations_admin_user_id", table_name="message_evaluations")
    op.drop_index("ix_message_evaluations_message_id", table_name="message_evaluations")
    op.drop_index("ix_message_evaluations_conv_id", table_name="message_evaluations")
    op.drop_table("message_evaluations")

    # Drop chunk_corrections
    op.drop_index("ix_chunk_corrections_created_by", table_name="chunk_corrections")
    op.drop_index("ix_chunk_corrections_created_at", table_name="chunk_corrections")
    op.drop_index("ix_chunk_corrections_status", table_name="chunk_corrections")
    op.drop_index("uq_chunk_corrections_active_hash", table_name="chunk_corrections", if_exists=True)
    op.drop_index("ix_chunk_corrections_doc_heading_hash", table_name="chunk_corrections")
    op.drop_table("chunk_corrections")

    # Drop chunk_exclusions
    op.drop_index("ix_chunk_exclusions_created_by", table_name="chunk_exclusions")
    op.drop_index("ix_chunk_exclusions_created_at", table_name="chunk_exclusions")
    op.drop_index("ix_chunk_exclusions_active", table_name="chunk_exclusions")
    op.drop_index("uq_chunk_exclusions_active_hash", table_name="chunk_exclusions", if_exists=True)
    op.drop_index("ix_chunk_exclusions_doc_heading_hash", table_name="chunk_exclusions")
    op.drop_table("chunk_exclusions")

    # Drop column and index from document_chunks
    op.drop_index("idx_document_chunks_is_excluded", table_name="document_chunks")
    op.drop_column("document_chunks", "is_excluded")
