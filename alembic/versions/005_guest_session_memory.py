"""Add hashed guest sessions and session-scoped user memory.

Revision ID: 005_guest_session_memory
Revises: 004_document_embedding_hnsw

Existing conversation session IDs are hashed because older API versions could
store caller-provided session tokens in plaintext.
"""
import hashlib
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "005_guest_session_memory"
down_revision: Union[str, None] = "004_document_embedding_hnsw"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not context.is_offline_mode():
        bind = op.get_bind()
        existing_sessions = bind.execute(
            sa.text("SELECT id, session_id FROM conversations")
        ).all()
        if existing_sessions:
            bind.execute(
                sa.text("UPDATE conversations SET session_id = :session_id WHERE id = :id"),
                [
                    {
                        "id": row.id,
                        "session_id": hashlib.sha256(row.session_id.encode("utf-8")).hexdigest()
                    }
                    for row in existing_sessions
                ]
            )

    op.create_table(
        "guest_sessions",
        sa.Column("token_hash", sa.String(length=64), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()")
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()")
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False)
    )
    op.create_index(
        "idx_guest_sessions_expires_at",
        "guest_sessions",
        ["expires_at"]
    )

    op.add_column(
        "conversations",
        sa.Column("owner_session_hash", sa.String(length=64), nullable=True)
    )
    op.create_foreign_key(
        "fk_conversations_owner_session_hash_guest_sessions",
        "conversations",
        "guest_sessions",
        ["owner_session_hash"],
        ["token_hash"],
        ondelete="CASCADE"
    )
    op.create_index(
        "idx_conversations_owner_session_hash",
        "conversations",
        ["owner_session_hash"]
    )

    op.create_table(
        "user_memories",
        sa.Column(
            "session_token_hash",
            sa.String(length=64),
            sa.ForeignKey("guest_sessions.token_hash", ondelete="CASCADE"),
            primary_key=True
        ),
        sa.Column("user_id", sa.String(length=255), nullable=True),
        sa.Column(
            "memory_data",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb")
        ),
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
        )
    )


def downgrade() -> None:
    op.drop_table("user_memories")
    op.drop_index("idx_conversations_owner_session_hash", table_name="conversations")
    op.drop_constraint(
        "fk_conversations_owner_session_hash_guest_sessions",
        "conversations",
        type_="foreignkey"
    )
    op.drop_column("conversations", "owner_session_hash")
    op.drop_index("idx_guest_sessions_expires_at", table_name="guest_sessions")
    op.drop_table("guest_sessions")
