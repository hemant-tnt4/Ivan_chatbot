"""Add an approximate cosine index for document embeddings.

Revision ID: 004_document_embedding_hnsw
Revises: 003_add_contact_id
"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

revision: str = "004_document_embedding_hnsw"
down_revision: Union[str, None] = "003_add_contact_id"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not context.is_offline_mode():
        version = op.get_bind().execute(
            sa.text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        if version is None or tuple(int(part) for part in version.split(".")[:2]) < (0, 8):
            raise RuntimeError(
                "pgvector 0.8.0 or newer is required for filtered HNSW retrieval."
            )

    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS "
            "idx_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(
            "DROP INDEX CONCURRENTLY IF EXISTS idx_document_chunks_embedding_hnsw"
        )
