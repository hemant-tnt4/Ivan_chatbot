"""Add heading_path, scope_type, persona_id, and constraints for ingestion

Revision ID: 002_ingestion_heading_path
Revises: 001_initial_schema
Create Date: 2026-10-02

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '002_ingestion_heading_path'
down_revision: Union[str, None] = '001_initial_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Upgrade documents table
    op.add_column('documents', sa.Column('scope_type', sa.String(length=50), nullable=False, server_default='shared'))
    op.add_column('documents', sa.Column('persona_id', sa.String(length=100), nullable=True))
    op.create_index('idx_documents_scope_type', 'documents', ['scope_type'])
    op.create_index('idx_documents_persona_id', 'documents', ['persona_id'])
    op.create_check_constraint(
        'chk_documents_scope_persona',
        'documents',
        "(scope_type IN ('global', 'shared') AND persona_id IS NULL) OR (scope_type = 'persona' AND persona_id IS NOT NULL)"
    )

    # Upgrade document_chunks table
    op.add_column('document_chunks', sa.Column('heading_path', sa.String(length=512), nullable=True))
    op.add_column('document_chunks', sa.Column('content_type', sa.String(length=50), nullable=False, server_default='text'))
    op.add_column('document_chunks', sa.Column('token_count', sa.Integer(), nullable=False, server_default='0'))
    op.add_column('document_chunks', sa.Column('source_type', sa.String(length=50), nullable=False, server_default='FACTUAL'))
    op.add_column('document_chunks', sa.Column('scope_type', sa.String(length=50), nullable=False, server_default='shared'))
    op.add_column('document_chunks', sa.Column('persona_id', sa.String(length=100), nullable=True))
    
    op.create_index('idx_document_chunks_heading_path', 'document_chunks', ['heading_path'])
    op.create_index('idx_document_chunks_source_type', 'document_chunks', ['source_type'])
    op.create_index('idx_document_chunks_scope_type', 'document_chunks', ['scope_type'])
    op.create_index('idx_document_chunks_persona_id', 'document_chunks', ['persona_id'])
    op.create_check_constraint(
        'chk_document_chunks_scope_persona',
        'document_chunks',
        "(scope_type IN ('global', 'shared') AND persona_id IS NULL) OR (scope_type = 'persona' AND persona_id IS NOT NULL)"
    )


def downgrade() -> None:
    op.drop_constraint('chk_document_chunks_scope_persona', 'document_chunks', type_='check')
    op.drop_index('idx_document_chunks_persona_id', table_name='document_chunks')
    op.drop_index('idx_document_chunks_scope_type', table_name='document_chunks')
    op.drop_index('idx_document_chunks_source_type', table_name='document_chunks')
    op.drop_index('idx_document_chunks_heading_path', table_name='document_chunks')
    op.drop_column('document_chunks', 'persona_id')
    op.drop_column('document_chunks', 'scope_type')
    op.drop_column('document_chunks', 'source_type')
    op.drop_column('document_chunks', 'token_count')
    op.drop_column('document_chunks', 'content_type')
    op.drop_column('document_chunks', 'heading_path')

    op.drop_constraint('chk_documents_scope_persona', 'documents', type_='check')
    op.drop_index('idx_documents_persona_id', table_name='documents')
    op.drop_index('idx_documents_scope_type', table_name='documents')
    op.drop_column('documents', 'persona_id')
    op.drop_column('documents', 'scope_type')
