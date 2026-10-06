"""Add contact_id to conversations

Revision ID: 003_add_contact_id
Revises: 002_ingestion_heading_path
Create Date: 2026-10-06

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '003_add_contact_id'
down_revision: Union[str, None] = '002_ingestion_heading_path'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('conversations', sa.Column('contact_id', sa.String(length=255), nullable=True))
    op.create_index('idx_conversations_contact_id', 'conversations', ['contact_id'])


def downgrade() -> None:
    op.drop_index('idx_conversations_contact_id', table_name='conversations')
    op.drop_column('conversations', 'contact_id')
