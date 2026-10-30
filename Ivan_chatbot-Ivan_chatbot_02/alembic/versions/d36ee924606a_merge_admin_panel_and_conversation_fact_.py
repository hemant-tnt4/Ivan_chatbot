"""merge admin panel and conversation fact ledger

Revision ID: d36ee924606a
Revises: "('007_conversation_fact_ledger', '010_chunk_exclusion_lifecycle')"
Create Date: 2026-10-20 02:01:39.977944+00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import pgvector


# revision identifiers, used by Alembic.
revision: str = 'd36ee924606a'
down_revision: Union[str, None] = ('007_conversation_fact_ledger', '010_chunk_exclusion_lifecycle')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
