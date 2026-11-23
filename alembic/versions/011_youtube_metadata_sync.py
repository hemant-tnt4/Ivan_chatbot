"""Compatibility anchor for the retired, previously applied YouTube sync revision.

Revision ID: 011_youtube_metadata_sync
Revises: d36ee924606a

The original migration source is no longer available. Existing databases at this
revision already contain its YouTube sync schema. This restored revision is a
no-op graph anchor: new databases do not recreate a discontinued feature, while
existing databases can advance through the reconciliation and cleanup revisions.
"""
from typing import Sequence, Union

revision: str = "011_youtube_metadata_sync"
down_revision: Union[str, None] = "d36ee924606a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
