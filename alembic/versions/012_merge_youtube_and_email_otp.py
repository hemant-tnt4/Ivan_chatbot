"""Merge the legacy YouTube sync and email OTP migration branches.

Revision ID: 012_merge_youtube_email_otp
Revises: 011_youtube_metadata_sync, 011_email_otp_verifications
"""
from typing import Sequence, Union

revision: str = "012_merge_youtube_email_otp"
down_revision: Union[str, tuple[str, str], None] = (
    "011_youtube_metadata_sync",
    "011_email_otp_verifications",
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
