"""Remove the retired local YouTube metadata synchronization schema.

Revision ID: 013_remove_yt_sync
Revises: 012_merge_youtube_email_otp

This migration removes only the three inventoried sync tables. Their indexes,
constraints, and PostgreSQL-generated row types are owned by those tables and
are removed by PostgreSQL with each table. No CASCADE is used.
"""
from typing import Sequence, Union

from alembic import context
from alembic import op
import sqlalchemy as sa

revision: str = "013_remove_yt_sync"
down_revision: Union[str, None] = "012_merge_youtube_email_otp"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLES = {
    "youtube_channel_sync",
    "youtube_videos",
    "youtube_video_guests",
}


def _sync_tables_present(connection) -> set[str]:
    inspector = sa.inspect(connection)
    return TABLES.intersection(inspector.get_table_names(schema="public"))


def _validate_expected_foreign_keys(connection) -> None:
    inspector = sa.inspect(connection)
    expected = {
        "youtube_videos": ("channel_key", "youtube_channel_sync", "channel_key", "RESTRICT"),
        "youtube_video_guests": ("video_id", "youtube_videos", "video_id", "CASCADE"),
        "youtube_channel_sync": None,
    }
    for table in expected:
        actual = []
        for foreign_key in inspector.get_foreign_keys(table, schema="public"):
            columns = foreign_key.get("constrained_columns") or []
            referred_columns = foreign_key.get("referred_columns") or []
            options = foreign_key.get("options") or {}
            actual.append((
                columns[0] if len(columns) == 1 else tuple(columns),
                foreign_key.get("referred_table"),
                referred_columns[0] if len(referred_columns) == 1 else tuple(referred_columns),
                (options.get("ondelete") or "NO ACTION").upper(),
            ))
        wanted = expected[table]
        if (wanted is None and actual) or (
            wanted is not None and (len(actual) != 1 or actual[0] != wanted)
        ):
            raise RuntimeError(
                f"Unexpected foreign-key dependencies on {table}; refusing YouTube sync cleanup."
            )

    # Catch inbound dependencies from any table outside the retired schema too.
    for table_name in inspector.get_table_names(schema="public"):
        if table_name in TABLES:
            continue
        for foreign_key in inspector.get_foreign_keys(table_name, schema="public"):
            if foreign_key.get("referred_table") in TABLES:
                raise RuntimeError(
                    f"Unexpected external foreign-key dependency from {table_name}; "
                    "refusing YouTube sync cleanup."
                )


def _offline_cleanup() -> None:
    """Generate guarded PostgreSQL DDL without relying on live reflection."""
    op.execute("""
DO $youtube_sync_cleanup$
DECLARE
    present_count integer;
    expected_video_fk_count integer;
    expected_guest_fk_count integer;
    internal_fk_count integer;
    external_fk_count integer;
BEGIN
    SELECT count(*) INTO present_count
    FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind = 'r'
      AND c.relname IN ('youtube_channel_sync', 'youtube_videos', 'youtube_video_guests');

    IF present_count = 0 THEN
        RETURN;
    ELSIF present_count <> 3 THEN
        RAISE EXCEPTION 'Partial YouTube sync schema; refusing cleanup';
    END IF;

    SELECT count(*) INTO expected_video_fk_count FROM pg_constraint
    WHERE contype = 'f' AND conrelid = 'public.youtube_videos'::regclass
      AND pg_get_constraintdef(oid) =
          'FOREIGN KEY (channel_key) REFERENCES youtube_channel_sync(channel_key) ON DELETE RESTRICT';

    SELECT count(*) INTO expected_guest_fk_count FROM pg_constraint
    WHERE contype = 'f' AND conrelid = 'public.youtube_video_guests'::regclass
      AND pg_get_constraintdef(oid) =
          'FOREIGN KEY (video_id) REFERENCES youtube_videos(video_id) ON DELETE CASCADE';

    SELECT count(*) INTO internal_fk_count FROM pg_constraint fk
    JOIN pg_class source ON source.oid = fk.conrelid
    JOIN pg_namespace source_schema ON source_schema.oid = source.relnamespace
    JOIN pg_class target ON target.oid = fk.confrelid
    JOIN pg_namespace target_schema ON target_schema.oid = target.relnamespace
    WHERE fk.contype = 'f'
      AND ((source_schema.nspname = 'public'
            AND source.relname IN ('youtube_channel_sync', 'youtube_videos', 'youtube_video_guests'))
           OR (target_schema.nspname = 'public'
               AND target.relname IN ('youtube_channel_sync', 'youtube_videos', 'youtube_video_guests')));

    SELECT count(*) INTO external_fk_count FROM pg_constraint fk
    JOIN pg_class target ON target.oid = fk.confrelid
    JOIN pg_namespace target_schema ON target_schema.oid = target.relnamespace
    JOIN pg_class source ON source.oid = fk.conrelid
    JOIN pg_namespace source_schema ON source_schema.oid = source.relnamespace
    WHERE fk.contype = 'f' AND target_schema.nspname = 'public'
      AND target.relname IN ('youtube_channel_sync', 'youtube_videos', 'youtube_video_guests')
      AND NOT (source_schema.nspname = 'public'
               AND source.relname IN ('youtube_channel_sync', 'youtube_videos', 'youtube_video_guests'));

    IF expected_video_fk_count <> 1 OR expected_guest_fk_count <> 1
       OR internal_fk_count <> 2 OR external_fk_count <> 0 THEN
        RAISE EXCEPTION 'Unexpected YouTube sync foreign-key dependencies; refusing cleanup';
    END IF;

    EXECUTE 'DROP TABLE public.youtube_video_guests';
    EXECUTE 'DROP TABLE public.youtube_videos';
    EXECUTE 'DROP TABLE public.youtube_channel_sync';
END
$youtube_sync_cleanup$;
""")


def upgrade() -> None:
    if context.is_offline_mode():
        _offline_cleanup()
        return

    connection = op.get_bind()
    present = _sync_tables_present(connection)
    if not present:
        # Clean installs pass through the compatibility revision without ever
        # creating the retired synchronization schema.
        return
    if present != TABLES:
        raise RuntimeError(
            "Only part of the inventoried YouTube sync schema exists; "
            "refusing to remove an ambiguous partial installation."
        )

    _validate_expected_foreign_keys(connection)
    # Drop children before parents. No CASCADE: unexpected dependencies must fail.
    op.drop_table("youtube_video_guests", schema="public")
    op.drop_table("youtube_videos", schema="public")
    op.drop_table("youtube_channel_sync", schema="public")


def downgrade() -> None:
    raise RuntimeError(
        "YouTube sync data removal is irreversible. Restore the pre-cleanup database "
        "backup to roll back this migration."
    )
