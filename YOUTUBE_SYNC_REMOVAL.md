# YouTube metadata sync retirement

The active application retrieves YouTube data directly through `YouTubeService` and the YouTube Data API/RSS. No synchronization service, ORM model, repository, route, or scheduled job exists in the active project, so those components were not recreated or removed. Direct retrieval and both configured channels remain in place.

## Alembic history reconciliation

The database was at `011_youtube_metadata_sync`, but its migration file was absent from local Git history. After confirmation, `011_youtube_metadata_sync.py` is restored as a documented no-op compatibility anchor parented to `d36ee924606a`. This preserves the stored revision identifier and allows the existing database to advance. The email OTP migration remains a sibling child of the existing merge; `012_merge_youtube_email_otp` joins both branches.

The app had already created the email OTP table with SQLAlchemy `create_all` even though Alembic had not recorded that migration. The email OTP migration now verifies and adopts that existing matching schema, adds the missing appointment verification column/state constraint, and creates any missing indexes. It refuses an unexpected OTP table schema. No OTP data existed in the table during migration.

`013_remove_youtube_metadata_sync` removes only `youtube_video_guests`, `youtube_videos`, and `youtube_channel_sync`, in child-to-parent order and without `CASCADE`. It validates the inventoried foreign keys, rejects partial installations and unexpected inbound references, and safely skips the tables on new installations. The existing indexes, FK constraints, and PostgreSQL generated table row types are owned by those tables and are removed with them. Downgrading this data removal requires restoring `ivan_before_youtube_removal.dump`.

## Apply and verify

Run `alembic upgrade head`, then verify the database revision and table inventory:

```sql
SELECT version_num FROM alembic_version;
SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;
```

Expected Alembic head: `013_remove_yt_sync`. The migration does not modify appointment, conversation, document, session, admin, or email OTP records.
