from sqlalchemy import select, text
from app.core.logging import logger
from app.db.session import engine, AsyncSessionLocal
from app.db.models import Base, AdminUserModel
from app.admin.auth import hash_password


async def initialize_database_and_seed():
    """
    Safely initialize missing database tables and seed default admin credentials.
    Runs during application lifespan startup.
    Idempotent: checks DB catalog first, never crashes on existing tables.
    """
    try:
        # 1. Enable pgvector extension if supported
        async with engine.begin() as conn:
            try:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            except Exception as e:
                logger.warning(f"Vector extension notice: {e}")

            # 2. Create any missing tables (idempotent - skips existing tables)
            await conn.run_sync(Base.metadata.create_all)

            # 3. Ensure required columns and constraints on existing tables exist
            try:
                await conn.execute(
                    text("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS is_excluded BOOLEAN NOT NULL DEFAULT false;")
                )
                await conn.execute(
                    text("CREATE INDEX IF NOT EXISTS idx_document_chunks_is_excluded ON document_chunks (is_excluded);")
                )
            except Exception as col_err:
                logger.warning(f"Notice ensuring document_chunks.is_excluded: {col_err}")

            try:
                await conn.execute(
                    text("ALTER TABLE appointments ADD COLUMN IF NOT EXISTS phone_verified_at TIMESTAMP WITH TIME ZONE;")
                )
                await conn.execute(text("""
                    DO $$
                    BEGIN
                        IF EXISTS (
                            SELECT 1 FROM pg_constraint WHERE conname = 'chk_appointments_state'
                        ) THEN
                            ALTER TABLE appointments DROP CONSTRAINT chk_appointments_state;
                        END IF;
                        ALTER TABLE appointments ADD CONSTRAINT chk_appointments_state 
                            CHECK (state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', 'EMAIL_VERIFICATION_PENDING', 'READY_FOR_AVAILABILITY', 'SLOTS_SHOWN', 'SLOT_SELECTED', 'BOOKING_IN_PROGRESS', 'BOOKED', 'BOOKING_FAILED', 'CANCELLED'));
                    END $$;
                """))
            except Exception as appt_err:
                logger.warning(f"Notice ensuring appointments schema: {appt_err}")

            logger.info("Database schema verification and creation complete.")

        # 3. Seed default admin user if admin_users table is empty
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(AdminUserModel).limit(1))
            admin_user = result.scalar_one_or_none()
            if admin_user is None:
                new_admin = AdminUserModel(
                    username="admin",
                    email="admin@ivan.local",
                    hashed_password=hash_password("AdminPass@123"),
                    role="admin",
                    is_active=True
                )
                session.add(new_admin)
                await session.commit()
                logger.info("Default admin user created: admin / AdminPass@123")
            else:
                logger.info(f"Admin user already present: {admin_user.username}")

    except Exception as e:
        logger.exception(f"Error during automatic database initialization: {e}")
