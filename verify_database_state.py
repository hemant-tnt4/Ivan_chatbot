"""
Verify the actual database state and configuration.
"""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings


async def verify_database():
    """Verify database connection and counts."""
    print(f"Database URL: {settings.DATABASE_URL}")
    print(f"Postgres Host: {settings.POSTGRES_HOST}")
    print(f"Postgres Port: {settings.POSTGRES_PORT}")
    print(f"Postgres DB: {settings.POSTGRES_DB}")
    print(f"Postgres User: {settings.POSTGRES_USER}")
    
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Check if we can connect
        result = await session.execute(text("SELECT 1"))
        print("\n[OK] Database connection successful")


        # Check document count
        result = await session.execute(text("SELECT COUNT(*) FROM documents"))
        doc_count = result.scalar()
        print(f"\nDocument count: {doc_count}")

        # Check chunk count
        result = await session.execute(text("SELECT COUNT(*) FROM document_chunks"))
        chunk_count = result.scalar()
        print(f"Chunk count: {chunk_count}")

        # List documents
        result = await session.execute(
            text("""
                SELECT name, knowledge_base, COUNT(dc.id) as chunk_count
                FROM documents d
                LEFT JOIN document_chunks dc ON d.id = dc.document_id
                GROUP BY d.name, d.knowledge_base
                ORDER BY d.name
            """)
        )
        documents = result.fetchall()
        print(f"\nDocuments in database:")
        for doc in documents:
            print(f"  - {doc.name} (KB: {doc.knowledge_base}, Chunks: {doc.chunk_count})")

        # Check for Nav Profile specifically
        result = await session.execute(
            text("""
                SELECT COUNT(*)
                FROM documents d
                WHERE d.name ILIKE '%nav%' OR d.name ILIKE '%profile%'
            """)
        )
        nav_count = result.scalar()
        print(f"\nDocuments with 'Nav' or 'Profile' in name: {nav_count}")


if __name__ == "__main__":
    asyncio.run(verify_database())
