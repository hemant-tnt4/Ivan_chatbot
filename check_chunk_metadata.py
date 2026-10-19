"""
Check if chunk metadata is stored correctly in the database.
"""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings


async def check_metadata():
    """Check chunk metadata."""
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Check Nav Profile chunks with metadata
        result = await session.execute(
            text("""
                SELECT
                    dc.id,
                    dc.content,
                    dc.heading_path,
                    dc.section,
                    dc.subsection,
                    dc.chunk_metadata,
                    d.name as document_name,
                    d.knowledge_base
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                WHERE d.name = 'Nav Thethi Profile.md'
                LIMIT 5
            """)
        )

        chunks = result.fetchall()
        print(f"\nNav Thethi Profile.md chunks (first 5):")
        for i, chunk in enumerate(chunks, 1):
            print(f"\n{i}. Document: {chunk.document_name}")
            print(f"   KB: {chunk.knowledge_base}")
            print(f"   Section: {chunk.section}")
            print(f"   Subsection: {chunk.subsection}")
            print(f"   Heading Path: {chunk.heading_path}")
            print(f"   Metadata: {chunk.chunk_metadata}")
            print(f"   Content preview: {chunk.content[:100]}...")

        # Check Maturity Code chunks
        result = await session.execute(
            text("""
                SELECT
                    dc.id,
                    dc.content,
                    dc.heading_path,
                    dc.section,
                    dc.subsection,
                    dc.chunk_metadata,
                    d.name as document_name,
                    d.knowledge_base
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                WHERE d.name = 'Maturity Code & AI Strategy Governance.md'
                LIMIT 5
            """)
        )

        chunks = result.fetchall()
        print(f"\n\nMaturity Code & AI Strategy Governance.md chunks (first 5):")
        for i, chunk in enumerate(chunks, 1):
            print(f"\n{i}. Document: {chunk.document_name}")
            print(f"   KB: {chunk.knowledge_base}")
            print(f"   Section: {chunk.section}")
            print(f"   Subsection: {chunk.subsection}")
            print(f"   Heading Path: {chunk.heading_path}")
            print(f"   Metadata: {chunk.chunk_metadata}")
            print(f"   Content preview: {chunk.content[:100]}...")


if __name__ == "__main__":
    asyncio.run(check_metadata())
