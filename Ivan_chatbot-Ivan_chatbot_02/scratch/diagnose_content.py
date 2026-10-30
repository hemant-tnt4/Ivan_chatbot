import sys
import os
sys.path.insert(0, os.path.abspath("."))
import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

async def main():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        res = await session.execute(text("""
            SELECT DISTINCT metadata->>'content_kind' as kind, count(*) 
            FROM document_chunks 
            GROUP BY metadata->>'content_kind'
        """))
        print("Content kinds in DB:")
        for r in res.fetchall():
            print(r)

        res = await session.execute(text("""
            SELECT id, metadata->>'title', metadata->>'content_kind', metadata->>'publication_date', metadata->>'canonical_url', heading_path, content
            FROM document_chunks
            WHERE metadata->>'title' ILIKE '%Beyond Transformation Theater%'
        """))
        for r in res.fetchall():
            print("ID:", r[0])
            print("Title:", r[1])
            print("Kind:", r[2])
            print("Date:", r[3])
            print("URL:", r[4])
            print("Heading:", r[5])
            print("Content sample:\n", r[6][:400])
            print("-" * 60)

if __name__ == "__main__":
    asyncio.run(main())
