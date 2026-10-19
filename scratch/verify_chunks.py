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
        # Check columns
        res = await session.execute(text("""
            SELECT id, metadata->>'title', metadata->>'content_kind', metadata->>'publication_date', metadata->>'canonical_url'
            FROM document_chunks
            WHERE metadata->>'content_kind' = 'column' OR metadata->>'canonical_url' LIKE '%/columns/%'
            ORDER BY metadata->>'publication_date' DESC NULLS LAST
        """))
        rows = res.fetchall()
        print(f"Total column chunks: {len(rows)}")
        for r in rows[:6]:
            print(f"Date: {r[3]} | Kind: {r[2]} | Title: {r[1]} | URL: {r[4]}")

        # Check blogs
        res = await session.execute(text("""
            SELECT id, metadata->>'title', metadata->>'content_kind', metadata->>'publication_date', metadata->>'canonical_url'
            FROM document_chunks
            WHERE metadata->>'content_kind' = 'blog_post' OR metadata->>'canonical_url' LIKE '%/blog/%'
            ORDER BY metadata->>'publication_date' DESC NULLS LAST
        """))
        rows = res.fetchall()
        print(f"\nTotal blog chunks: {len(rows)}")
        for r in rows[:6]:
            print(f"Date: {r[3]} | Kind: {r[2]} | Title: {r[1]} | URL: {r[4]}")

if __name__ == "__main__":
    asyncio.run(main())
