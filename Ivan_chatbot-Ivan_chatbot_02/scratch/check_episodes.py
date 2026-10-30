import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

async def main():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        res = await session.execute(
            text("SELECT dc.id, d.name, dc.chunk_index, dc.content, dc.heading_path FROM document_chunks dc JOIN documents d ON dc.document_id = d.id WHERE d.name = 'Podcasts.md' AND (dc.content ILIKE '%Episode 27%' OR dc.content ILIKE '%Episode 16%')")
        )
        for r in res.fetchall():
            print(f"=== Chunk {r[2]} ({r[0]}) ===")
            print(f"Heading: {r[4]}")
            print(f"Content:\n{r[3]}\n{'-'*60}")


if __name__ == "__main__":
    asyncio.run(main())
