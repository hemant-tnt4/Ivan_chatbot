import sys
import os
sys.path.insert(0, os.path.abspath("."))
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.retrieval.retriever import Retriever

async def main():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        retriever = Retriever(session=session, embedding_service=None)

        # Test latest blog
        b_queries = [
            "What is Nav's most recent blog?",
            "most recent blogs",
            "Summarize the latest blog.",
            "give me the direct link to the latest blog"
        ]
        for q in b_queries:
            ev = await retriever._lookup_latest_blog(q)
            title = ev.metadata.get("title") if ev else None
            date = ev.metadata.get("publication_date") if ev else None
            url = ev.metadata.get("canonical_url") if ev else None
            print(f"Blog Query: '{q}'\n  -> Title: {title}\n  -> Date: {date}\n  -> URL: {url}\n")

        # Test latest column
        c_queries = [
            "What is Nav's most recent column?",
            "most recent columns",
            "Give me the direct link to the latest column.",
            "summarize the latest column"
        ]
        for q in c_queries:
            ev = await retriever._lookup_latest_column(q)
            title = ev.metadata.get("title") if ev else None
            date = ev.metadata.get("publication_date") if ev else None
            url = ev.metadata.get("canonical_url") if ev else None
            print(f"Column Query: '{q}'\n  -> Title: {title}\n  -> Date: {date}\n  -> URL: {url}\n")

        # Test latest podcast
        p_queries = [
            "What is Nav's latest podcast?",
            "Who is the latest guest?"
        ]
        for q in p_queries:
            ev = await retriever._lookup_latest_episode(q)
            num = ev.metadata.get("episode_number") if ev else None
            guest = ev.metadata.get("guest_name") if ev else None
            date = ev.metadata.get("publication_date") if ev else None
            print(f"Podcast Query: '{q}'\n  -> Ep: {num}, Guest: {guest}, Date: {date}\n")

if __name__ == "__main__":
    asyncio.run(main())
