import asyncio
import sys
sys.path.insert(0, ".")
import os
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db")
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from app.core.config import settings
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from app.retrieval.embeddings import get_embedding_service


async def main():
    engine = create_async_engine(settings.DATABASE_URL, poolclass=None)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        retriever = Retriever(session, get_embedding_service())
        for question in [
            "Can you provide me a list of guests who appeared on Nav's podcast?",
            "List all podcast guests.",
            "Who has Nav interviewed?",
            "Who has been a guest on Cracking the Maturity Code?",
        ]:
            q = RetrievalQuery(query_text=question, top_k=6)
            try:
                result = await retriever.retrieve(q)
            except Exception as e:
                print(repr(question), "-> ERROR", type(e).__name__, e)
                continue
            print("=" * 80)
            print("Q:", question)
            print("total_found:", result.total_found, "| chunks:", len(result.evidence))
            for ev in result.evidence[:3]:
                print(f"- rank doc={ev.document_name!r} kind={ev.metadata.get('content_kind')} "
                      f"guests={ev.metadata.get('guest_counts')} score={ev.similarity_score}")
                if ev.metadata.get("content_kind") == "podcast_guest_roster":
                    print("\n".join(ev.content.splitlines()[:40]))
    await engine.dispose()


asyncio.run(main())
