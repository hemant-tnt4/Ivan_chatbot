"""Test actual retrieval with embeddings."""

import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

DATABASE_URL = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

async def test_retrieval():
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        embedding_service = get_embedding_service()
        retriever = Retriever(session, embedding_service)

        print("=" * 80)
        print("TEST 1: Nav Persona with KB filter (correct configuration)")
        print("=" * 80)
        query1 = RetrievalQuery(
            query_text="What services does Nav Thethi provide?",
            top_k=5,
            knowledge_base_filters=["Nav Persona"],
            scope=RetrievalScope(
                include_global=False,
                include_shared=False,
                include_persona=True,
                persona_id="nav"
            ),
            min_score=0.0  # No threshold for testing
        )
        result1 = await retriever.retrieve(query1)
        print(f"Total found: {result1.total_found}")
        print(f"Evidence count: {len(result1.evidence)}")
        for i, ev in enumerate(result1.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")
            print(f"     {ev.content[:100]}...")

        print("\n" + "=" * 80)
        print("TEST 2: Same query with source_type filter (current problematic config)")
        print("=" * 80)
        query2 = RetrievalQuery(
            query_text="What services does Nav Thethi provide?",
            top_k=5,
            knowledge_base_filters=None,  # No KB filter
            scope=RetrievalScope(
                include_global=True,
                include_shared=True,
                include_persona=True,
                persona_id="nav"
            ),
            source_type_filters=["FACTUAL", "FRAMEWORK"],
            min_score=0.0  # No threshold for testing
        )
        result2 = await retriever.retrieve(query2)
        print(f"Total found: {result2.total_found}")
        print(f"Evidence count: {len(result2.evidence)}")
        for i, ev in enumerate(result2.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")
            print(f"     {ev.content[:100]}...")

        print("\n" + "=" * 80)
        print("TEST 3: With 0.35 threshold (as in production)")
        print("=" * 80)
        query3 = RetrievalQuery(
            query_text="What services does Nav Thethi provide?",
            top_k=5,
            knowledge_base_filters=None,
            scope=RetrievalScope(
                include_global=True,
                include_shared=True,
                include_persona=True,
                persona_id="nav"
            ),
            source_type_filters=["FACTUAL", "FRAMEWORK"],
            min_score=0.35
        )
        result3 = await retriever.retrieve(query3)
        print(f"Total found: {result3.total_found}")
        print(f"Evidence count: {len(result3.evidence)}")
        for i, ev in enumerate(result3.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")

        print("\n" + "=" * 80)
        print("TEST 4: MATURITY Code query")
        print("=" * 80)
        query4 = RetrievalQuery(
            query_text="What is the MATURITY Code?",
            top_k=5,
            knowledge_base_filters=["Governance Framework"],
            scope=RetrievalScope(
                include_global=False,
                include_shared=True,
                include_persona=False,
                persona_id=None
            ),
            min_score=0.0
        )
        result4 = await retriever.retrieve(query4)
        print(f"Total found: {result4.total_found}")
        print(f"Evidence count: {len(result4.evidence)}")
        for i, ev in enumerate(result4.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")
            print(f"     {ev.content[:100]}...")

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(test_retrieval())
