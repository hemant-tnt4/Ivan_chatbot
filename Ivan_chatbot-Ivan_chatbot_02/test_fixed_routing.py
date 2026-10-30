"""Test the fixed routing behavior end-to-end."""

import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType

DATABASE_URL = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

async def test_fixed_routing():
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        embedding_service = get_embedding_service()
        retriever = Retriever(session, embedding_service)
        router = KBRouter()

        available_knowledge_bases = [
            "Nav Persona",
            "Governance Framework",
            "SMAF Framework",
            "Company",
            "Digital Transformation",
            "Media",
            "Podcasts",
            "Website Export",
            "Global Rules"
        ]

        print("=" * 80)
        print("TEST 1: Fallback mode with persona scope (the bug scenario)")
        print("=" * 80)
        intent = IntentResult(
            query="What services does Nav Thethi provide?",
            intent_type=IntentType.UNKNOWN,
            topics=[],
            selected_knowledge_bases=[],
            confidence=0.4,
            requires_knowledge=True
        )

        routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)
        print(f"Routing Decision:")
        print(f"  knowledge_base_filters: {routing.knowledge_base_filters}")
        print(f"  persona_id: {routing.persona_id}")
        print(f"  source_types: {routing.source_types}")

        retrieval_query = router.to_retrieval_query(routing, "What services does Nav Thethi provide?")
        print(f"\nRetrieval Query:")
        print(f"  knowledge_base_filters: {retrieval_query.knowledge_base_filters}")
        print(f"  source_type_filters: {retrieval_query.source_type_filters}")
        print(f"  scope: global={retrieval_query.scope.include_global}, shared={retrieval_query.scope.include_shared}, persona={retrieval_query.scope.include_persona}")

        result = await retriever.retrieve(retrieval_query)
        print(f"\nRetrieval Result:")
        print(f"  Total found: {result.total_found}")
        print(f"  Evidence count: {len(result.evidence)}")
        for i, ev in enumerate(result.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")

        print("\n" + "=" * 80)
        print("TEST 2: MATURITY Code query")
        print("=" * 80)
        intent2 = IntentResult(
            query="What is the MATURITY Code?",
            intent_type=IntentType.UNKNOWN,
            topics=[],
            selected_knowledge_bases=[],
            confidence=0.4,
            requires_knowledge=True
        )

        routing2 = router.route(intent2, available_knowledge_bases=available_knowledge_bases)
        print(f"Routing Decision:")
        print(f"  knowledge_base_filters: {routing2.knowledge_base_filters}")
        print(f"  persona_id: {routing2.persona_id}")
        print(f"  source_types: {routing2.source_types}")

        retrieval_query2 = router.to_retrieval_query(routing2, "What is the MATURITY Code?")
        result2 = await retriever.retrieve(retrieval_query2)
        print(f"\nRetrieval Result:")
        print(f"  Total found: {result2.total_found}")
        print(f"  Evidence count: {len(result2.evidence)}")
        for i, ev in enumerate(result2.evidence[:5], 1):
            print(f"  {i}. {ev.document_name} (similarity: {ev.similarity_score:.4f})")

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(test_fixed_routing())
