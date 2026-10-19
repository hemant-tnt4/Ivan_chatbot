import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.intelligence.kb_router import KBRouter
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.db.repositories.documents import DocumentRepository

async def test():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    queries = [
        "What is the latest episode of The Nav Thethi Show?",
        "Who is the latest guest?",
        "Tell me about Episode 27 of The Nav Thethi Show.",
        "Who was the guest in Episode 27?",
        "Episode 16.",
        "What did the guest discuss in Episode 16?",
        "What is Nav's latest blog post?",
        "What was the Rhona Bradshaw podcast about?"
    ]

    async with async_session() as session:
        embedding_service = get_embedding_service()
        retriever = Retriever(session, embedding_service)
        router = KBRouter()
        doc_repo = DocumentRepository(session)
        available_kbs = await doc_repo.list_knowledge_bases()

        print(f"Available KBs: {available_kbs}")

        for q in queries:
            print("=" * 80)
            print(f"QUERY: {q}")
            
            # Infer topics directly
            inferred = router._infer_topics_from_query(q)
            print(f"Inferred topics: {[t.value for t in inferred]}")
            
            # Simulate route
            from app.intelligence.schemas import IntentResult, IntentType
            intent = IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=q,
                topics=[t.value for t in inferred],
                confidence=0.85
            )
            routing = router.route(intent, available_knowledge_bases=available_kbs)
            print(f"KB Filters: {routing.knowledge_base_filters}")
            print(f"Source Types: {routing.source_types}")
            
            ret_query = router.to_retrieval_query(routing, q, top_k=5, min_score=settings.RETRIEVAL_MIN_SIMILARITY_SCORE)
            print(f"Retrieval Query scopes: global={ret_query.scope.include_global}, shared={ret_query.scope.include_shared}, persona={ret_query.scope.include_persona}")
            print(f"Retrieval Query KBs: {ret_query.knowledge_base_filters}")
            print(f"Retrieval Query Source Types: {ret_query.source_type_filters}")
            
            res = await retriever.retrieve(ret_query)
            print(f"Total found: {res.total_found}")
            for i, ev in enumerate(res.evidence[:5], 1):
                print(f"  {i}. Doc: {ev.document_name} (score: {ev.similarity_score:.4f})")
                print(f"     Heading: {ev.heading_path}")
                print(f"     Snippet: {ev.content[:150]}...")

if __name__ == "__main__":
    asyncio.run(test())
