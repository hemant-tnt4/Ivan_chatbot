"""
Test retrieval using the actual Retriever class from the app.
"""

import asyncio
from unittest.mock import AsyncMock

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


async def test_retrieval():
    """Test retrieval for specific queries using the actual Retriever."""
    from app.retrieval.retriever import Retriever

    # Test queries
    test_queries = [
        "What services does Nav Thethi provide?",
        "What is the MATURITY Code?",
    ]

    async with AsyncSessionLocal() as session:
        embedding_service = get_embedding_service()
        retriever = Retriever(session=session, embedding_service=embedding_service)

        for query_text in test_queries:
            print(f"\n{'='*80}")
            print(f"Query: {query_text}")
            print('='*80)

            # Run retrieval
            query = RetrievalQuery(
                query_text=query_text,
                top_k=5,
                knowledge_base="canonical_kb",
                scope=RetrievalScope(include_global=True, include_shared=True, include_persona=True, persona_id="nav"),
                min_score=0.0
            )

            result = await retriever.retrieve(query)

            print(f"\nRetrieved {len(result.evidence)} chunks:")

            for i, evidence in enumerate(result.evidence, 1):
                print(f"\n{i}. Document: {evidence.document_name}")
                print(f"   KB: {evidence.metadata.get('knowledge_base', 'Unknown')}")
                print(f"   Section: {evidence.section}")
                print(f"   Subsection: {evidence.subsection}")
                print(f"   Similarity: {evidence.similarity_score:.4f}")
                print(f"   Content preview: {evidence.content[:150]}...")

                # Check if this is Nav Profile
                if "Nav Thethi Profile" in evidence.document_name:
                    print(f"   >>> NAV PROFILE CHUNK <<<")


if __name__ == "__main__":
    asyncio.run(test_retrieval())
