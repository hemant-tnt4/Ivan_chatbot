"""
Test retrieval after successful ingestion.
"""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


async def test_retrieval():
    """Test retrieval for specific queries."""
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Get embedding service
    embedding_service = get_embedding_service()

    # Test queries
    test_queries = [
        "What services does Nav Thethi provide?",
        "What is the MATURITY Code?",
    ]

    async with async_session() as session:
        for query_text in test_queries:
            print(f"\n{'='*80}")
            print(f"Query: {query_text}")
            print('='*80)

            # Generate query embedding
            query_embedding = await embedding_service.embed_text(query_text)
            print(f"Query embedding dimension: {len(query_embedding)}")

            # Run pgvector similarity search
            result = await session.execute(
                text("""
                    SELECT
                        dc.id,
                        dc.content,
                        dc.heading_path,
                        dc.section,
                        dc.subsection,
                        d.name as document_name,
                        d.knowledge_base,
                        1 - (dc.embedding <=> :embedding::vector) as similarity_score
                    FROM document_chunks dc
                    JOIN documents d ON dc.document_id = d.id
                    ORDER BY dc.embedding <=> :embedding::vector
                    LIMIT 5
                """),
                {"embedding": query_embedding}
            )

            chunks = result.fetchall()
            print(f"\nRetrieved {len(chunks)} chunks:")

            for i, chunk in enumerate(chunks, 1):
                print(f"\n{i}. Document: {chunk.document_name}")
                print(f"   KB: {chunk.knowledge_base}")
                print(f"   Section: {chunk.section or 'None'}")
                print(f"   Subsection: {chunk.subsection or 'None'}")
                print(f"   Similarity: {chunk.similarity_score:.4f}")
                print(f"   Content preview: {chunk.content[:150]}...")

                # Check if this is Nav Profile
                if "Nav Thethi Profile" in chunk.document_name:
                    print(f"   >>> NAV PROFILE CHUNK <<<")


if __name__ == "__main__":
    asyncio.run(test_retrieval())
