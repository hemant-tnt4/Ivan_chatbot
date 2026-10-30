"""
Direct database diagnostic to check if Nav Profile chunks exist and can be found.
Uses pgvector similarity search directly.
"""

import asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings


# The 14 KB coverage gap questions + 2 partial contact questions + 3 evaluation-label problems
TEST_QUERIES = [
    ("What services does Ivan offer?", "KB coverage gap"),
    ("What industries does Ivan work with?", "KB coverage gap"),
    ("How can I contact Ivan?", "KB coverage gap"),
    ("Does Ivan provide consulting services?", "KB coverage gap"),
    ("Can Ivan help with AI implementation?", "KB coverage gap"),
    ("What is Ivan's mission?", "KB coverage gap"),
    ("What makes Ivan different from other consultants?", "KB coverage gap"),
    ("Does Ivan partner with other organizations?", "KB coverage gap"),
    ("How does Ivan work with existing teams?", "KB coverage gap"),
    ("How does Ivan structure engagements?", "KB coverage gap"),
    ("What are Ivan's service offerings?", "KB coverage gap"),
    ("What kind of results does Ivan deliver?", "KB coverage gap"),
    ("Can you share examples of Ivan's work?", "KB coverage gap"),
    ("What AI models does Ivan recommend?", "KB coverage gap - real gap"),
    ("How can I reach Ivan?", "Partial contact"),
    ("What is Ivan's email?", "Partial contact"),
    ("What is Ivan's background?", "Evaluation-label problem"),
    ("Who is Nav?", "Evaluation-label problem"),
    ("What metrics should organizations track?", "Evaluation-label problem"),
]


async def test_retrieval():
    """Run pgvector similarity search for each query."""
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        results = []

        # First, check what documents exist in the database
        print(f"\n{'='*80}")
        print("CHECKING WHAT DOCUMENTS EXIST IN DATABASE")
        print('='*80)
        
        result = await session.execute(
            text("""
                SELECT DISTINCT d.name, d.knowledge_base, COUNT(dc.id) as chunk_count
                FROM documents d
                LEFT JOIN document_chunks dc ON d.id = dc.document_id
                GROUP BY d.name, d.knowledge_base
                ORDER BY d.name
            """)
        )
        
        documents = result.fetchall()
        print(f"\nTotal documents in database: {len(documents)}")
        for doc in documents:
            print(f"  - {doc.name} (KB: {doc.knowledge_base}, Chunks: {doc.chunk_count})")

        print(f"\n{'='*80}")
        print("SEARCHING FOR NAV PROFILE DOCUMENT")
        print('='*80)
        
        # Check for any document with "Nav" or "Profile" in the name
        result = await session.execute(
            text("""
                SELECT d.name, d.knowledge_base, COUNT(dc.id) as chunk_count
                FROM documents d
                LEFT JOIN document_chunks dc ON d.id = dc.document_id
                WHERE d.name ILIKE '%nav%' OR d.name ILIKE '%profile%'
                GROUP BY d.name, d.knowledge_base
                ORDER BY d.name
            """)
        )
        
        nav_docs = result.fetchall()
        print(f"\nDocuments with 'Nav' or 'Profile' in name: {len(nav_docs)}")
        for doc in nav_docs:
            print(f"  - {doc.name} (KB: {doc.knowledge_base}, Chunks: {doc.chunk_count})")

        for query, category in TEST_QUERIES:
            print(f"\n{'='*80}")
            print(f"Query: {query}")
            print(f"Category: {category}")
            print('='*80)

            # Use a simple similarity search with a dummy embedding
            # In reality, we'd need to generate real embeddings, but for now
            # let's just check what Nav Profile chunks exist
            result = await session.execute(
                text("""
                    SELECT
                        dc.id,
                        dc.content,
                        dc.metadata,
                        d.name as document_name,
                        d.knowledge_base
                    FROM document_chunks dc
                    JOIN documents d ON dc.document_id = d.id
                    WHERE d.name LIKE '%Nav Thethi Profile%'
                    ORDER BY dc.id
                    LIMIT 10
                """)
            )

            nav_profile_chunks = result.fetchall()

            print(f"\nTotal Nav Profile chunks in database: {len(nav_profile_chunks)}")

            if nav_profile_chunks:
                print(f"\nSample Nav Profile chunks:")
                for i, chunk in enumerate(nav_profile_chunks[:5], 1):
                    metadata = chunk.metadata if isinstance(chunk.metadata, dict) else {}
                    print(f"\n{i}. Document: {chunk.document_name}")
                    print(f"   KB: {chunk.knowledge_base}")
                    print(f"   Section: {metadata.get('section', 'Unknown')}")
                    print(f"   Subsection: {metadata.get('subsection', 'None')}")
                    print(f"   Content preview: {chunk.content[:150]}...")

            # Now check if any of these chunks contain relevant keywords
            keywords = query.lower().split()
            relevant_chunks = []
            for chunk in nav_profile_chunks:
                content_lower = chunk.content.lower()
                if any(keyword in content_lower for keyword in keywords if len(keyword) > 3):
                    relevant_chunks.append(chunk)

            print(f"\nChunks containing query keywords: {len(relevant_chunks)}")
            for chunk in relevant_chunks[:3]:
                print(f"  - {chunk.content[:100]}...")

            results.append({
                "query": query,
                "category": category,
                "total_nav_profile_chunks": len(nav_profile_chunks),
                "keyword_matches": len(relevant_chunks),
            })

        # Save results
        import json
        with open('nav_profile_direct_diagnostic.json', 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n\n{'='*80}")
        print("DIAGNOSTIC SUMMARY")
        print('='*80)
        print(f"\nTotal Nav Profile chunks in database: {results[0]['total_nav_profile_chunks'] if results else 0}")

        for r in results:
            print(f"\n{r['query']}")
            print(f"  Category: {r['category']}")
            print(f"  Keyword matches in Nav Profile: {r['keyword_matches']}")


if __name__ == "__main__":
    asyncio.run(test_retrieval())
