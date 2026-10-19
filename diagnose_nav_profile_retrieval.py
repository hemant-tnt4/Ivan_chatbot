"""
Diagnostic script to investigate why Nav Profile information isn't being retrieved/used.
Runs actual retrieval for the 16 questions previously classified as KB coverage gaps.
"""

import asyncio
import json
from uuid import uuid4

from app.retrieval.retriever import Retriever
from app.core.config import settings


# The 14 KB coverage gap questions + 2 partial contact questions
TEST_QUERIES = [
    "What services does Ivan offer?",
    "What industries does Ivan work with?",
    "How can I contact Ivan?",
    "Does Ivan provide consulting services?",
    "Can Ivan help with AI implementation?",
    "What is Ivan's mission?",
    "What makes Ivan different from other consultants?",
    "Does Ivan partner with other organizations?",
    "How does Ivan work with existing teams?",
    "How does Ivan structure engagements?",
    "What are Ivan's service offerings?",
    "What kind of results does Ivan deliver?",
    "Can you share examples of Ivan's work?",
    "What AI models does Ivan recommend?",  # This is a real gap - KB is model-agnostic
    "How can I reach Ivan?",
    "What is Ivan's email?",
    # Also test the 3 evaluation-label problems
    "What is Ivan's background?",
    "Who is Nav?",
    "What metrics should organizations track?",
]


async def test_retrieval():
    """Run retrieval for each query and analyze results."""
    retriever = Retriever(settings)

    results = []

    for query in TEST_QUERIES:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)

        # Run retrieval
        retrieved = await retriever.retrieve(
            query=query,
            top_k=5,
            knowledge_base="canonical_kb",
            min_score=0.0,  # Get all results to see what's available
        )

        print(f"\nRetrieved {len(retrieved)} chunks:")
        for i, chunk in enumerate(retrieved, 1):
            print(f"\n{i}. Document: {chunk.metadata.get('document_name', 'Unknown')}")
            print(f"   Section: {chunk.metadata.get('section', 'Unknown')}")
            print(f"   Subsection: {chunk.metadata.get('subsection', 'None')}")
            print(f"   Score: {chunk.score:.4f}")
            print(f"   Content preview: {chunk.content[:150]}...")

            # Check if this is from Nav Thethi Profile
            if "Nav Thethi Profile" in chunk.metadata.get('document_name', ''):
                print(f"   >>> NAV PROFILE CHUNK DETECTED <<<")

        # Check if Nav Profile is in results
        nav_profile_chunks = [c for c in retrieved if "Nav Thethi Profile" in c.metadata.get('document_name', '')]
        if nav_profile_chunks:
            print(f"\n>>> Nav Profile retrieved: {len(nav_profile_chunks)} chunks <<<")
        else:
            print(f"\n>>> Nav Profile NOT retrieved <<<")

        results.append({
            "query": query,
            "total_retrieved": len(retrieved),
            "nav_profile_count": len(nav_profile_chunks),
            "nav_profile_retrieved": len(nav_profile_chunks) > 0,
            "top_chunks": [
                {
                    "document": c.metadata.get('document_name', 'Unknown'),
                    "section": c.metadata.get('section', 'Unknown'),
                    "subsection": c.metadata.get('subsection', 'None'),
                    "score": c.score,
                    "content_preview": c.content[:150],
                }
                for c in retrieved[:5]
            ]
        })

    # Save results
    with open('nav_profile_retrieval_diagnostic.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n\n{'='*80}")
    print("DIAGNOSTIC SUMMARY")
    print('='*80)
    nav_profile_queries = [r for r in results if r['nav_profile_retrieved']]
    non_nav_profile_queries = [r for r in results if not r['nav_profile_retrieved']]

    print(f"\nQueries where Nav Profile was retrieved: {len(nav_profile_queries)}/{len(results)}")
    for r in nav_profile_queries:
        print(f"  - {r['query']} ({r['nav_profile_count']} chunks)")

    print(f"\nQueries where Nav Profile was NOT retrieved: {len(non_nav_profile_queries)}/{len(results)}")
    for r in non_nav_profile_queries:
        print(f"  - {r['query']}")
        if r['top_chunks']:
            print(f"    Top document: {r['top_chunks'][0]['document']} (score: {r['top_chunks'][0]['score']:.4f})")


if __name__ == "__main__":
    asyncio.run(test_retrieval())
