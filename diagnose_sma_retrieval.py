import asyncio
import sys
from pathlib import Path

from sqlalchemy import text
from app.db.session import AsyncSessionLocal
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


async def diagnose_sma_retrieval():
    """Diagnose why SMA scoring information is not being retrieved."""

    question = "Okay, tell me how the SMA score is calculated."

    print("=" * 80)
    print("SMA RETRIEVAL DIAGNOSTIC")
    print("=" * 80)

    async with AsyncSessionLocal() as db:
        # 1. Check if TNT4 Company document exists
        print("\n1. Checking for TNT4 Company document...")
        result = await db.execute(
            text("SELECT id, name, knowledge_base, scope_type FROM documents WHERE name = :name"),
            {"name": "TNT4 Company.md"}
        )
        doc = result.fetchone()

        if doc:
            print(f"   ✓ Document found: ID={doc[0]}, Name={doc[1]}, KB={doc[2]}, Scope={doc[3]}")
        else:
            print("   ✗ Document NOT found in database")
            return

        # 2. Search for chunks containing "scoring" from TNT4 Company
        print("\n2. Searching for chunks with 'scoring' from TNT4 Company...")
        doc_id = doc[0]
        result = await db.execute(
            text("""
                SELECT dc.id, dc.content, d.knowledge_base, d.scope_type, dc.scope_type as chunk_scope
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                WHERE dc.document_id = :doc_id
                AND dc.content ILIKE '%scoring%'
                LIMIT 5
            """),
            {"doc_id": doc_id}
        )
        chunks = result.fetchall()

        if chunks:
            print(f"   ✓ Found {len(chunks)} chunks with 'scoring':")
            for chunk in chunks:
                print(f"      - Chunk ID: {chunk[0]}")
                print(f"        Doc KB: {chunk[2]}, Doc Scope: {chunk[3]}, Chunk Scope: {chunk[4]}")
                print(f"        Text preview: {chunk[1][:100]}...")
        else:
            print("   ✗ No chunks with 'scoring' found")
            # Let's check total chunks for this document
            result = await db.execute(
                text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :doc_id"),
                {"doc_id": doc_id}
            )
            count = result.scalar()
            print(f"   Total chunks in document: {count}")

        # 3. Search for the specific scoring formula
        print("\n3. Searching for scoring formula...")
        result = await db.execute(
            text("""
                SELECT id, content
                FROM document_chunks
                WHERE document_id = :doc_id
                AND content ILIKE '%Overall Maturity Score%'
            """),
            {"doc_id": doc_id}
        )
        formula_chunks = result.fetchall()

        if formula_chunks:
            print(f"   ✓ Found {len(formula_chunks)} chunks with 'Overall Maturity Score':")
            for chunk in formula_chunks:
                print(f"      - Chunk ID: {chunk[0]}")
                print(f"        Text: {chunk[1][:200]}...")
        else:
            print("   ✗ No chunks with 'Overall Maturity Score' found")

        # 4. Check if chunks have embeddings
        print("\n4. Checking if chunks have embeddings...")
        result = await db.execute(
            text("""
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END) as with_embedding
                FROM document_chunks
                WHERE document_id = :doc_id
            """),
            {"doc_id": doc_id}
        )
        row = result.fetchone()
        print(f"   Total chunks: {row[0]}")
        print(f"   With embeddings: {row[1]}")
        print(f"   Missing embeddings: {row[0] - row[1]}")

        # 5. Check chunk metadata
        print("\n5. Checking chunk metadata...")
        result = await db.execute(
            text("""
                SELECT dc.id, d.knowledge_base, d.scope_type, dc.scope_type as chunk_scope, dc.metadata
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                WHERE dc.document_id = :doc_id
                LIMIT 3
            """),
            {"doc_id": doc_id}
        )
        chunk_metas = result.fetchall()
        print(f"   Sample chunk metadata:")
        for cm in chunk_metas:
            print(f"      Chunk {cm[0]}: Doc KB={cm[1]}, Doc Scope={cm[2]}, Chunk Scope={cm[3]}")
            print(f"      Chunk metadata: {cm[4]}")

        # 5. Test retrieval with the actual question
        print("\n5. Testing retrieval with actual question...")
        print(f"   Question: '{question}'")

        embedding_service = get_embedding_service()
        retriever = Retriever(session=db, embedding_service=embedding_service)

        # Test retrieval with different configurations
        print("\n   a) Retrieval with NO filters (global scope):")
        query = RetrievalQuery(
            query_text=question,
            top_k=10,
            min_score=0.0,  # No threshold
            scope=RetrievalScope(include_global=True, include_shared=False, include_persona=False),
            knowledge_base_filters=None,
            source_type_filters=None,
            rerank=False
        )
        result = await retriever.retrieve(query)
        print(f"      Retrieved {len(result.evidence)} chunks")
        for i, r in enumerate(result.evidence[:5]):
            print(f"         {i+1}. Score: {r.similarity_score:.4f}, Doc: {r.document_name}")
            print(f"            Text: {r.content[:100]}...")

        print("\n   b) Retrieval with SMAF Framework filter (shared scope):")
        query = RetrievalQuery(
            query_text=question,
            top_k=10,
            min_score=0.0,
            scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
            knowledge_base_filters=["SMAF Framework"],
            source_type_filters=None,
            rerank=False
        )
        result = await retriever.retrieve(query)
        print(f"      Retrieved {len(result.evidence)} chunks")
        for i, r in enumerate(result.evidence[:5]):
            print(f"         {i+1}. Score: {r.similarity_score:.4f}, Doc: {r.document_name}")
            print(f"            Text: {r.content[:100]}...")

        print("\n   c) Retrieval with nav knowledge base (shared scope):")
        query = RetrievalQuery(
            query_text=question,
            top_k=10,
            min_score=0.0,
            scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
            knowledge_base_filters=["nav"],
            source_type_filters=None,
            rerank=False
        )
        result = await retriever.retrieve(query)
        print(f"      Retrieved {len(result.evidence)} chunks")
        for i, r in enumerate(result.evidence[:5]):
            print(f"         {i+1}. Score: {r.similarity_score:.4f}, Doc: {r.document_name}")
            print(f"            Text: {r.content[:100]}...")

        print("\n   d) Retrieval with Company knowledge base (shared scope):")
        query = RetrievalQuery(
            query_text=question,
            top_k=10,
            min_score=0.0,
            scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
            knowledge_base_filters=["Company"],
            source_type_filters=None,
            rerank=False
        )
        result = await retriever.retrieve(query)
        print(f"      Retrieved {len(result.evidence)} chunks")
        for i, r in enumerate(result.evidence[:5]):
            print(f"         {i+1}. Score: {r.similarity_score:.4f}, Doc: {r.document_name}")
            print(f"            Text: {r.content[:100]}...")

        print("\n   e) Retrieval with both SMAF Framework AND Company (shared scope):")
        query = RetrievalQuery(
            query_text=question,
            top_k=10,
            min_score=0.0,
            scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
            knowledge_base_filters=["SMAF Framework", "Company"],
            source_type_filters=None,
            rerank=False
        )
        result = await retriever.retrieve(query)
        print(f"      Retrieved {len(result.evidence)} chunks")
        for i, r in enumerate(result.evidence[:5]):
            print(f"         {i+1}. Score: {r.similarity_score:.4f}, Doc: {r.document_name}")
            print(f"            Text: {r.content[:100]}...")

        # 6. Check what the router selected
        print("\n6. Checking router selection logic...")
        print("   The API response showed:")
        print("   - knowledge_bases: ['nav']")
        print("   - knowledge_base_filters: ['SMAF Framework']")
        print("   - This suggests the router is mixing nav KB with SMAF Framework filter")

        # 7. Check if TNT4 Company has the right metadata
        print("\n7. Checking TNT4 Company metadata...")
        # Already retrieved above, just print it
        if doc:
            print(f"   Knowledge base: {doc[2]}")
            print(f"   Scope type: {doc[3]}")
            # Check metadata for filters
            result = await db.execute(
                text("SELECT metadata FROM documents WHERE id = :doc_id"),
                {"doc_id": doc[0]}
            )
            metadata = result.fetchone()
            if metadata:
                print(f"   Document metadata: {metadata[0]}")

    print("\n" + "=" * 80)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(diagnose_sma_retrieval())
