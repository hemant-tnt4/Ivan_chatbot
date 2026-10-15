import asyncio
import sys
from sqlalchemy import text, select
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.models import DocumentModel, DocumentChunkModel
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

async def main():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        print("=" * 80)
        print("STEP 1: INSPECT DATABASE DOCUMENTS & CHUNKS")
        print("=" * 80)
        
        # 1. Document count
        res = await session.execute(text("SELECT COUNT(*) FROM documents"))
        print(f"Total documents: {res.scalar()}")

        # 2. Chunk count
        res = await session.execute(text("SELECT COUNT(*) FROM document_chunks"))
        print(f"Total chunks: {res.scalar()}")

        # 3. List all documents with details
        res = await session.execute(text("""
            SELECT id, name, knowledge_base, scope_type, persona_id, source_type 
            FROM documents 
            ORDER BY name
        """))
        docs = res.fetchall()
        print(f"\nDocuments ({len(docs)}):")
        for d in docs:
            print(f"  ID: {d[0]} | Name: {d[1]} | KB: '{d[2]}' | Scope: '{d[3]}' | Persona: '{d[4]}' | SourceType: '{d[5]}'")

        # 4. Check distinct source_type and scope_type in document_chunks
        res = await session.execute(text("""
            SELECT DISTINCT source_type, scope_type, persona_id, count(*)
            FROM document_chunks
            GROUP BY source_type, scope_type, persona_id
        """))
        print("\nDistinct chunk metadata distributions:")
        for r in res.fetchall():
            print(f"  source_type='{r[0]}', scope_type='{r[1]}', persona_id='{r[2]}' -> count={r[3]}")

        # 5. Check sample chunks from Nav Thethi Profile.md
        res = await session.execute(text("""
            SELECT dc.id, dc.document_id, dc.chunk_index, dc.source_type, dc.scope_type, dc.persona_id, d.name, d.knowledge_base,
                   (dc.embedding IS NOT NULL) as has_emb,
                   array_length(string_to_array(trim(both '[]' from dc.embedding::text), ','), 1) as emb_dim
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.name = 'Nav Thethi Profile.md'
            LIMIT 3
        """))
        print("\nNav Thethi Profile.md chunk samples:")
        for r in res.fetchall():
            print(f"  ChunkID: {r[0]} | Doc: {r[6]} | KB: '{r[7]}' | src_type: '{r[3]}' | scope: '{r[4]}' | persona: '{r[5]}' | has_emb: {r[8]} | dim: {r[9]}")

        print("\n" + "=" * 80)
        print("STEP 2: REPRODUCE EXACT RETRIEVAL FOR 'Who is nav ?'")
        print("=" * 80)
        
        embedding_service = get_embedding_service()
        retriever = Retriever(session, embedding_service)

        # Test A: Exact filters from the failing request:
        # scope: persona=True, persona_id="nav", shared=False, global=False
        # knowledge_base_filters: ["Nav Persona"]
        # source_type_filters: ["SPECIAL_CONTEXT", "FACTUAL", "BEHAVIOR", "REASONING"]
        # min_score: 0.35
        q_exact = RetrievalQuery(
            query_text="Who is nav ?",
            top_k=5,
            scope=RetrievalScope(
                include_global=False,
                include_shared=False,
                include_persona=True,
                persona_id="nav"
            ),
            knowledge_base_filters=["Nav Persona"],
            source_type_filters=["SPECIAL_CONTEXT", "FACTUAL", "BEHAVIOR", "REASONING"],
            min_score=0.35
        )

        res_exact = await retriever.retrieve(q_exact)
        print(f"\nTest A (Exact filters): Found {res_exact.total_found} chunks")
        for e in res_exact.evidence:
            print(f"  [{e.similarity_score:.4f}] {e.document_name} | src: {e.source_type} | scope: {e.scope_type} | persona: {e.persona_id}")

        # Test B: Exact filters with min_score=0.0
        q_b = RetrievalQuery(
            query_text="Who is nav ?",
            top_k=5,
            scope=RetrievalScope(
                include_global=False,
                include_shared=False,
                include_persona=True,
                persona_id="nav"
            ),
            knowledge_base_filters=["Nav Persona"],
            source_type_filters=["SPECIAL_CONTEXT", "FACTUAL", "BEHAVIOR", "REASONING"],
            min_score=0.0
        )
        res_b = await retriever.retrieve(q_b)
        print(f"\nTest B (No min_score, raw scores): Found {res_b.total_found} chunks")
        for e in res_b.evidence:
            print(f"  [{e.similarity_score:.4f}] {e.document_name} | src: {e.source_type} | scope: {e.scope_type} | persona: {e.persona_id}")

        # Test C: No source_type_filters
        q_c = RetrievalQuery(
            query_text="Who is nav ?",
            top_k=5,
            scope=RetrievalScope(
                include_global=False,
                include_shared=False,
                include_persona=True,
                persona_id="nav"
            ),
            knowledge_base_filters=["Nav Persona"],
            source_type_filters=None,
            min_score=0.0
        )
        res_c = await retriever.retrieve(q_c)
        print(f"\nTest C (No source_type_filters): Found {res_c.total_found} chunks")
        for e in res_c.evidence:
            print(f"  [{e.similarity_score:.4f}] {e.document_name} | src: {e.source_type} | scope: {e.scope_type} | persona: {e.persona_id}")

        # Test D: No knowledge_base_filters
        q_d = RetrievalQuery(
            query_text="Who is nav ?",
            top_k=5,
            scope=RetrievalScope(
                include_global=False,
                include_shared=False,
                include_persona=True,
                persona_id="nav"
            ),
            knowledge_base_filters=None,
            source_type_filters=None,
            min_score=0.0
        )
        res_d = await retriever.retrieve(q_d)
        print(f"\nTest D (No KB filter, persona scope only): Found {res_d.total_found} chunks")
        for e in res_d.evidence:
            print(f"  [{e.similarity_score:.4f}] {e.document_name} | src: {e.source_type} | scope: {e.scope_type} | persona: {e.persona_id}")

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(main())
