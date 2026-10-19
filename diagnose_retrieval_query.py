"""Diagnose the actual retrieval query and database state."""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

async def diagnose_retrieval():
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Check total documents and chunks
        result = await session.execute(text("SELECT COUNT(*) FROM documents"))
        doc_count = result.scalar()
        print(f"Total documents: {doc_count}")

        result = await session.execute(text("SELECT COUNT(*) FROM document_chunks"))
        chunk_count = result.scalar()
        print(f"Total chunks: {chunk_count}")

        # Check distinct KBs
        result = await session.execute(text("SELECT DISTINCT knowledge_base FROM documents ORDER BY knowledge_base"))
        kb_list = result.fetchall()
        print(f"\nKnowledge bases in database:")
        for (kb,) in kb_list:
            print(f"  - {kb}")

        # Check Nav Persona chunks with their metadata
        result = await session.execute(text("""
            SELECT
                dc.id,
                dc.content,
                dc.source_type,
                dc.scope_type,
                dc.persona_id,
                d.name as document_name,
                d.knowledge_base
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.knowledge_base = 'Nav Persona'
            LIMIT 5
        """))
        nav_chunks = result.fetchall()
        print(f"\nNav Persona chunks (first 5):")
        for chunk in nav_chunks:
            print(f"  Document: {chunk[5]}")
            print(f"  KB: {chunk[6]}")
            print(f"  Source Type: {chunk[2]}")
            print(f"  Scope Type: {chunk[3]}")
            print(f"  Persona ID: {chunk[4]}")
            print(f"  Content: {chunk[1][:100]}...")
            print()

        # Simulate the query that would be executed
        print("=" * 80)
        print("SIMULATED RETRIEVAL QUERY")
        print("=" * 80)
        print("Query conditions:")
        print("  scope_type IN ('global', 'shared', 'persona')")
        print("  AND (")
        print("    (scope_type='global' AND persona_id IS NULL)")
        print("    OR (scope_type='shared' AND persona_id IS NULL)")
        print("    OR (scope_type='persona' AND persona_id='nav')")
        print("  )")
        print("  AND source_type IN ('FACTUAL', 'FRAMEWORK')")
        print("  (No KB filter because knowledge_base_filters is None)")
        print()

        # Execute this query
        result = await session.execute(text("""
            SELECT
                dc.id,
                dc.content,
                dc.source_type,
                dc.scope_type,
                dc.persona_id,
                d.name as document_name,
                d.knowledge_base
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE (
                (dc.scope_type = 'global' AND dc.persona_id IS NULL)
                OR (dc.scope_type = 'shared' AND dc.persona_id IS NULL)
                OR (dc.scope_type = 'persona' AND dc.persona_id = 'nav')
            )
            AND dc.source_type IN ('FACTUAL', 'FRAMEWORK')
            LIMIT 10
        """))
        matching_chunks = result.fetchall()
        print(f"Chunks matching scope + source_type filters: {len(matching_chunks)}")
        for chunk in matching_chunks:
            print(f"  Document: {chunk[5]}, KB: {chunk[6]}, Source: {chunk[2]}, Scope: {chunk[3]}, Persona: {chunk[4]}")

        # Check if embeddings exist
        result = await session.execute(text("""
            SELECT COUNT(*)
            FROM document_chunks
            WHERE embedding IS NOT NULL
        """))
        embedded_count = result.scalar()
        print(f"\nChunks with embeddings: {embedded_count}")

        # Check Nav Persona FACTUAL chunks
        result = await session.execute(text("""
            SELECT COUNT(*)
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.knowledge_base = 'Nav Persona'
            AND dc.source_type = 'FACTUAL'
        """))
        nav_factual_count = result.scalar()
        print(f"Nav Persona FACTUAL chunks: {nav_factual_count}")

        # Check Nav Persona BEHAVIOR chunks
        result = await session.execute(text("""
            SELECT COUNT(*)
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.knowledge_base = 'Nav Persona'
            AND dc.source_type = 'BEHAVIOR'
        """))
        nav_behavior_count = result.scalar()
        print(f"Nav Persona BEHAVIOR chunks: {nav_behavior_count}")

        # Check Nav Thethi Profile document specifically
        result = await session.execute(text("""
            SELECT
                dc.source_type,
                COUNT(*)
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.name = 'Nav Thethi Profile.md'
            GROUP BY dc.source_type
        """))
        profile_chunks = result.fetchall()
        print(f"\nNav Thethi Profile.md chunks by source_type:")
        for source_type, count in profile_chunks:
            print(f"  {source_type}: {count}")

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(diagnose_retrieval())
