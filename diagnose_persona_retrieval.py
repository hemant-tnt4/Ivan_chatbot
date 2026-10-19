"""Diagnose why persona chunks are not being retrieved."""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

async def diagnose_persona_retrieval():
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        print("=" * 80)
        print("TEST 1: Persona scope only (no source_type filter)")
        print("=" * 80)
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
            WHERE dc.scope_type = 'persona'
            AND dc.persona_id = 'nav'
            LIMIT 5
        """))
        chunks = result.fetchall()
        print(f"Found {len(chunks)} chunks")
        for chunk in chunks:
            print(f"  {chunk[5]} ({chunk[6]}): {chunk[2]}")

        print("\n" + "=" * 80)
        print("TEST 2: Persona scope + FACTUAL source_type")
        print("=" * 80)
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
            WHERE dc.scope_type = 'persona'
            AND dc.persona_id = 'nav'
            AND dc.source_type = 'FACTUAL'
            LIMIT 5
        """))
        chunks = result.fetchall()
        print(f"Found {len(chunks)} chunks")
        for chunk in chunks:
            print(f"  {chunk[5]} ({chunk[6]}): {chunk[2]}")

        print("\n" + "=" * 80)
        print("TEST 3: Full OR query (as executed by retriever)")
        print("=" * 80)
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
            ORDER BY d.knowledge_base, dc.scope_type
            LIMIT 20
        """))
        chunks = result.fetchall()
        print(f"Found {len(chunks)} chunks")
        for chunk in chunks:
            print(f"  {chunk[5]} ({chunk[6]}): scope={chunk[3]}, persona={chunk[4]}, source={chunk[2]}")

        print("\n" + "=" * 80)
        print("TEST 4: Check if embeddings exist on Nav Persona FACTUAL chunks")
        print("=" * 80)
        result = await session.execute(text("""
            SELECT COUNT(*)
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.knowledge_base = 'Nav Persona'
            AND dc.source_type = 'FACTUAL'
            AND dc.embedding IS NOT NULL
        """))
        count = result.scalar()
        print(f"Nav Persona FACTUAL chunks with embeddings: {count}")

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(diagnose_persona_retrieval())
