"""Check database state and metadata schema."""

import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

async def check_db_state():
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Check total documents
        result = await session.execute(text("SELECT COUNT(*) FROM documents"))
        doc_count = result.scalar()
        print(f"Total documents: {doc_count}")

        # Check total chunks
        result = await session.execute(text("SELECT COUNT(*) FROM document_chunks"))
        chunk_count = result.scalar()
        print(f"Total chunks: {chunk_count}")

        # Check distinct knowledge bases
        result = await session.execute(text("SELECT DISTINCT knowledge_base FROM documents ORDER BY knowledge_base"))
        kb_list = result.fetchall()
        print(f"\nKnowledge bases ({len(kb_list)}):")
        for (kb,) in kb_list:
            print(f"  - {kb}")

        # Check documents with their KB, scope_type, persona_id
        result = await session.execute(text("""
            SELECT name, knowledge_base, scope_type, persona_id
            FROM documents
            ORDER BY knowledge_base, name
        """))
        docs = result.fetchall()
        print(f"\nDocuments ({len(docs)}):")
        for name, kb, scope, persona in docs:
            print(f"  - {name}")
            print(f"    KB: {kb}, Scope: {scope}, Persona: {persona}")

        # Check chunks metadata sample
        result = await session.execute(text("""
            SELECT
                dc.id,
                dc.content,
                dc.heading_path,
                dc.section,
                dc.subsection,
                dc.source_type,
                dc.scope_type,
                dc.persona_id,
                d.name as document_name,
                d.knowledge_base
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.name = 'Nav Thethi Profile.md'
            LIMIT 3
        """))
        nav_chunks = result.fetchall()
        print(f"\nNav Thethi Profile.md chunks (first 3):")
        for chunk in nav_chunks:
            print(f"  Chunk ID: {chunk[0]}")
            print(f"  Document: {chunk[8]}")
            print(f"  KB: {chunk[9]}")
            print(f"  Section: {chunk[3]}")
            print(f"  Subsection: {chunk[4]}")
            print(f"  Source Type: {chunk[5]}")
            print(f"  Scope Type: {chunk[6]}")
            print(f"  Persona ID: {chunk[7]}")
            print(f"  Content: {chunk[1][:100]}...")
            print()

        # Check Maturity Code chunks
        result = await session.execute(text("""
            SELECT
                dc.id,
                dc.content,
                dc.heading_path,
                dc.section,
                dc.subsection,
                dc.source_type,
                dc.scope_type,
                dc.persona_id,
                d.name as document_name,
                d.knowledge_base
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.name = 'Maturity Code & AI Strategy Governance.md'
            LIMIT 3
        """))
        maturity_chunks = result.fetchall()
        print(f"\nMaturity Code & AI Strategy Governance.md chunks (first 3):")
        for chunk in maturity_chunks:
            print(f"  Chunk ID: {chunk[0]}")
            print(f"  Document: {chunk[8]}")
            print(f"  KB: {chunk[9]}")
            print(f"  Section: {chunk[3]}")
            print(f"  Subsection: {chunk[4]}")
            print(f"  Source Type: {chunk[5]}")
            print(f"  Scope Type: {chunk[6]}")
            print(f"  Persona ID: {chunk[7]}")
            print(f"  Content: {chunk[1][:100]}...")
            print()

        # Check Website chunks
        result = await session.execute(text("""
            SELECT
                dc.id,
                dc.content,
                dc.heading_path,
                dc.section,
                dc.subsection,
                dc.source_type,
                dc.scope_type,
                dc.persona_id,
                d.name as document_name,
                d.knowledge_base
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.name = 'Website.md'
            LIMIT 3
        """))
        website_chunks = result.fetchall()
        print(f"\nWebsite.md chunks (first 3):")
        for chunk in website_chunks:
            print(f"  Chunk ID: {chunk[0]}")
            print(f"  Document: {chunk[8]}")
            print(f"  KB: {chunk[9]}")
            print(f"  Section: {chunk[3]}")
            print(f"  Subsection: {chunk[4]}")
            print(f"  Source Type: {chunk[5]}")
            print(f"  Scope Type: {chunk[6]}")
            print(f"  Persona ID: {chunk[7]}")
            print(f"  Content: {chunk[1][:100]}...")
            print()

    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(check_db_state())
