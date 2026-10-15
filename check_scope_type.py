import asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

async def check_scope():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        result = await session.execute(
            text("""
                SELECT
                    d.name as document_name,
                    d.scope_type as doc_scope,
                    d.persona_id as doc_persona,
                    dc.scope_type as chunk_scope,
                    dc.persona_id as chunk_persona,
                    count(*) as chunk_count
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                GROUP BY d.name, d.scope_type, d.persona_id, dc.scope_type, dc.persona_id
                ORDER BY d.name
            """)
        )

        rows = result.fetchall()
        print('Document and chunk scope types:')
        for row in rows:
            print(f'Doc: {row.document_name}')
            print(f'  Doc scope: {row.doc_scope}, persona: {row.doc_persona}')
            print(f'  Chunk scope: {row.chunk_scope}, persona: {row.chunk_persona}')
            print(f'  Chunk count: {row.chunk_count}')
            print()

asyncio.run(check_scope())
