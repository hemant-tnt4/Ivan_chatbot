import asyncio
from app.db.session import get_db_session
from sqlalchemy import text

async def check():
    async for s in get_db_session():
        res = await s.execute(text("""
            SELECT d.name, c.heading_path, c.section, substring(c.content, 1, 200)
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.content ILIKE '%marketing%' AND c.content ILIKE '%lead%'
            LIMIT 10
        """))
        print("Marketing + Lead chunks:")
        for r in res.fetchall():
            print(r)
            
        res = await s.execute(text("""
            SELECT d.name, c.heading_path, c.section, substring(c.content, 1, 200)
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.content ILIKE '%30-day%' OR c.content ILIKE '%yield plan%'
            LIMIT 10
        """))
        print("\n30-day / yield plan chunks:")
        for r in res.fetchall():
            print(r)
            
        res = await s.execute(text("""
            SELECT d.name, c.heading_path, c.section, substring(c.content, 1, 200)
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.content ILIKE '%how%help%' OR c.content ILIKE '%consulting%'
            LIMIT 10
        """))
        print("\nHow help / consulting chunks:")
        for r in res.fetchall():
            print(r)
        break

if __name__ == "__main__":
    asyncio.run(check())
