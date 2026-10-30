import asyncio
from app.db.session import get_db_session
from sqlalchemy import text

async def check():
    try:
        async for s in get_db_session():
            res = await s.execute(text("SELECT count(*) FROM document_chunks"))
            print("Total chunks:", res.scalar())
            res = await s.execute(text("""
                SELECT kb.name, count(c.id) 
                FROM document_chunks c 
                JOIN documents d ON c.document_id = d.id 
                JOIN knowledge_bases kb ON d.knowledge_base_id = kb.id 
                GROUP BY kb.name
            """))
            for row in res.fetchall():
                print(row)
            break
    except Exception as e:
        print("DB check error:", e)

if __name__ == "__main__":
    asyncio.run(check())
