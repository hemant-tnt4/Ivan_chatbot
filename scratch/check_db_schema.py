import asyncio
from app.db.session import get_db_session
from sqlalchemy import text

async def check():
    async for s in get_db_session():
        res = await s.execute(text("SELECT knowledge_base, count(*) FROM documents GROUP BY knowledge_base"))
        for r in res.fetchall():
            print('kb in docs:', r)
        res = await s.execute(text("SELECT name, knowledge_base FROM documents"))
        for r in res.fetchall():
            print('doc:', r)
        break

if __name__ == "__main__":
    asyncio.run(check())
