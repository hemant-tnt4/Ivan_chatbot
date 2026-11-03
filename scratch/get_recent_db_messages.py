import asyncio, os, sys
sys.path.append('.')
from app.db.session import get_db_session
from sqlalchemy import text

async def get_recent_messages():
    async for session in get_db_session():
        res = await session.execute(text("""
            SELECT role, content, created_at 
            FROM messages 
            ORDER BY created_at DESC 
            LIMIT 6
        """))
        rows = res.fetchall()
        for r in reversed(rows):
            print(f"[{r[0]}]: {r[1]}\n")
        break

if __name__ == '__main__':
    asyncio.run(get_recent_messages())
