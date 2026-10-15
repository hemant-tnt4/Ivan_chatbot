import asyncio
import sys
sys.path.insert(0, ".")
from app.db.session import AsyncSessionLocal
from sqlalchemy import text

async def main():
    print("Testing DB connection...")
    async with AsyncSessionLocal() as session:
        res = await session.execute(text("SELECT 1"))
        print("DB Result:", res.scalar())

asyncio.run(main())
