import asyncio, asyncpg, os

async def check():
    raw_url = os.getenv('DATABASE_URL', 'postgresql://ai_engine:ai_engine_pass@postgres:5432/ai_engine_db')
    conn = await asyncpg.connect(raw_url.replace('postgresql+asyncpg://', 'postgresql://'))
    tables = await conn.fetch("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
    print('Tables in db:', [t['table_name'] for t in tables])
    
    for t in tables:
        tname = t['table_name']
        cols = await conn.fetch(f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name = '{tname}';")
        print(f"  Table {tname}: {[c['column_name'] for c in cols]}")
    await conn.close()

asyncio.run(check())
