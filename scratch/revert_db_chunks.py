import asyncio
import asyncpg
import os
import re
import json

async def main():
    raw_url = os.getenv('DATABASE_URL', 'postgresql://ai_engine:ai_engine_pass@postgres:5432/ai_engine_db')
    db_url = raw_url.replace('postgresql+asyncpg://', 'postgresql://')
    conn = await asyncpg.connect(db_url)
    
    rows = await conn.fetch(
        "SELECT id, content, metadata FROM document_chunks WHERE content LIKE '%Topic Link: [https://nav.ac/%';"
    )
    print(f"Found {len(rows)} document_chunks with added Topic Link")
    
    reverted_count = 0
    for row in rows:
        chunk_id = row['id']
        content = row['content']
        meta = row['metadata']
        
        # Remove Topic Link line
        new_content = re.sub(r'\n?Topic Link:\s*\[https://nav\.ac/[^\]]+\]\(https://nav\.ac/[^)]+\)\n?', '\n', content)
        
        if isinstance(meta, str):
            meta = json.loads(meta)
        if meta and 'topic_link' in meta:
            del meta['topic_link']
            
        await conn.execute(
            "UPDATE document_chunks SET content = $1, metadata = $2 WHERE id = $3;",
            new_content.strip(), json.dumps(meta) if meta else None, chunk_id
        )
        reverted_count += 1
        
    print(f"Successfully reverted {reverted_count} document_chunks in PostgreSQL!")
    await conn.close()

if __name__ == '__main__':
    asyncio.run(main())
